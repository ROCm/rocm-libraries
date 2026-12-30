# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Scoring on the helper processes of one zero-shot library (``helpers.HelperPool``).

``Synthesis._score`` scores every (kernel, size) pair on its own. ``blocks`` cuts a large
request into blocks of whole kernels, which the helpers and the library's process score with
that method. Rows are stacked in the request's order and the counts each block returns are
summed in block order, so reasons keep the order they first appear in. The result is that of
the request scored in one piece, for any number of helpers.

``Trials`` computes the trial sets of one greedy step of a MAC library's fallback selection
side by side and returns them in the kernels' order, for the caller's ordered scan. A helper
ranks with a scorer of its own, built on the device and launch policy of its library's.
"""

from __future__ import annotations

import dataclasses
import pickle

import numpy as np

# A request is split only at or above both. Below SPLIT_PAIRS (kernel, size) pairs, sending the
# request costs more than the helpers save. Below SPLIT_SIZES sizes, sending every kernel's
# derived state to every helper can cost more than sharing the kernel's short row saves.
SPLIT_PAIRS = 4_000
SPLIT_SIZES = 32
# A block holds at most BLOCK_PAIRS pairs and at least MIN_BLOCK_PAIRS, with BLOCKS_PER_WORKER
# blocks for each process when the request allows, so the last blocks spread over every process.
BLOCK_PAIRS = 16_000
MIN_BLOCK_PAIRS = 1_000
BLOCKS_PER_WORKER = 4
# What ``Synthesis._score`` reads of its synthesis. A helper's stand-in has these and a scorer.
VIEW = ("arch", "mode", "logic_type", "types", "device", "roofline", "launch")
_PROTOCOL = pickle.HIGHEST_PROTOCOL


def split(synth, certificates, shapes):
    """Whether ``synth`` scores this request in blocks. It does when the request is large and
    its pool has helpers, counting those it may start (``HelperPool.available``)."""
    return (
        synth.helpers is not None
        and len(certificates) > 1
        and len(shapes) >= SPLIT_SIZES
        and len(certificates) * len(shapes) >= SPLIT_PAIRS
        and synth.helpers.available() > 0
    )


def block_rows(rows, columns, workers):
    """Kernels per block of a ``rows`` x ``columns`` request shared by ``workers`` processes."""
    pairs = rows * columns // (BLOCKS_PER_WORKER * workers)
    pairs = max(MIN_BLOCK_PAIRS, min(BLOCK_PAIRS, pairs))
    return max(1, min(rows, round(pairs / max(columns, 1))))


def blocks(synth, certificates, shapes):
    """``synth._score(certificates, shapes)`` computed in blocks of kernels by the helpers of
    ``synth`` and by this process, as ``(arrays, tallies)``.

    ``_score`` returns arrays with one row per certificate and a tuple of count dictionaries.
    It must depend on ``VIEW`` and its arguments alone and change nothing of its synthesis but
    the scorer's call count, which is added here once every block has answered. A block that
    rebinds an attribute of its synthesis fails the request, in a helper and here; a change
    inside an attribute's value is not detected.
    """
    pool, scorer = synth.helpers, synth.scorer
    # Cut for the helpers that may run. One without a CPU slot leaves its blocks here.
    size = block_rows(len(certificates), len(shapes), pool.grow() + 1)
    rows = [(start, start + size) for start in range(0, len(certificates), size)]
    state = (type(synth), {name: getattr(synth, name) for name in VIEW}, recipe(scorer))
    # A Solution object stays here because scoring reads the derived state.
    kernels = [dataclasses.replace(item, solution=None) for item in certificates]
    pool.install(
        "score",
        _scorer,
        pickle.dumps(state, _PROTOCOL),
        pickle.dumps((kernels, shapes), _PROTOCOL),
    )

    def local(block):
        calls = scorer.calls
        try:
            return _block(synth, certificates[slice(*block)], shapes)
        finally:
            scorer.calls = calls

    before = scorer.calls

    def alone():
        """The request scored in one piece. If that raises, the request fails with its
        error and its call count, as without helpers (admission of every kernel comes
        before any ranking there). If it does not, the failure counts nothing."""
        scorer.calls = before
        synth._score(certificates, shapes)
        scorer.calls = before

    local.replay = alone
    found = pool.map("score", rows, local=local)
    scorer.calls += sum(calls for _, _, calls in found)
    arrays = tuple(np.vstack(parts) for parts in zip(*(item[0] for item in found)))
    return arrays, tuple(_summed(parts) for parts in zip(*(item[1] for item in found)))


def _block(synth, certificates, shapes):
    """One block's ``(arrays, tallies, scorer calls)``. RuntimeError if scoring rebound an
    attribute of ``synth``, whose value would be that of one block, not of the request."""
    before, calls = dict(vars(synth)), synth.scorer.calls
    arrays, tallies = synth._score(certificates, shapes)
    left = sorted(n for n, value in vars(synth).items() if before.get(n, before) is not value)
    if left:
        raise RuntimeError(f"scoring a block left {', '.join(left)} on its synthesis")
    return arrays, tallies, synth.scorer.calls - calls


def _summed(tallies):
    """One count dictionary from those of successive blocks; keys in first-seen order."""
    total = {}
    for tally in tallies:
        for key, count in tally.items():
            total[key] = total.get(key, 0) + count
    return total


_STAND_IN = [None, None]  # in a helper, the scoring state last received and its stand-in


def _scorer(state, request):
    """In a helper process, the function that scores one block (first row, end row) of a
    request."""
    if _STAND_IN[0] != state:
        _STAND_IN[:] = state, _stand_in(*pickle.loads(state))
    synth = _STAND_IN[1]
    certificates, shapes = pickle.loads(request)
    return lambda rows: _block(synth, certificates[slice(*rows)], shapes)


def recipe(scorer):
    """What a helper builds the equal of ``scorer`` from. That is its class, architecture,
    problem type, native module and, when it ranks on a device profile, that profile's record."""
    found = getattr(scorer, "profile", None)
    snapshot = None if found is None else found.snapshot()
    return type(scorer), scorer.arch, scorer.problem_type, scorer.module_path, snapshot


def rebuilt(cls, arch, problem_type, module_path, snapshot):
    """In a helper process, the scorer of ``recipe``, from the same native module."""
    scorer = (
        cls(arch, problem_type) if snapshot is None else cls(arch, problem_type, snapshot=snapshot)
    )
    if scorer.module_path != module_path:
        raise RuntimeError(
            f"the helper loaded the scorer module {scorer.module_path}, "
            f"its library's process {module_path}"
        )
    return scorer


def _stand_in(cls, view, scorer):
    """A synthesis that can only score. It has the owner's ``VIEW`` and a scorer built as
    ``Synthesis`` builds its own (``recipe``)."""
    synth = object.__new__(cls)
    vars(synth).update(view, helpers=None)
    synth.scorer = rebuilt(*scorer)
    return synth


# --- the MAC fallback selection's trials -------------------------------------------------------


def served(scorer, order, efficiency, members):
    """The efficiency each size gets from the kernel the runtime launches of ``members``.

    ``order`` is what ``scorer.picks`` ranks, ``(solutions, shapes, admitted)``, and
    ``efficiency`` is kernels x sizes.
    """
    solutions, shapes, admitted = order
    picks = scorer.picks(solutions, shapes, admitted, members)
    return np.array([efficiency[p, x] if p >= 0 else 0.0 for x, p in enumerate(picks)])


class Trials:
    """The trial sets of one greedy selection under the runtime's fallback order.

    ``pool`` (``helpers.HelperPool`` or None) computes the trials of a large step side by side;
    each helper ranks with its own equal of ``scorer`` (``recipe``).
    """

    def __init__(self, pool, scorer, order, efficiency):
        self.pool, self.scorer, self.order, self.efficiency = pool, scorer, order, efficiency
        self._installed = False

    def served(self, chosen, candidates):
        """``served`` of ``chosen + [candidate]`` for each candidate, in the candidates' order."""
        sizes = self.efficiency.shape[1]
        large = len(candidates) >= 2 and len(candidates) * sizes >= SPLIT_PAIRS
        # The blocks are cut for the helpers that may run.
        helpers = self.pool.grow() if self.pool is not None and large else 0
        if not helpers:
            return (
                served(self.scorer, self.order, self.efficiency, chosen + [c]) for c in candidates
            )
        if not self._installed:
            inputs = (recipe(self.scorer), self.order, self.efficiency)
            self.pool.install("trial", _trials, pickle.dumps(inputs, _PROTOCOL))
            self._installed = True
        size = block_rows(len(candidates), sizes, helpers + 1)
        blocks = [
            (list(chosen), candidates[start : start + size])
            for start in range(0, len(candidates), size)
        ]
        before = self.scorer.calls

        def alone():
            """The trials ranked in one process, in the candidates' order. What fails there
            fails the step, with its call count."""
            self.scorer.calls = before
            for candidate in candidates:
                served(self.scorer, self.order, self.efficiency, chosen + [candidate])
            self.scorer.calls = before

        def local(block):
            return self._block(block)

        local.replay = alone
        found = self.pool.map("trial", blocks, local=local)
        # The scorer's call count is that of the trials ranked in one process.
        self.scorer.calls += sum(calls for _, calls in found)
        return [row for rows, _ in found for row in rows]

    def _block(self, block):
        calls = self.scorer.calls
        try:
            return _served_block(self.scorer, self.order, self.efficiency, block)
        finally:
            self.scorer.calls = calls


def _served_block(scorer, order, efficiency, block):
    """``(served of each trial, scorer calls)`` of one block of a step's trials."""
    chosen, candidates = block
    calls = scorer.calls
    rows = [served(scorer, order, efficiency, chosen + [candidate]) for candidate in candidates]
    return rows, scorer.calls - calls


def _trials(inputs):
    """In a helper process, the function that computes one block of a step's trials."""
    scorer, order, efficiency = pickle.loads(inputs)
    scorer = rebuilt(*scorer)
    return lambda block: _served_block(scorer, order, efficiency, block)
