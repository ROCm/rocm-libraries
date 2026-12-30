# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""What scoring-helper tests run in their helpers, a synthesis whose scorer is arithmetic.

A spawned helper imports this module by name, so everything a test's helpers need lives here.
"""

import multiprocessing
import os
import threading
import time
import types

import numpy as np
from kintsugi.advisor.zeroshot import oracle as oracle_module
from kintsugi.advisor.zeroshot import synth

DIE, BOOM = 97, 98  # tiles that kill a helper and raise in one


def in_helper():
    return multiprocessing.parent_process() is not None


class StubScorer:
    """Latency by arithmetic on a kernel's tile and a size, with no native module.

    Some pairs are refused, and which reasons a kernel meets depends on its tile, so later
    kernels of a request bring reasons the earlier ones did not. Low tiles answer last.
    """

    module_path = "the stub scorer"
    compute_units = 8

    def __init__(self, arch, problem_type):
        self.arch, self.problem_type, self.calls = arch, problem_type, 0

    def matrix(self, solutions, shapes, require_known=False):
        out = np.full((len(solutions), len(shapes)), np.inf)
        reasons = {}
        for row, solution in enumerate(solutions):
            tile = solution["Tile"]
            if in_helper() and tile == DIE:
                os._exit(3)
            if in_helper() and tile == BOOM:
                raise RuntimeError("boom")
            time.sleep(0.004 if tile < 4 else 0.0)
            for column, shape in enumerate(shapes):
                self.calls += 1
                if (tile * 7 + shape["m"]) % 11 < 3:
                    why = f"tile class {tile % 5} does not fit"
                    reasons[why] = reasons.get(why, 0) + 1
                elif require_known and (tile + shape["k"]) % 13 == 0:
                    reasons["unknown"] = reasons.get("unknown", 0) + 1
                else:
                    out[row, column] = (tile + 1) * 0.37 + shape["m"] / (shape["k"] + tile)
        return out, reasons

    def picks(self, solutions, shapes, admitted, members=None):
        """A stand-in for the runtime's pick, the admitted member of the largest tile."""
        members = range(len(solutions)) if members is None else list(members)
        order = sorted(members, key=lambda row: (-solutions[row]["Tile"], row))
        return np.array(
            [next((row for row in order if admitted[row][x]), -1) for x in range(len(shapes))]
        )


class ScoredScorer(StubScorer):
    """A scorer that ranks with a table of latencies (kernels x sizes, ``inf`` for a rejected
    pair) as the runtime's order does. The scored members come first by latency, then the
    rejected ones by descending tile intensity, each stable in the members' order.

    The table is the scorer's profile, so a helper builds its equal from it (``recipe``).
    """

    def __init__(self, arch, problem_type, snapshot=None):
        super().__init__(arch, problem_type)
        self.table = np.array(snapshot["latency"], dtype=float)
        self.profile = types.SimpleNamespace(snapshot=lambda: snapshot)

    def picks(self, solutions, shapes, admitted, members=None):
        members = range(len(solutions)) if members is None else list(members)
        assert self.table.shape == (len(solutions), len(shapes))

        def intensity(row):
            m, n, k = (solutions[row][name] for name in ("MacroTile0", "MacroTile1", "DepthU"))
            return 2.0 * m * n * k / (m * k + n * k + m * n)

        self.calls += len(members) * len(shapes)
        fallback = sorted(members, key=lambda row: -intensity(row))
        out = []
        for x in range(len(shapes)):
            scored = [row for row in members if np.isfinite(self.table[row, x])]
            order = sorted(scored, key=lambda row: self.table[row, x])
            order += [row for row in fallback if row not in scored]
            out.append(next((row for row in order if admitted[row][x]), -1))
        return np.array(out)


class ElsewhereScorer(StubScorer):
    """A scorer that a helper process loads from another module file than its library does."""

    @property
    def module_path(self):
        return "another build" if in_helper() else StubScorer.module_path


class StubSynthesis(synth.Synthesis):
    """A synthesis with only what scoring and the fallback selection read, and no generator.

    ``_utility`` is the real one; ``_score`` has its shape on the stub scorer.
    """

    def __init__(self, pool=None, scorer=StubScorer):
        self.arch, self.mode, self.logic_type = "stub", "mi", {"Type": "stub"}
        self.types = self.device = self.roofline = None
        self.launch = {"kernel_sizes": {"refused": 0, "launch_refused": 0}}
        self.scorer = scorer(self.arch, self.logic_type)
        self.scorer.undecided = {}
        self.refusals = {"refused before scoring": 2}
        self.observed = {}
        self.helpers = pool

    def _score(self, certificates, shapes):
        solutions = [self._stored(item) for item in certificates]
        shape = (len(solutions), len(shapes))
        tiles = np.array([s["Tile"] for s in solutions])[:, None]
        admitted = (tiles + np.array([s["n"] for s in shapes])[None, :]) % 4 != 0
        refused = (tiles + np.array([s["m"] for s in shapes])[None, :]) % 9 == 0
        launchable = admitted & ~refused
        latency, reasons = self.scorer.matrix(solutions, shapes, require_known=True)
        launched = {"refused": int((admitted & refused).sum()), "launch_refused": 0}
        ideal = np.array([s["ideal_us"] for s in shapes])
        utility = np.where(launchable & np.isfinite(latency), ideal[None, :] / latency, 0.0)
        assert admitted.shape == shape
        return (latency, admitted, utility, launchable), (reasons, launched, {})


class UndecidedSynthesis(StubSynthesis):
    """Its scoring cannot decide a selection clause at the sizes whose K is a multiple of
    five, as the runtime's filter cannot without a host value. It counts each such pair under
    the clause its kernel's tile names, so later kernels bring clauses earlier ones did not."""

    _routing_cache = (None, None)  # no request of the routing sizes scored yet

    def _score(self, certificates, shapes):
        arrays, (reasons, launched, undecided) = super()._score(certificates, shapes)
        pairs = sum(shape["k"] % 5 == 0 for shape in shapes)
        for item in certificates:
            clause = f"clause {self._stored(item)['Tile'] % 3}"
            undecided[clause] = undecided.get(clause, 0) + pairs
        return arrays, (reasons, launched, undecided)


class KeepingSynthesis(StubSynthesis):
    """Its scoring leaves the rows it scored last on the synthesis, in a helper process."""

    def _keeps(self, certificates):
        return in_helper()

    def _score(self, certificates, shapes):
        found = super()._score(certificates, shapes)
        if self._keeps(certificates):
            self.last_latency = found[0][0]
        return found


class TailKeepingSynthesis(KeepingSynthesis):
    """Keeps the rows it scored last only for the block that holds a kernel marked ``last``."""

    def _keeps(self, certificates):
        return any(item.genome.get("last") for item in certificates)


def kernels(tiles):
    """Legal certificates with the given tiles; their Solution objects cannot be pickled."""
    return [
        oracle_module.Certificate(
            {"x": index},
            True,
            [],
            {"Tile": tile, "MacroTile0": 16 * (1 + tile % 4), "MacroTile1": 32, "DepthU": 64},
            threading.Lock(),
            f"digest-{index}",
        )
        for index, tile in enumerate(tiles)
    ]


def sizes(count, offset=0):
    return [
        {
            "m": 3 + offset + 5 * index,
            "n": 1 + (index * 7) % 23,
            "k": 2 + (index * 3 + offset) % 17,
            "batch": 1,
            "ideal_us": 1.0 + index / 8,
        }
        for index in range(count)
    ]
