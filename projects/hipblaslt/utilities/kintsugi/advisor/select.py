# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Choose kernels from predicted latencies, one per size or a set that covers many sizes.

Efficiency is always relative and always names what it is measured against (the request's
``efficiency_reference``).

- ``best_kernel`` is the best kernel the backend scored for that size. With the roofline that
  is the best of all candidate kernels; an external backend scores only the roofline's
  shortlist, so the reference is the best of that shortlist (``Matrix.reference``).
- ``roofline`` is the size's own roofline (``models.ideal_us``). Sizes no candidate kernel
  brings to the target are counted apart (``sizes_unreachable_by_candidates``). The greedy
  cover does not aim at them, and they still count as below the target.
"""

import itertools
import time

from .models import Roofline, ideal_us, roofline_scores

GRID = (64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384)
SMALL_GRID = (128, 512, 2048, 8192)
# Small and irregular M, N and K, so a library keeps a kernel for skinny and odd sizes. A kernel
# whose global read vector width exceeds M (or N), or that asserts a multiple of K, cannot
# serve them, and the power-of-two grid alone never asks for them.
EDGE = (1, 2, 53, 1013, 5003)
SMALL_EDGE = (1, 2, 1013)
# Upper bound on (kernel, size) cells one request may model, about 100 MB of Python objects.
MAX_CELLS = 1_000_000


def fit_coverage(kernels, budget_s, exact_rows, batch=1):
    """Coverage sizes whose matrix with ``kernels`` kernels stays within ``MAX_CELLS``.

    Drops the shipped tuned sizes first, then shrinks the grid. Returns the sizes and what was
    dropped, or raises ValueError when even the small grid is too large.
    """
    notes = []
    problems = coverage_problems(budget_s, exact_rows, batch=batch)
    if kernels * len(problems) > MAX_CELLS:
        short = not (budget_s is None or budget_s >= 120)
        grid, edge = (SMALL_GRID, SMALL_EDGE) if short else (GRID, EDGE)
        keep = max(0, MAX_CELLS // max(kernels, 1) - len(grid) ** 3 - len(edge) ** 3)
        problems = coverage_problems(budget_s, list(exact_rows)[:keep], batch=batch)
        notes.append(f"kept {keep} of the {len(exact_rows)} tuned sizes to bound the model")
    if kernels * len(problems) > MAX_CELLS:
        problems = coverage_problems(None, (), batch=batch, grid=SMALL_GRID, edge=SMALL_EDGE)
        notes.append("used the small grid to bound the model")
    if kernels * len(problems) > MAX_CELLS:
        raise ValueError(
            f"{kernels} kernels on {len(problems)} sizes exceed {MAX_CELLS} modeled pairs; "
            "give max sizes explicitly or narrow the problem type"
        )
    return problems, notes


def edge_problems(budget_s=None, batch=1):
    """The small and irregular sizes ``coverage_problems`` adds, as (m, n, k, batch) keys."""
    short = not (budget_s is None or budget_s >= 120)
    edge = SMALL_EDGE if short else EDGE
    return {(m, n, k, batch) for m, n, k in itertools.product(edge, edge, edge)}


def coverage_problems(budget_s=None, exact_rows=(), batch=1, grid=None, edge=None):
    """Sizes a library should cover.

    They are a log grid of M, N and K, a grid of small and irregular values (``EDGE``), and
    the shipped tuned sizes. Both grids shrink when the time budget is short, so the model and
    the checks fit in it.
    """
    short = not (budget_s is None or budget_s >= 120)
    if grid is None:
        grid = SMALL_GRID if short else GRID
    if edge is None:
        edge = SMALL_EDGE if short else EDGE
    sizes = [dict(m=m, n=n, k=k, batch=batch) for m, n, k in itertools.product(grid, grid, grid)]
    seen = {tuple(size.values()) for size in sizes}
    for m, n, k in itertools.product(edge, edge, edge):
        if (m, n, k, batch) not in seen:
            seen.add((m, n, k, batch))
            sizes.append(dict(m=m, n=n, k=k, batch=batch))
    for row in exact_rows:
        key = (row["m"], row["n"], row["k"], row["batch"])
        if key not in seen and all(value <= 1 << 20 for value in key):
            seen.add(key)
            sizes.append(dict(m=row["m"], n=row["n"], k=row["k"], batch=row["batch"]))
    return sizes


class Matrix:
    """Predicted latency under one backend, as a sparse matrix of the scored (kernel, size)
    pairs. A pair the backend did not score has no entry."""

    def __init__(self, kernels, problems, types, device, scores, prefilter=None):
        self.kernels = kernels
        self.problems = problems
        self.types = types
        self.latency = scores.latency
        self.backend = scores.backend
        self.reasons = scores.reasons
        self.complete = scores.complete
        self.prefilter = prefilter
        self.ideal = [ideal_us(size, types, device) for size in problems]
        # Whether the best kernel of a size is the best of all candidates or of its shortlist.
        self.reference = "all candidate kernels" if prefilter is None else "scored shortlist"
        self.columns = [[] for _ in problems]
        for (row, column), value in sorted(self.latency.items()):
            self.columns[column].append((row, value))
        self.best = [min((value for _, value in items), default=None) for items in self.columns]

    def drop(self, rows):
        """Forget kernels the loader refused, so they serve no size and set no reference."""
        rows = set(rows)
        if not rows:
            return
        self.latency = {cell: value for cell, value in self.latency.items() if cell[0] not in rows}
        self.columns = [[item for item in items if item[0] not in rows] for items in self.columns]
        self.best = [min((value for _, value in items), default=None) for items in self.columns]

    def drop_cells(self, cells):
        """Forget (kernel, size) pairs whose size the kernel's derived predicates reject."""
        cells = set(cells) & set(self.latency)
        if not cells:
            return
        for cell in cells:
            del self.latency[cell]
        self.columns = [
            [item for item in items if (item[0], column) not in cells]
            for column, items in enumerate(self.columns)
        ]
        self.best = [min((value for _, value in items), default=None) for items in self.columns]

    def column(self, column):
        return self.columns[column]

    def reference_us(self, efficiency_reference):
        """Per size, the time an efficiency is measured against. KeyError for a name that is
        not an efficiency reference."""
        return {"best_kernel": self.best, "roofline": self.ideal}[efficiency_reference]

    def efficiencies(self, efficiency_reference="best_kernel"):
        """``{kernel row: {size column: efficiency}}`` for every scored pair, capped at 1."""
        reference = self.reference_us(efficiency_reference)
        result = {row: {} for row in range(len(self.kernels))}
        for (row, column), value in self.latency.items():
            result[row][column] = min(1.0, reference[column] / value)
        return result

    def efficiency(self, row, column, efficiency_reference="best_kernel"):
        value = self.latency.get((row, column))
        if value is None:
            return None
        reference = self.reference_us(efficiency_reference)[column]
        return min(1.0, reference / value) if reference else None


def evaluate(
    kernels,
    problems,
    problem_type,
    types,
    device,
    backend,
    *,
    header=None,
    deadline=None,
    shortlist=16,
    compute_units=None,
):
    """Score the candidate kernels on every size and return a ``Matrix``.

    A non-roofline backend scores only the roofline's best ``shortlist`` kernels per size,
    skipping kernels it refuses in advance. Raises ValueError above ``MAX_CELLS`` pairs.
    """
    if len(kernels) * len(problems) > MAX_CELLS:
        raise ValueError(
            f"{len(kernels)} kernels on {len(problems)} sizes exceed {MAX_CELLS} modeled pairs; "
            "request fewer sizes"
        )
    roofline = Roofline(device)
    first = roofline_scores(roofline, kernels, problems, problem_type, types, deadline)
    if backend == "roofline":
        return Matrix(kernels, problems, types, device, first)
    from .models import OrigamiProbe

    probe = OrigamiProbe(backend, compute_units=compute_units)
    refused = {
        row: probe.refuses(kernel.solution, getattr(kernel, "stream_k", None))
        for row, kernel in enumerate(kernels)
    }
    by_column = [[] for _ in problems]
    for (row, column), value in first.latency.items():
        by_column[column].append((value, row))
    cells, skipped = set(), {}
    for column, ranked in enumerate(by_column):
        taken = 0
        for _, row in sorted(ranked):
            if refused[row]:
                skipped[refused[row]] = skipped.get(refused[row], 0) + 1
                continue
            cells.add((row, column))
            taken += 1
            if taken >= shortlist:
                break
    scores = probe.scores(kernels, sorted(cells), header, problems, deadline)
    unsupported = len(cells) - len(scores.latency)
    for reason, count in skipped.items():
        scores.reasons[reason] = scores.reasons.get(reason, 0) + count
    prefilter = {
        "backend": "roofline",
        "shortlist_per_size": shortlist,
        "pairs_attempted": len(cells),
        "pairs_scored": len(scores.latency),
        "pairs_unscored": unsupported,
        "pairs_refused_in_advance": sum(skipped.values()),
        "why": "The roofline ranks the candidate kernels of each size, and the backend scores "
        f"the best {shortlist} of them that it does not refuse in advance. The best_kernel "
        "reference of each size is the best kernel the backend scored for it.",
    }
    for reason, count in first.reasons.items():
        scores.reasons[reason] = scores.reasons.get(reason, 0) + count
    scores.complete = scores.complete and first.complete
    return Matrix(kernels, problems, types, device, scores, prefilter)


def per_problem(matrix, top=3):
    """The best kernels of each size, best first."""
    result = []
    for column, size in enumerate(matrix.problems):
        ranked = sorted(matrix.column(column), key=lambda item: item[1])[:top]
        result.append(
            {
                "problem": size,
                "ideal_us": round(matrix.ideal[column], 3),
                "candidates": [
                    {
                        "kernel_index": row,
                        "predicted_us": round(value, 3),
                        "efficiency_vs_best_kernel": round(
                            matrix.efficiency(row, column, "best_kernel"), 4
                        ),
                        "roofline_efficiency": round(matrix.efficiency(row, column, "roofline"), 4),
                    }
                    for row, value in ranked
                ],
            }
        )
    return result


def cover(
    matrix,
    target=0.8,
    *,
    efficiency_reference="best_kernel",
    max_kernels=None,
    deadline=None,
    polish=0.002,
):
    """Choose kernels by greedy set cover, then refine; return a ``Coverage``.

    While some reachable size is below the target, add the kernel that brings the most
    uncovered sizes to it (ties go to the larger gain in mean efficiency). That is the greedy
    covering set, not a proven minimum. Then keep adding kernels while one raises the mean
    efficiency over all sizes by more than ``polish``, up to ``max_kernels``. The runtime picks
    among the chosen kernels; the coverage assumes it picks the one the same model predicts
    fastest. The deadline stops the search, but never before a first kernel is chosen.
    """
    rows, columns = len(matrix.kernels), len(matrix.problems)
    table = matrix.efficiencies(efficiency_reference)
    meets = {
        row: {column for column, value in values.items() if value >= target - 1e-12}
        for row, values in table.items()
    }
    reachable = [False] * columns
    for found in meets.values():
        for column in found:
            reachable[column] = True
    current = [0.0] * columns  # best efficiency so far per size
    chosen, covered, curve = [], set(), []
    limit = max_kernels or rows
    stopped, covering = None, None

    def gain(row):
        total = 0.0
        for column, value in table[row].items():
            if value > current[column]:
                total += value - current[column]
        return total / max(columns, 1)

    goal = {column for column in range(columns) if reachable[column]}
    if not goal:
        covering = 0
    while len(chosen) < limit:
        if chosen and deadline is not None and time.monotonic() > deadline:
            stopped = "time budget"
            break
        best_row, best_key = None, None
        chosen_set = set(chosen)
        for row in range(rows):
            if row in chosen_set:
                continue
            new = len((meets[row] & goal) - covered)
            key = (new, gain(row))
            if best_key is None or key > best_key:
                best_row, best_key = row, key
        if best_row is None:
            break
        if covered >= goal and best_key[1] <= polish:
            stopped = stopped or "refinement gain below threshold"
            break
        if best_key == (0, 0.0):
            break
        chosen.append(best_row)
        covered |= meets[best_row] & goal
        for column, value in table[best_row].items():
            current[column] = max(current[column], value)
        if covering is None and covered >= goal:
            covering = len(chosen)
        curve.append(
            {
                "kernels": len(chosen),
                "sizes_at_target": len(covered),
                "mean_efficiency_all_sizes": round(sum(current) / max(columns, 1), 4),
            }
        )
    if stopped is None and len(chosen) >= limit and not covered >= goal:
        stopped = "kernel limit"
    return Coverage(
        matrix, chosen, target, efficiency_reference, reachable, curve, stopped, covering
    )


class Coverage:
    """The kernels ``cover`` chose, in order, and how they serve the matrix's sizes."""

    def __init__(
        self, matrix, chosen, target, efficiency_reference, reachable, curve, stopped, covering=None
    ):
        self.matrix, self.chosen, self.target = matrix, chosen, target
        self.efficiency_reference = efficiency_reference
        self.reachable, self.curve, self.stopped = reachable, curve, stopped
        self.covering = covering  # kernels in the greedy covering set, None if never covered

    def selection(self):
        """For each size, the chosen kernel the model predicts fastest, and its efficiency."""
        result = []
        for column, size in enumerate(self.matrix.problems):
            options = [
                (self.matrix.latency[row, column], row)
                for row in self.chosen
                if (row, column) in self.matrix.latency
            ]
            if not options:
                result.append((size, None, None, None))
                continue
            value, row = min(options)
            result.append(
                (
                    size,
                    row,
                    value,
                    self.matrix.efficiency(row, column, self.efficiency_reference),
                )
            )
        return result

    def report(self):
        """Coverage by exact counts. Efficiency statistics are over served sizes only."""
        picks = self.selection()
        served = [item for item in picks if item[1] is not None]
        reached = [item for item in served if item[3] >= self.target - 1e-12]
        unserved = [(column, item[0]) for column, item in enumerate(picks) if item[1] is None]
        efficiencies = [item[3] for item in served]
        unreachable = sum(1 for flag in self.reachable if not flag)
        roofline = [
            self.matrix.efficiency(row, column, "roofline")
            for column, (_, row, _, _) in enumerate(picks)
            if row is not None
        ]
        worst = sorted(
            (item for item in served if item[3] < self.target - 1e-12), key=lambda item: item[3]
        )[:10]
        return {
            "kernels": len(self.chosen),
            "first_covering_kernels": self.covering,
            "refinement_kernels": (
                len(self.chosen) - self.covering if self.covering is not None else None
            ),
            "target_efficiency": self.target,
            "efficiency_reference": self.efficiency_reference,
            "reference": self.matrix.reference,
            "sizes": len(picks),
            "sizes_served": len(served),
            "sizes_unserved": len(unserved),
            "sizes_at_target": len(reached),
            "all_sizes_at_target": len(reached) == len(picks),
            "fraction_at_target": len(reached) / max(len(picks), 1),
            "sizes_unreachable_by_candidates": unreachable,
            "statistics_over": "served sizes",
            "mean_efficiency": round(sum(efficiencies) / max(len(efficiencies), 1), 4),
            "min_efficiency": round(min(efficiencies), 4) if efficiencies else None,
            "mean_roofline_efficiency": round(sum(roofline) / max(len(roofline), 1), 4),
            "curve": self.curve,
            "stopped_by": self.stopped,
            "below_target": [
                {"problem": size, "efficiency": round(value, 4)} for size, _, _, value in worst
            ],
            "unserved": [
                {
                    "problem": size,
                    "reason": (
                        "no candidate kernel has a score for this size"
                        if not self.matrix.columns[column]
                        else "no chosen kernel has a score for this size"
                    ),
                }
                for column, size in unserved[:10]
            ],
        }
