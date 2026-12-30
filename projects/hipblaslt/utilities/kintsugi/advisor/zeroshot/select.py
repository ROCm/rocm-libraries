# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Choose a library by throughput loss, with facility location for the mean and Saturate for the
worst case.

``E[k, x]`` is the efficiency of kernel ``k`` at size ``x``, its utility over the best utility of
the shortlist at that size (0 where its predicates refuse the size or the model rejects it). For
an Origami library the runtime launches the admitted kernel Origami ranks fastest, so a set
``S`` reaches ``f_x(S) = max_{k in S} E[k, x]`` and its throughput loss at ``x`` is
``1 - f_x(S)``, the fraction of the best shortlisted kernel's predicted throughput it gives up.

- ``saturate`` finds a set whose every size reaches the floor ``c`` (throughput loss at most
  ``1 - c``). It is greedy on the truncated objective ``sum_x w_x min(f_x(S), c)`` (Krause et al.,
  Saturate). ``minimum_cover`` certifies it with the exact minimum number of kernels any set
  needs for the same floor (a 0/1 program solved by HiGHS, or its LP bound).
- ``refine`` keeps adding the kernel of largest weighted facility-location gain while some
  regime's worst or p95 throughput loss is above its limit, up-weighting the sizes of failing
  regimes (a DRO step), and stops when every regime is within the limits and one more kernel
  gains less than ``min_gain``. The weights change between steps, so the sequence carries no
  greedy approximation guarantee. There is no kernel cap.
- A regime names the batch bucket of its sizes (``shapes.regime``). ``stats`` judges a batched
  regime on its own where the sample holds enough of its sizes for a 95th percentile, and
  together with other buckets of its aspect, intensity and saturation otherwise
  (``shapes.pooled``).
- ``online_bound`` is the data-dependent upper bound on the best ``|S|``-kernel facility
  location value (Minoux / Krause), valid for any set of that size on the fixed matrix. It gives
  the certified optimality gap of the chosen set.
- ``certificate_verdict`` is the per-round acceptance predicate. It checks the throughput loss at
  the train sizes and at the unseen sizes against the worst and p95 limits, unserved sizes per
  split, the sizes the worst-case search found above the limit and served sizes without a
  model score (``missing_scores``). ``final_verdict`` judges the untouched final test sample,
  evaluated once after the rounds stop.
"""

from __future__ import annotations

import warnings

import numpy as np

from . import budget as budget_module
from . import shapes as shape_module


def coverage(E, members):
    if not members:
        return np.zeros(E.shape[1])
    return E[list(members)].max(axis=0)


def saturate(E, weights, floor, start=()):
    """Greedy truncated cover, adding kernels until every size reaches ``floor`` (or none helps)."""
    chosen = list(start)
    current = coverage(E, chosen)
    target = float(np.sum(weights * floor))
    trace = []
    while float(np.sum(weights * np.minimum(current, floor))) < target - 1e-12:
        gains = (
            weights * (np.minimum(np.maximum(E, current), floor) - np.minimum(current, floor))
        ).sum(axis=1)
        gains[chosen] = -1.0
        best = int(np.argmax(gains))
        if gains[best] <= 1e-15:
            break
        chosen.append(best)
        current = np.maximum(current, E[best])
        trace.append(
            {
                "kernel": best,
                "gain": float(gains[best]),
                "floor_met": float(np.mean(current >= floor - 1e-12)),
            }
        )
    return chosen, trace


def minimum_cover(E, floor, time_limit=60.0):
    """The fewest kernels that bring every size to ``floor``, as the exact 0/1 optimum or the LP
    bound."""
    from scipy.optimize import Bounds, LinearConstraint, milp

    A = (E >= floor - 1e-12).astype(float).T  # sizes x kernels
    reachable = A.sum(axis=1) > 0
    A = A[reachable]
    if A.shape[0] == 0:
        return {"floor": floor, "sizes": 0, "status": "empty"}
    count = A.shape[1]
    c = np.ones(count)
    constraint = LinearConstraint(A, lb=np.ones(A.shape[0]), ub=np.inf)
    # One solver thread, like the math libraries of the process (budget.limit_threads). Left
    # alone, HiGHS starts a thread for every other CPU of the machine.
    threads = {"threads": budget_module.THREADS}
    with warnings.catch_warnings():
        # SciPy passes the option on to HiGHS and warns that it does not know it.
        warnings.filterwarnings(
            "ignore",
            message=r"Unrecognized options detected: \{'threads'\}",
            category=RuntimeWarning,
        )
        lp = milp(
            c,
            constraints=[constraint],
            bounds=Bounds(0, 1),
            integrality=np.zeros(count),
            options=dict(threads),
        )
        ip = milp(
            c,
            constraints=[constraint],
            bounds=Bounds(0, 1),
            integrality=np.ones(count),
            options={"time_limit": time_limit, **threads},
        )
    result = {
        "floor": floor,
        "sizes": int(A.shape[0]),
        "unreachable_sizes": int((~reachable).sum()),
        "lp_lower_bound": float(lp.fun) if lp.status == 0 else None,
        "lp_lower_bound_kernels": int(np.ceil(lp.fun - 1e-9)) if lp.status == 0 else None,
    }
    if ip.x is not None:
        result["integer_kernels"] = int(round(ip.fun))
        result["integer_status"] = "optimal" if ip.status == 0 else f"time limit ({ip.message})"
        # A zero dual bound is a bound; a missing one is unknown, never the incumbent.
        dual = getattr(ip, "mip_dual_bound", None)
        if ip.status == 0 and dual is None:
            dual = ip.fun  # proven optimal, so the incumbent is the bound
        result["integer_bound"] = None if dual is None else float(dual)
        result["integer_gap"] = None if dual is None else float(ip.fun - dual)
    else:
        result["integer_status"] = f"no solution ({ip.message})"
    return result


def stats(f, regimes, weights=None):
    """Throughput-loss statistics overall and per regime for coverage ``f``. Batched regimes
    with too few sizes for a 95th percentile are merged with other batch buckets of their
    aspect, intensity and saturation (``shapes.pooled``)."""
    loss = 1.0 - f
    regimes = shape_module.pooled(regimes)

    def summary(values):
        if len(values) == 0:
            return None
        ordered = np.sort(values)
        tail = ordered[-max(1, int(np.ceil(0.05 * len(ordered)))) :]
        return {
            "sizes": int(len(values)),
            "mean": float(np.mean(values)),
            "p95": float(np.quantile(values, 0.95)),
            "worst": float(np.max(values)),
            # mean of the worst ceil(5% n) losses (rounded upper-tail mean, not fractional CVaR)
            "tail_mean_5pct": float(np.mean(tail)),
        }

    result = {"all": summary(loss), "regimes": {}}
    for name in sorted(set(regimes)):
        mask = np.array([item == name for item in regimes])
        result["regimes"][name] = summary(loss[mask])
    return result


def meets(summary, worst_loss_limit, p95_loss_limit):
    """Names of the regimes of ``summary`` whose worst or p95 throughput loss is above its limit."""
    failing = []
    for name, item in summary["regimes"].items():
        over = item and (
            item["worst"] > worst_loss_limit + 1e-12 or item["p95"] > p95_loss_limit + 1e-12
        )
        if over:
            failing.append(name)
    return failing


def refine(
    E, weights, regimes, start, *, worst_loss_limit, p95_loss_limit, min_gain=1e-3, boost=4.0
):
    """Facility-location greedy from ``start`` until the throughput-loss limits hold and one more
    kernel gains less than ``min_gain``."""
    chosen = list(start)
    current = coverage(E, chosen)
    trace = []
    # The names the statistics give the sizes, so that a failing regime is found among them.
    regimes = shape_module.pooled(regimes)
    while len(chosen) < E.shape[0]:
        summary = stats(current, regimes)
        failing = meets(summary, worst_loss_limit, p95_loss_limit)
        w = weights.copy()
        if failing:
            mask = np.array([item in failing for item in regimes])
            w = w * np.where(mask, 1.0 + boost, 1.0)
            w = w / w.sum()
        gains = (w * (np.maximum(E, current) - current)).sum(axis=1)
        gains[chosen] = -1.0
        best = int(np.argmax(gains))
        plain_gain = float((weights * (np.maximum(E[best], current) - current)).sum())
        if gains[best] <= 1e-12:
            trace.append({"stop": "no kernel improves any size", "failing_regimes": failing})
            break
        if not failing and plain_gain < min_gain:
            trace.append({"stop": f"limits met and mean gain {plain_gain:.2e} < {min_gain:g}"})
            break
        chosen.append(best)
        current = np.maximum(current, E[best])
        trace.append(
            {
                "kernel": best,
                "mean_gain": plain_gain,
                "failing_regimes": failing,
                "kernels": len(chosen),
            }
        )
    return chosen, trace


def online_bound(E, weights, prefixes, k):
    """Upper bound on ``max_{|S| <= k} F(S)`` from greedy prefixes,
    ``min_i F(S_i) + top-k gains``."""
    best = np.inf
    for prefix in prefixes:
        current = coverage(E, prefix)
        value = float((weights * current).sum())
        gains = (weights * (np.maximum(E, current) - current)).sum(axis=1)
        top = np.sort(gains)[::-1][:k]
        best = min(best, value + float(top.sum()))
    return min(best, float(weights.sum()))


def certificate(E, weights, chosen):
    """The facility-location value of ``chosen`` and its certified optimality gap."""
    k = len(chosen)
    prefixes = [chosen[:i] for i in range(0, k + 1, max(1, k // 12))] + [chosen]
    value = float((weights * coverage(E, chosen)).sum())
    bound = online_bound(E, weights, prefixes, k)
    return {
        "objective": "weighted mean efficiency (facility location, monotone submodular)",
        "value": value,
        "upper_bound_same_size": bound,
        "certified_ratio": value / bound if bound > 0 else 1.0,
        "certified_gap": max(0.0, bound - value),
        "greedy_guarantee": "none for the final sequence (the objective's weights change between "
        "steps); the bound above is valid for any set of this size on the fixed matrix",
        "kernels": k,
    }


def split_misses(summary, limits):
    """Why a split's ``stats`` summary is above the worst or p95 throughput-loss limit, overall or
    in a regime (empty when it is within them); a split with no scored size is a miss."""
    worst, p95 = limits["worst_loss"], limits["p95_loss"]
    overall = (summary or {}).get("all")
    if not overall:
        return ["no size scored"]
    reasons = []
    if overall["worst"] > worst + 1e-12:
        reasons.append(f"worst throughput loss {overall['worst']:.4f} > limit {worst:g}")
    if overall["p95"] > p95 + 1e-12:
        reasons.append(f"p95 throughput loss {overall['p95']:.4f} > limit {p95:g}")
    failing = meets(summary, worst, p95)
    if failing:
        reasons.append(f"{len(failing)} regimes above a limit")
    return reasons


def certificate_verdict(*, train, unseen, limits, uncovered, sizes_above_limit, missing_scores=0):
    """The one acceptance predicate of a zero-shot certificate, with every reason it fails.

    ``train`` and ``unseen`` are ``stats`` summaries of the throughput loss of the kernel the
    runtime dispatches, at the train sizes and at the unseen sizes; both must exist and be
    within the worst and p95 limits overall and in every regime. ``uncovered`` maps a sample's
    name to the count of its sizes without a kernel; every count must be zero, as must the sizes
    the worst-case search found above the limit and the sizes without a model score.
    """
    reasons = []
    for name, summary in (("train sizes", train), ("unseen sizes", unseen)):
        reasons += [f"{name}: {why}" for why in split_misses(summary, limits)]
    for name, count in sorted(uncovered.items()):
        if count:
            reasons.append(f"{name}: {count} sizes without a kernel")
    if sizes_above_limit:
        reasons.append(f"worst-case search: {sizes_above_limit} sizes above the worst_loss limit")
    if missing_scores:
        reasons.append(f"{missing_scores} served sizes without a model score")
    return {"passes": not reasons, "reasons": reasons}


def final_verdict(summary, limits, *, sizes, unserved, uncovered, missing_scores):
    """Verdict on the final test sample. It passes when ``summary`` (``stats``) is within the
    worst and p95 throughput-loss limits overall and in every regime, and no size is unserved,
    uncovered or without a model score."""
    overall = (summary or {}).get("all")
    reasons = split_misses(summary, limits)
    for name, count in (
        ("unserved", unserved),
        ("uncovered", uncovered),
        ("missing_scores", missing_scores),
    ):
        if count:
            reasons.append(f"{count} sizes {name}")
    return {
        "sizes": int(sizes),
        "worst_loss": overall["worst"] if overall else None,
        "p95_loss": overall["p95"] if overall else None,
        "unserved": int(unserved),
        "uncovered": int(uncovered),
        "missing_scores": int(missing_scores),
        "passes": not reasons,
        "reasons": reasons,
    }
