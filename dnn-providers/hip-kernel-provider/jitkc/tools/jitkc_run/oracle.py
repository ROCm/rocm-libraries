# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Oracles for `jitkc-tools run` and the tests: the tolerance policy and ErrorBudget. Tolerances come from the kernel's
own `<kernel>.test.json` beside its descriptor when it has a row, else from the defaults
(kb/policy/tolerances.json); kb/tools/kernel_policy.py does the lookup.

Oracle taxonomy (kb/policy/testing.md): reference (CPU f64 / torch) > oracle-free (closed form) >
differential (another variant or an earlier code object; a pseudo-oracle: agreement is not correctness
unless the pinned object's own error bound B is known, then ErrorBudget certifies T by the triangle
inequality) > implicit (crash, NaN, unwritten output).

ErrorBudget: derived from rocKE library/tests/reference_common/numeric.py.
"""
import math
import os
import sys
from fractions import Fraction

import numpy as np

B_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(B_ROOT, "kb", "tools"))
import kernel_policy  # noqa: E402

POLICY = kernel_policy.TOLERANCES
PolicyError = kernel_policy.PolicyError


def policy():
    """The default tolerance rows (kb/policy/tolerances.json)."""
    return kernel_policy._json(POLICY)


def tolerance(op_class, dtype, acc=None, n=None, descriptor=None):
    """(tol, row) for (class, output dtype, accumulation): the kernel's own row (descriptor given) or the default.
    acc None = the class's only accumulation. n = reduction length: rows with n_ref scale by sqrt(n / n_ref) above n_ref.
    """
    return kernel_policy.tolerance(op_class, dtype, acc=acc, n=n, descriptor=descriptor)


class ErrorBudget:
    """Pinned-reference budget, as jitkc policy.

    tolerance T: the bound to certify against the truth; baseline_bound B: the pinned reference's own
    error bound; margin M: a reserve. A distance d to the pinned reference certifies T iff d < T - B - M
    (computed exactly, then rounded strictly below)."""

    def __init__(self, tolerance, baseline_bound=0.0, margin=0.0):
        for v in (tolerance, baseline_bound, margin):
            if not math.isfinite(v):
                raise ValueError("non-finite error budget")
        if tolerance <= 0 or baseline_bound < 0 or margin < 0:
            raise ValueError("invalid error budget")
        self.tolerance, self.baseline_bound, self.margin = (
            tolerance,
            baseline_bound,
            margin,
        )
        if self.remaining <= 0:
            raise ValueError(
                "pinned reference leaves no comparison budget (B + M >= T)"
            )

    @property
    def remaining(self):
        return (
            Fraction(self.tolerance)
            - Fraction(self.baseline_bound)
            - Fraction(self.margin)
        )

    @property
    def limit(self):
        return math.nextafter(float(self.remaining), -math.inf)

    def ok(self, distance):
        return math.isfinite(distance) and 0 <= distance <= self.limit

    def as_dict(self):
        return {
            "tolerance": self.tolerance,
            "baseline_bound": self.baseline_bound,
            "margin": self.margin,
            "limit": self.limit,
        }


def relmax1(got, ref):
    """The policy metric plus diagnostics: max |got-ref|/max(1,|ref|), worst index, non-finite count."""
    got = np.asarray(got, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    if got.shape != ref.shape:
        got = got.reshape(ref.shape)
    both_inf = np.isinf(got) & np.isinf(ref) & (np.sign(got) == np.sign(ref))
    with np.errstate(invalid="ignore", over="ignore"):
        e = np.abs(got - ref) / np.maximum(1.0, np.abs(ref))
    e = np.where(both_inf, 0.0, e)
    bad = ~np.isfinite(e)
    out = {"nonfinite": int(bad.sum()), "elements": int(e.size)}
    if bad.any():
        idx = np.unravel_index(int(np.argmax(bad)), e.shape)
        out.update(
            max_err=float("inf"),
            worst_index=[int(i) for i in idx],
            got=float(got[idx]),
            ref=float(ref[idx]),
        )
        return out
    if e.size == 0:
        out.update(max_err=0.0)
        return out
    i = int(np.argmax(e))
    idx = np.unravel_index(i, e.shape)
    out.update(
        max_err=float(e.flat[i]),
        worst_index=[int(v) for v in idx],
        got=float(got[idx]),
        ref=float(ref[idx]),
    )
    return out
