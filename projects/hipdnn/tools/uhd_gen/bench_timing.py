# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The hipdnn_bench timing options `generate` forwards (`--bench-*`), the limits the bench
puts on them, and the timing basis a collection's recorded `bench_options` stand for."""

from __future__ import annotations

import math
import struct
from collections import Counter
from typing import Any, Iterable

#: The hipdnn_bench timing options generate forwards: (generate attribute, hipdnn_bench flag,
#: collection-manifest `bench_options` key, per-row column). Each is passed only when given,
#: so a run that gives none runs the bench's defaults with the command line it always had.
BENCH_OPTIONS = (
    ("bench_min_timed_ms", "--min-timed-ms", "min_timed_ms", "benchMinTimedMs"),
    ("bench_warmup", "--warmup", "warmup", "benchWarmup"),
    ("bench_stability", "--stability", "stability", "benchStability"),
    (
        "bench_max_iterations",
        "--max-iterations",
        "max_iterations",
        "benchMaxIterations",
    ),
)

#: The field of a hipdnn_bench `--collect-immediate` response that reports each option it ran
#: under (TimedFloor.hpp `writeImmediateSettings`; `min_timed_ms` and `max_timed_iterations`
#: only under a floor). `warmup_iterations` counts the warmup runs done (HipdnnBench.cpp),
#: which a valid response completed in full; `stability_threshold` is the bench's `float` at
#: double precision.
RESPONSE_FIELDS = {
    "min_timed_ms": "min_timed_ms",
    "warmup": "warmup_iterations",
    "stability": "stability_threshold",
    "max_iterations": "max_iterations",
    "max_timed_iterations": "max_timed_iterations",
}

#: hipdnn_bench's defaults for those options (HipdnnBench.cpp `Options`), so recorded options
#: compare by what the bench ran: `{}` and `{"warmup": 10}` are one basis.
BENCH_DEFAULTS = {
    "min_timed_ms": 0.0,
    "warmup": 10,
    "stability": 0.05,
    "max_iterations": 100,
}

#: The bench's stability window (`AutotuneConfig::windowSize`): immediate collection
#: refuses a `--max-iterations` below it.
STABILITY_WINDOW = 3

#: hipdnn_bench's default `--max-timed-iterations`, which generate does not forward: under a
#: floor the bench refuses a `--max-iterations` above it.
MAX_TIMED_ITERATIONS = 10000

#: Every option a timing basis holds, by `bench_options` key, with the column a row records
#: it under and the bench's default: those generate forwards, and the floor's cap on its
#: timings (`--max-timed-iterations`), which only a floored response reports and which
#: bounds a floored label alone.
BASIS_COLUMNS = {
    **{key: column for _, _, key, column in BENCH_OPTIONS},
    "max_timed_iterations": "benchMaxTimedIterations",
}
BASIS_DEFAULTS = {**BENCH_DEFAULTS, "max_timed_iterations": MAX_TIMED_ITERATIONS}

#: The most hipdnn_bench's `int` options (`--warmup`, `--max-iterations`) can hold; its
#: parser refuses a larger value.
MOST_INT = 2**31 - 1


def as_bench_float(value: float) -> float:
    """`value` as hipdnn_bench holds a `float` option (`--stability`): rounded to single
    precision, infinite past its range."""
    try:
        return struct.unpack("f", struct.pack("f", value))[0]
    except OverflowError:
        return math.copysign(math.inf, value)


def shortest_bench_float(value: float) -> float:
    """The shortest decimal hipdnn_bench reads as the same `float` as `value`, which it
    reports at double precision (`stability_threshold`): what the request gave."""
    target = as_bench_float(value)
    for digits in range(1, 10):
        shortest = float(f"{target:.{digits}g}")
        if as_bench_float(shortest) == target:
            return shortest
    return target


def as_bench_ran(options: dict) -> dict:
    """`options` (by `bench_options` key) in the one form of what the bench runs: the
    stability as the shortest decimal of the bench's `float`, so a request, the flag it
    forwards and the bench's report of it agree."""
    if "stability" not in options:
        return dict(options)
    return {**options, "stability": shortest_bench_float(options["stability"])}


def bench_options(args) -> dict:
    """The bench timing options `args` gives, by `bench_options` key, as the bench runs them
    (`as_bench_ran`); {} means the defaults."""
    return as_bench_ran(
        {
            key: value
            for attribute, _, key, _ in BENCH_OPTIONS
            if (value := getattr(args, attribute, None)) is not None
        }
    )


def bench_option_flags(options: dict) -> list[str]:
    """`options` (as `bench_options` returns them) as hipdnn_bench arguments."""
    flags = []
    for _, flag, key, _ in BENCH_OPTIONS:
        if key in options:
            flags.extend([flag, str(options[key])])
    return flags


def bench_option_columns(options: dict) -> dict:
    """`options` as the columns each measured row records them under."""
    return {
        column: options[key] for _, _, key, column in BENCH_OPTIONS if key in options
    }


def check_immediate_options(options: dict) -> None:
    """Refuse what hipdnn_bench refuses for `--collect-immediate` (HipdnnBench.cpp
    `parseArguments`), so a request fails here and not in every bench process it starts.
    The argparse types already hold each option to the bench's own parsing bounds; the
    stability is judged as the bench holds it, in single precision."""
    if options.get("warmup", BENCH_DEFAULTS["warmup"]) < 1:
        raise ValueError(
            "--bench-warmup must be at least 1 for engine-level collection"
        )
    stability = as_bench_float(options.get("stability", BENCH_DEFAULTS["stability"]))
    if not 0 < stability < 1:
        raise ValueError(
            "--bench-stability must be above 0 and below 1 for engine-level collection"
        )
    iterations = options.get("max_iterations", BENCH_DEFAULTS["max_iterations"])
    if iterations < STABILITY_WINDOW:
        raise ValueError(
            f"--bench-max-iterations must be at least the bench's stability window "
            f"({STABILITY_WINDOW}) for engine-level collection"
        )
    if options.get("min_timed_ms", 0) > 0 and iterations > MAX_TIMED_ITERATIONS:
        raise ValueError(
            f"--bench-max-iterations above {MAX_TIMED_ITERATIONS} exceeds the bench's cap on a "
            "floored measurement's timings (--max-timed-iterations, which generate does not "
            "pass)"
        )


def timing_basis(options: dict | None) -> dict:
    """What the bench ran under recorded `bench_options`, defaults filled in, in the form of
    `as_bench_ran`, so options recorded as typed compare by what the bench ran. Unrecorded
    (None) is the defaults: before `bench_options` was recorded, generate passed none. The
    floor's cap belongs to a floored basis only: without a floor the bench does not apply
    it."""
    basis = as_bench_ran({**BASIS_DEFAULTS, **(options or {})})
    if not basis["min_timed_ms"] > 0:
        del basis["max_timed_iterations"]
    return basis


def training_bases(frame) -> list[dict]:
    """The timing bases of `frame`'s rows (a pandas DataFrame) by their `bench*` columns, each
    with defaults filled in and how many rows have it, so a model records what its labels
    were timed under. A row without the columns ran the bench's defaults."""
    columns = {
        column: key for key, column in BASIS_COLUMNS.items() if column in frame.columns
    }
    counts: Counter = Counter()
    for values in frame[list(columns)].itertuples(index=False, name=None):
        options = {
            key: type(BASIS_DEFAULTS[key])(value)
            for key, value in zip(columns.values(), values)
            if value is not None and value == value  # NaN: a row without the option
        }
        counts[tuple(sorted(timing_basis(options).items()))] += 1
    return [
        {"bench_options": dict(basis), "rows": rows}
        for basis, rows in sorted(counts.items())
    ]


def _describe(basis: dict) -> str:
    changed = {k: v for k, v in basis.items() if v != BASIS_DEFAULTS.get(k)}
    if not changed:
        return "the bench's defaults"
    return ", ".join(f"{key}={value}" for key, value in sorted(changed.items()))


def timing_basis_warning(contributions: Iterable[dict[str, Any]]) -> str | None:
    """Why `contributions` were measured under different hipdnn_bench timing options, naming
    each basis and how many contributions have it, or None when they share one."""
    counts = Counter(
        _describe(timing_basis(c.get("bench_options"))) for c in contributions
    )
    if len(counts) < 2:
        return None
    named = "; ".join(
        f"{basis} ({count} contribution{'s' if count > 1 else ''})"
        for basis, count in sorted(counts.items())
    )
    return (
        f"contributions were measured under different hipdnn_bench timing options: {named}. "
        "Training keeps each shape's lowest avgTimeMs across them, so the labels mix timing "
        "bases; keep collections measured under different options in separate datasets "
        "unless that is intended"
    )
