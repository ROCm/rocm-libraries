# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The hipdnn_bench timing options `generate` forwards (`--bench-*`) and the limits the bench
puts on them."""

from __future__ import annotations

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


def bench_options(args) -> dict:
    """The bench timing options `args` gives, by `bench_options` key; {} means the defaults."""
    return {
        key: value
        for attribute, _, key, _ in BENCH_OPTIONS
        if (value := getattr(args, attribute, None)) is not None
    }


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
    The argparse types already hold each option to the bench's own parsing bounds."""
    if options.get("warmup", BENCH_DEFAULTS["warmup"]) < 1:
        raise ValueError(
            "--bench-warmup must be at least 1 for engine-level collection"
        )
    if not 0 < options.get("stability", BENCH_DEFAULTS["stability"]) < 1:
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

