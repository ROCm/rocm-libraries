# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from __future__ import annotations

"""hipBLASLt log file parsing and processing utilities.

Handles reading, parsing, and manipulation of hipBLASLt YAML log files.
Provides functions for log summarization, benchmark configuration generation,
and GEMM operation analysis.

Key functions:
    parse: Parse yaml/csv (log file) files into DataFrame or dictionary format.
    summarize: Analyze logs and filter by contribution thresholds.
    benchmark: Generate and run benchmarks from log configurations.
    update: Modify benchmark configurations with timing parameters.
    adaptive_fields: Build the hipblaslt-bench adaptive timing fields of a row.
    realign_rows: Reorder benchmark results to match original row order.
"""

import yaml
import pandas as pd
import numpy as np
import copy
import math
import logging
import re

from collections import Counter
from pathlib import Path
from typing import Sequence, List, Tuple, Optional

from geko.constants import LOG_FIELDS, GEMM_LOG_FIELDS, GEMM_FIELDS
from geko.bench.utils import ensure_scale_columns
from geko import bench
from geko.bench.utils import update_lib_source
from geko.utils import parse_devices


logger = logging.getLogger("GEKO")


def update_compute_type(compute_type: str) -> str:
    """Ensure compute type has proper 'c_' prefix format.

    Args:
        compute_type (str): Compute type string to normalize.

    Returns:
        str: Compute type with 'c_' prefix prepended when the input encodes a
            scalar FP size (contains "32" or "64") and is not already prefixed.
            Otherwise the input string is returned unchanged.
    """
    if compute_type.startswith("c_"):
        return compute_type
    if "32" in compute_type or "64" in compute_type:
        return "c_" + compute_type
    return compute_type


def read(log_file: str | Path) -> List[dict]:
    """Read and parse a YAML log file with error handling.

    Args:
        log_file (str | Path): Path to YAML log file.

    Returns:
        List[dict]: List containing parsed YAML data.

    Note:
        Handles malformed YAML by cleaning common formatting issues
        like trailing commas and extra separators.
    """
    try:
        with open(log_file) as f:
            data = yaml.safe_load(f)
    except yaml.parser.ParserError:
        with open(log_file) as f:
            content = f.read()
        content = content.replace(": ,", "")
        content = content.replace(",  ,", ",")
        content = content.replace(", ,", ",")
        data = yaml.safe_load(content)
    return data


def parse(log_file: str | Path, as_df: bool = False, fmt: str = None) -> pd.DataFrame | List[dict]:
    """Parse hipBLASLt log file into DataFrame or dictionary format.

    Args:
        log_file (str | Path): Path to log file (YAML or CSV format).
        as_df (bool, optional): Whether to return DataFrame (True) or dict (False).
            Defaults to False.
        fmt (str, optional): File format override ('yaml' or 'csv'),
            auto-detected if None. Defaults to None.

    Returns:
        pd.DataFrame | List[dict]: DataFrame if as_df=True, otherwise dictionary
            of log records.

    Raises:
        ValueError: If unsupported file format specified.

    Note:
        - Automatically normalizes compute types and column names.
        - Handles both YAML and CSV input formats.
        - Filters columns to include only valid LOG_FIELDS.
    """
    log_file = Path(log_file)

    if fmt is None:
        fmt = "csv" if log_file.suffix.lower() == ".csv" else "yaml"

    if fmt.lower() not in ("csv", "yaml"):
        raise ValueError(f"File format {fmt} is not supported. Must be one of ('csv', 'yaml')")

    if fmt.lower() == "yaml":
        df = pd.DataFrame(read(log_file))
    else:
        df = pd.read_csv(log_file)

    df.rename({"m": "M", "n": "N", "k": "K"}, axis=1, inplace=True)

    ensure_scale_columns(df)

    if not all(fld in df.columns for fld in GEMM_LOG_FIELDS):
        raise ValueError(f"Log must have all fields: {GEMM_LOG_FIELDS}")

    if df[list(GEMM_LOG_FIELDS)].isnull().values.any():
        df_tmp = df[list(GEMM_LOG_FIELDS)] 
        raise ValueError(f"Log has missing values in fields: {tuple(df_tmp.columns[df_tmp.isnull().any()])}")

    df["compute_type"] = df["compute_type"].apply(update_compute_type)

    df = df[[c for c in df.columns if c in LOG_FIELDS]]
    if df.isnull().values.any():
        logger.warning(f"Dropping fields with missing values {tuple(df.columns[df.isnull().any()])}")
        df = df.dropna(axis=1)

    if "call_count" not in df.columns:
        df["call_count"] = 1
    if "function" not in df.columns:
        df["function"] = "matmul"
    if "scale_type" not in df.columns:
        df["scale_type"] = df["compute_type"].apply(lambda s: s.lstrip("c_").lstrip("x"))

    n_rows = len(df)
    df = df.groupby([c for c in df.columns if c != "call_count"], sort=False)["call_count"].sum().reset_index()
    if len(df) < n_rows:
        logger.warning(f"Duplicate rows found, their call counts have been aggregated")

    df = df.reindex(sorted(df.columns, key=lambda c: LOG_FIELDS.index(c)), axis=1)

    if as_df:
        return df

    return df.to_dict(orient="records")


def dump(data: dict, log_file: str | Path) -> None:
    """Save benchmark data to a YAML file.

    Args:
        data (dict): Dictionary containing benchmark data.
        log_file (str | Path): Output YAML file path.
    """
    with open(log_file, "w") as f:
        yaml.dump(data, f, default_flow_style=None, sort_keys=False, width=5000)


def _solution_groups_match(latency_file: str | Path, expected: list, actual: list) -> bool:
    """Check one complete hipblaslt-bench solution search per input GEMM."""
    # parse_benchmark_output keeps all [i]: rows, including the repeated
    # winner, but discards the supported count and Winner: marker. A partial
    # search can therefore parse successfully even with just its first row.
    groups = re.split(r"(?m)^\s*Is supported (\d+) / Total solutions: \d+", Path(latency_file).read_text())
    if len(groups) != 1 + 2 * len(expected) or "]:" in groups[0]:
        return False

    offset = 0
    found = []
    for count, block in zip(groups[1::2], groups[2::2]):
        supported = int(count)
        candidates, marker, winner = block.partition("Winner:")
        measured = candidates.count("]:")
        if not measured or measured + candidates.count("Skip solution:") != supported:
            return False
        # The client only emits a winner for searches with >1 supported solution.
        winner_rows = winner.count("]:")
        if supported > 1:
            if winner_rows != 1 or "Winner:" in winner:
                return False
        elif marker:
            return False
        end = offset + measured + winner_rows
        if end > len(actual) or any(key != actual[offset] for key in actual[offset:end]):
            return False
        found.append(actual[offset])
        offset = end
    return offset == len(actual) and Counter(found) == Counter(expected)


def verify_output(latency_file: str | Path, bench_file: str | Path) -> bool:
    """
    Verifies benchmark output correctness and that benchmark input and output match.

    Args:
        latency_file (str | Path): Path to the hipBLASLt benchmark output file.
        bench_file (str | Path): Path to the hipBLASLt benchmark input file.

    Returns:
        bool: Whether the output format is correct, and benchmark input and output match.
    """

    try:
        if bench.incomplete_file(latency_file).is_file():
            return False
        df = bench.utils.parse_benchmark_output(latency_file)
        # parse() aggregates repeated rows and drops requested_solution_num.
        rows = parse(bench_file) if Path(bench_file).suffix.lower() == ".csv" else read(bench_file)
        inputs, results, key = _matching_frames(rows, df)
        expected = list(inputs[key].itertuples(index=False, name=None))
        actual = list(results[key].itertuples(index=False, name=None))
        if all(row.get("requested_solution_num") == -1 for row in rows):
            # Pruning indexes the library by this field; an empty or truncated
            # index is not usable even if the timing row itself was complete.
            if any(row.get("print_kernel_info") for row in rows) and (df["solutionIdx"].astype(int) < 0).any():
                return False
            return _solution_groups_match(latency_file, expected, actual)
        return Counter(expected) == Counter(actual)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError, yaml.YAMLError):
        return False


# Extra fields (beyond GEMM_LOG_FIELDS) that hipblaslt-bench echoes back in its
# raw output under the same names used in bench yaml rows/LOG_FIELDS. Ordered
# by how likely they are to distinguish otherwise-identical GEMM shapes.
# Note: scaleA/scaleB are already part of GEMM_LOG_FIELDS (the core merge key),
# so they are intentionally omitted here.
_EXTRA_MATCH_FIELDS = (
    "alpha",
    "beta",
    "scaleC",
    "scaleD",
    "swizzleA",
    "swizzleB",
    "scaleAlpha_vector",
    "gradient",
    "use_e",
    "bias_vector",
    "bias_source",
    "scale_type",
    "bias_type",
    "aux_type",
    "activation_type",
    "lda",
    "ldb",
    "ldc",
    "ldd",
    "stride_a",
    "stride_b",
    "stride_c",
    "stride_d",
)


def _matching_frames(rows: List[dict], df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, list]:
    """Normalize both sides and add shared fields only when they distinguish inputs."""
    names = {"m": "M", "n": "N", "k": "K"}
    inputs = pd.DataFrame(rows).rename(columns=names)
    results = df.rename(columns=names)
    for frame in (inputs, results):
        frame["compute_type"] = frame["compute_type"].apply(update_compute_type)
        ensure_scale_columns(frame)

    key = list(GEMM_LOG_FIELDS)
    duplicates = inputs.duplicated(subset=key).sum()
    for extra in _EXTRA_MATCH_FIELDS:
        if not duplicates:
            break
        if extra not in inputs or extra not in results:
            continue
        remaining = inputs.duplicated(subset=key + [extra]).sum()
        if remaining < duplicates:
            key.append(extra)
            duplicates = remaining
    return inputs, results, key


def realign_rows(rows: List[dict], df: pd.DataFrame) -> pd.DataFrame:
    """Reorder benchmark results to match the original row order.

    Multi-device runs complete chunks out of order, so a dataframe (from the
    concatenated output) may not be in the same order as ``rows``. This
    realigns them via a merge keyed on GEMM_LOG_FIELDS, progressively adding
    extra fields (beta, bias, scale, etc.) only when needed to disambiguate
    rows that share identical GEMM_LOG_FIELDS but differ in other bench
    parameters.

    Args:
        rows (List[dict]): Original bench rows (LOG_FIELDS convention, M/N/K uppercase).
        df (pd.DataFrame): Benchmark results (GEMM_FIELDS convention, m/n/k lowercase).

    Returns:
        pd.DataFrame: df reordered/merged to match rows, one row per entry in rows.

    Raises:
        ValueError: If rows cannot be uniquely matched even after using all
            available disambiguating fields.
    """
    df_rows, df, key = _matching_frames(rows, df)
    if df_rows.duplicated(subset=key).any():
        raise ValueError(
            f"Bench rows contain duplicate GEMM shapes/types that cannot be "
            f"disambiguated even using {key}; cannot uniquely realign probe "
            f"results to the original row order."
        )
    return df_rows.merge(df, on=key, how="left")


# Defaults of the adaptive timing configuration. Everything except the noise,
# stability and iteration knobs is expressed relative to the measurement time.
ADAPTIVE_WARMUP_MULT = 0.4  # warmup_time = ADAPTIVE_WARMUP_MULT * measure_time
ADAPTIVE_CEIL_MULT = 4.0  # max_measure_time = ADAPTIVE_CEIL_MULT * measure_time
ADAPTIVE_MIN_SAMPLES = 500  # sample_time = measure_time / ADAPTIVE_MIN_SAMPLES
ADAPTIVE_NOISE_THRESHOLD = 0.005
ADAPTIVE_MIN_ITERS = 20
ADAPTIVE_MAX_ITERS = 10000
ADAPTIVE_STABILITY_THRESHOLD = 0.05
ADAPTIVE_STABILITY_WINDOW = 32
ADAPTIVE_STABILITY_INTERVAL = 16

# Row fields that enable/tune hipblaslt-bench adaptive timing.
ADAPTIVE_ROW_KEYS = (
    "adaptive",
    "sample_time",
    "min_iters",
    "max_iters",
    "stability_threshold",
    "stability_window",
    "stability_interval",
    "warmup_time",
    "measure_time",
    "max_measure_time",
    "noise_threshold",
)


def adaptive_fields(
    measure_time: float,
    warmup_mult: float = ADAPTIVE_WARMUP_MULT,
    ceil_mult: float = ADAPTIVE_CEIL_MULT,
    min_samples: float = ADAPTIVE_MIN_SAMPLES,
    noise_threshold: float = ADAPTIVE_NOISE_THRESHOLD,
    min_iters: int = ADAPTIVE_MIN_ITERS,
    max_iters: int = ADAPTIVE_MAX_ITERS,
    stability_threshold: float = ADAPTIVE_STABILITY_THRESHOLD,
    stability_window: int = ADAPTIVE_STABILITY_WINDOW,
    stability_interval: int = ADAPTIVE_STABILITY_INTERVAL,
) -> dict:
    """Build the hipblaslt-bench adaptive timing fields of a benchmark row.

    With adaptive timing the bench warms up, then accumulates timed samples until
    the relative standard error of the mean drops below ``noise_threshold``, the
    robust spread plateaus, or a ceiling is reached, instead of running a fixed
    number of iterations.

    Args:
        measure_time (float): Minimum total measurement time in milliseconds.
        warmup_mult (float, optional): Warmup time as a multiple of measure_time.
            Defaults to 0.4.
        ceil_mult (float, optional): Measurement ceiling as a multiple of
            measure_time. Defaults to 4.0.
        min_samples (float, optional): Number of timed samples that fit in the
            measurement floor (sample_time = measure_time / min_samples).
            Defaults to 500.
        noise_threshold (float, optional): Target relative standard error of the
            mean. Defaults to 0.005.
        min_iters (int, optional): Floor on total timed iterations. Defaults to 20.
        max_iters (int, optional): Ceiling on total timed iterations. Defaults to 10000.
        stability_threshold (float, optional): Robust spread plateau threshold.
            Defaults to 0.05.
        stability_window (int, optional): Number of samples in the stability
            window. Defaults to 32.
        stability_interval (int, optional): Number of samples between stability
            checks. Defaults to 16.

    Returns:
        dict: Fields to merge into a benchmark row, keys listed in ADAPTIVE_ROW_KEYS.

    Raises:
        ValueError: If measure_time or min_samples is not positive.
    """
    measure_time = float(measure_time)
    if not measure_time > 0:
        raise ValueError(f"Adaptive timing requires a positive measure_time, got {measure_time}")
    if not min_samples > 0:
        raise ValueError(f"min_samples must be positive, got {min_samples}")
    return {
        "adaptive": True,
        "sample_time": measure_time / min_samples,
        "min_iters": min_iters,
        "max_iters": max_iters,
        "stability_threshold": stability_threshold,
        "stability_window": stability_window,
        "stability_interval": stability_interval,
        "warmup_time": warmup_mult * measure_time,
        "measure_time": measure_time,
        "max_measure_time": ceil_mult * measure_time,
        "noise_threshold": noise_threshold,
    }


def update(
    data: List[dict] | str | Path,
    latency: Sequence[float] | np.ndarray = None,
    duration: float = 0.5,
    iters: int = 100,
    cold_iters: int = 20,
    rotating: int = 512,
    beta: bool = None,
    flush: bool = None,
    aux: bool = False,
    print_kernel_info: bool = True,
    adaptive: bool = True,
    warmup_mult: float = ADAPTIVE_WARMUP_MULT,
    ceil_mult: float = ADAPTIVE_CEIL_MULT,
    min_samples: float = ADAPTIVE_MIN_SAMPLES,
    noise_threshold: float = ADAPTIVE_NOISE_THRESHOLD,
    min_iters: int = ADAPTIVE_MIN_ITERS,
    max_iters: int = ADAPTIVE_MAX_ITERS,
    stability_threshold: float = ADAPTIVE_STABILITY_THRESHOLD,
    stability_window: int = ADAPTIVE_STABILITY_WINDOW,
    stability_interval: int = ADAPTIVE_STABILITY_INTERVAL,
) -> Tuple[List[dict], Optional[str]]:
    """Update benchmark configuration.

    Args:
        data (List[dict] | str | Path]): Benchmark data list or file path to update.
        latency (Sequence[float], optional): Expected latencies for duration calculation.
            Defaults to None.
        duration (float, optional): Target benchmark duration in seconds. With
            adaptive timing this is the measurement time. Defaults to 0.5.
        iters (int, optional): Number of benchmark iterations.
            Defaults to 100.
        cold_iters (int, optional): Number of warm-up iterations.
            Defaults to 20.
        rotating (int, optional): Memory rotation parameter.
            Defaults to 512.
        beta (bool, optional): If set, whether to non-zero beta values.
            Defaults to None.
        flush (bool, optional): If set, whether to flush GPU caches.
            Defaults to None.
        aux (bool, optional): Whether to include auxiliary data types.
            Defaults to False.
        print_kernel_info (bool, optional): Whether to print kernel information.
            Defaults to True.
        adaptive (bool, optional): Whether to use adaptive timing. Adaptive
            warmup and sampling are derived from ``duration``; ``iters`` and
            ``cold_iters`` are still set but ignored by the bench. When False,
            any adaptive field already present in a row is removed.
            Defaults to True.
        warmup_mult, ceil_mult, min_samples, noise_threshold, min_iters,
            max_iters, stability_threshold, stability_window,
            stability_interval: Adaptive timing knobs, see ``adaptive_fields``.
            Ignored when ``adaptive`` is False.

    Returns:
        Tuple[List[dict], Optional[str]] |  Tuple[List[dict]]: A tuple containing:
            - updated_data: The updated benchmark data.
            - output_file_path (optional): File path (if data was provided as list).

    Raises:
        TypeError: If unknown data format or invalid latency sequence.
        ValueError: If latency has different length w.r.t. data.

    Note:
        Dynamically adjusts iteration counts based on expected latencies
        to achieve target benchmark duration.
    """
    adaptive_row = None
    if adaptive:
        adaptive_row = adaptive_fields(
            duration * 1000.0,  # duration is in seconds, measure_time in ms
            warmup_mult=warmup_mult,
            ceil_mult=ceil_mult,
            min_samples=min_samples,
            noise_threshold=noise_threshold,
            min_iters=min_iters,
            max_iters=max_iters,
            stability_threshold=stability_threshold,
            stability_window=stability_window,
            stability_interval=stability_interval,
        )

    output_file = None
    if isinstance(data, (str, Path)):
        log_file = Path(data)
        output_file = str(log_file.with_suffix("")) + "_upd.yaml"
        data = parse(log_file)
    elif isinstance(data, List):
        data = copy.deepcopy(data)
    else:
        raise TypeError(f"Unknown format")

    if latency is not None:
        if not isinstance(latency, (Sequence, np.ndarray)):
            raise TypeError(f"latency must be None or a sequence")
        if len(latency) != len(data):
            raise ValueError(f"input data and latency lengths must match: {len(data)} vs {len(latency)}")

    for i, row in enumerate(data):
        if "function" not in row:
            row["function"] = "matmul"
        if "initialization" not in row:
            row["initialization"] = "trig_float"

        row["compute_type"] = update_compute_type(row["compute_type"])
        row.setdefault("scaleA", 0)
        row.setdefault("scaleB", 0)
        if "scale_type" not in row:
            row["scale_type"] = row["compute_type"].lstrip("c_").lstrip("x")

        if "aux_type" in row and not aux:
            del row["aux_type"]
        if "solution_index" in row:
            del row["solution_index"]
        if "algo_method" in row:
            del row["algo_method"]

        if flush is not None:
            row["flush"] = flush
        if beta is not None:
            row["beta"] = float(beta)

        row["rotating"] = rotating
        row["use_gpu_timer"] = True
        row["print_kernel_info"] = print_kernel_info

        if latency is not None and duration > 0 and latency[i] > 0:
            iters = math.ceil(duration * 1e6 / float(latency[i]))
            row["iters"] = iters
            row["cold_iters"] = iters
        else:
            row["iters"] = iters
            row["cold_iters"] = cold_iters

        for key in ADAPTIVE_ROW_KEYS:
            row.pop(key, None)
        if adaptive_row is not None:
            row.update(adaptive_row)

    if output_file is None:
        return (data,)

    logger.info(f"Saved updated benchmark file to '{output_file}'")
    dump(data, output_file)

    return data, output_file


def benchmark(
    hipblaslt_path: str | Path,
    log_file: str | Path,
    benchmark_dir: str | Path,
    latency: Sequence[float] = None,
    duration: float = 0.5,
    iters: int = 100,
    cold_iters: int = 20,
    rotating: int = 512,
    beta: bool = False,
    flush: bool = True,
    aux: bool = False,
    device: int = 0,
    bench_freq: bool = False,
    custom_lib_dir: str | Path | None = None,
    adaptive: bool = True,
) -> pd.DataFrame:
    """Run benchmark from log file configuration.

    Args:
        hipblaslt_path (str | Path): Path to hipBLASLt installation.
        log_file (str | Path): Input log file with GEMM operations.
        benchmark_dir (str | Path): Output directory for benchmark files.
        latency (Sequence[float], optional): Expected latencies for timing adjustment.
            Defaults to None.
        duration (float, optional): Target benchmark duration in seconds.
            Defaults to 0.5.
        iters (int, optional): Number of benchmark iterations.
            Defaults to 100.
        cold_iters (int, optional): Number of warm-up iterations.
            Defaults to 20.
        rotating (int, optional): Memory rotation parameter.
            Defaults to 512.
        beta (bool, optional): Whether to use non-zero beta values.
            Defaults to True.
        flush (bool, optional): Whether to flush GPU caches.
            Defaults to True.
        aux (bool, optional): Whether to include auxiliary data types.
            Defaults to False.
        device (int, optional): GPU device ID for benchmarking.
            Defaults to 0.
        bench_freq (bool, optional): Forwarded to bench.run (controls
            HIPBLASLT_BENCH_FREQ). Defaults to False.
        custom_lib_dir (str | Path | None, optional): Optional built custom
            library directory. If provided, forwarded to bench.run.
        adaptive (bool, optional): Whether to use adaptive timing, see update.
            Defaults to True.

    Returns:
        pd.DataFrame: DataFrame with benchmark results.
    """
    log_file = Path(log_file)
    data = update(
        parse(log_file),
        latency=latency,
        duration=duration,
        iters=iters,
        cold_iters=cold_iters,
        rotating=rotating,
        beta=beta,
        flush=flush,
        aux=aux,
        adaptive=adaptive,
    )[0]

    benchmark_dir = Path(benchmark_dir)
    benchmark_dir.mkdir(parents=True, exist_ok=True)
    bench_file = benchmark_dir / (log_file.stem + ".yaml")
    dump(data, bench_file)

    output_file = bench_file.with_suffix(".out")
    df = bench.run(
        hipblaslt_path, bench_file, output_file,
        custom_lib_dir=custom_lib_dir,
        devices=[device], cache=False, bench_freq=bench_freq,
    )
    return df


def summarize(
    hipblaslt_path: str | Path,
    log_file: str | Path,
    output_dir: str | Path = ".",
    devices: Sequence[int] | None = None,
    keep_thr: float = 0.0,
    cache: bool = False,
    use_standard_benchmark: bool = False,
    benchmark_duration: float = 0.5,
    bench_freq: bool = False,
    device: int | None = None,
    custom_lib_dir: str | Path | None = None,
    force_benchmark: bool = False,
    adaptive: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Analyze and summarize GEMM operations from hipBLASLt log file.

    Processes log files to extract unique GEMM types and optionally
    filters by performance contribution threshold. Pass adaptive=False for a
    fast probe of the timings (fixed 100 timed and 20 cold iterations),
    enough to rank GEMMs by importance but not to measure them accurately.

    Args:
        hipblaslt_path (str | Path): Path to hipBLASLt installation.
        log_file (str | Path): Input hipBLASLt log file (YAML format).
        output_dir (str | Path, optional): Output directory for summary files.
            Defaults to ".".
        devices (Sequence[int], optional): GPU device IDs used by the load
            balancer for benchmarking (if keep_thr > 0). Defaults to range(1).
        keep_thr (float, optional): Minimum percentage contribution threshold
            for filtering. Defaults to 0.0.
        cache (bool, optional): Whether to use cached benchmark results.
            Forwarded to bench.run (ignored when use_standard_benchmark).
            Defaults to False.
        use_standard_benchmark (bool, optional): When True, use
            bench.standard_benchmark (probe + per-row iteration scaling)
            instead of bench.run. Defaults to False.
        benchmark_duration (float, optional): Only used when adaptive timing
            is enabled (measurement time in seconds) or when
            use_standard_benchmark=True (target seconds for each cold and
            timed phase). Defaults to 0.5.
        bench_freq (bool, optional): Forwarded to bench.run or
            bench.standard_benchmark (controls HIPBLASLT_BENCH_FREQ).
            Ignored when keep_thr == 0 because that branch skips
            benchmarking entirely. Defaults to False.
        device (int, optional): Backward-compatible single-device alias.
            If set, overrides devices.
        custom_lib_dir (str | Path | None, optional): Optional built custom
            library directory used for benchmark-based summarize paths.
        force_benchmark (bool, optional): If True, forces benchmarking even if 
            keep_thr is 0. Defaults to False.
        adaptive (bool, optional): Whether to benchmark with adaptive timing,
            see update. Defaults to True.

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame]: DataFrames with summarized and unique GEMM operations, filtered by threshold
            if specified.

    Raises:
        RuntimeError: If the benchmark did not produce a result for every
            GEMM, for example because a device hung.

    Note:
        - When keep_thr > 0: runs benchmarks and filters by contribution percentage.
        - Creates CSV files with performance analysis and unique GEMM list.
        - Groups identical GEMM types and aggregates call counts.
    """
    log_file = Path(log_file)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if device is not None:
        devices = [device]
    if devices is None:
        devices = [0]
    devices = parse_devices(devices)

    data = update(parse(log_file, as_df=False), duration=benchmark_duration, adaptive=adaptive)[0]
    logger.info(f"Working on '{log_file}' with {len(data)} GEMMs...")

    # no need to benchmark if keep_thr=0 (tune all sizes), build summary from log file
    if not force_benchmark and keep_thr == 0.0:
        logger.info("keep_thr=0: skipping benchmarks, building summary from log file")
        tmp_df = pd.DataFrame(data).rename(columns={"M": "m", "N": "n", "K": "k"})
        summary_df = tmp_df[[c for c in tmp_df.columns if c in GEMM_FIELDS]].copy()
        summary_df["call_count"] = tmp_df["call_count"] if "call_count" in tmp_df.columns else 1
    else:
        # benchmark and build summary
        log_file = output_dir / (log_file.stem + ".yaml")
        dump(data, log_file)

        output_file = log_file.with_suffix(".out")
        if use_standard_benchmark:
            summary_df = bench.standard_benchmark(
                hipblaslt_path,
                log_file,
                output_file,
                custom_lib_dir=custom_lib_dir,
                devices=devices,
                duration=benchmark_duration,
                adaptive=adaptive,
                bench_freq=bench_freq,
            )
        else:
            summary_df = bench.run(
                hipblaslt_path, log_file, output_file,
                custom_lib_dir=custom_lib_dir,
                devices=devices, cache=cache, bench_freq=bench_freq,
            )

        # The summary ranks every GEMM by its share of the total time, so it
        # cannot be built from part of the workload.
        retry_file = bench.incomplete_file(output_file)
        if retry_file.is_file():
            raise RuntimeError(
                f"Benchmark of '{log_file}' is incomplete, so the workload was not summarized. "
                f"The GEMMs without a result are in '{retry_file}'"
            )

        # add lib_source column
        match_table_path = Path(hipblaslt_path / "build/release/device-library/MatchTable.yaml")
        summary_df = update_lib_source(summary_df, match_table_path)

        # Join only the counts in result order. Keep the raw benchmark columns
        # (including lowercase m/n/k and unsuffixed alpha/beta) in the summary.
        inputs, results, key = _matching_frames(data, summary_df)
        if "call_count" not in inputs:
            inputs["call_count"] = 1
        counts = results[key].merge(inputs[key + ["call_count"]], on=key, how="left", validate="one_to_one")
        if len(counts) != len(inputs) or counts["call_count"].isna().any():
            raise RuntimeError(f"Benchmark results do not match the workload in '{log_file}'")
        summary_df["call_count"] = counts["call_count"].to_numpy()
        summary_df["total (us)"] = summary_df["call_count"] * summary_df["us"]
        summary_df["% of total"] = 100 * summary_df["total (us)"] / summary_df["total (us)"].sum()
        summary_df = summary_df.sort_values("total (us)", ascending=False, ignore_index=True)

        logger.info(f"Min GEMM contribution percentage: {summary_df['% of total'].min()}")
        logger.info(f"Max GEMM contribution percentage: {summary_df['% of total'].max()}")

        keep = summary_df.groupby(list(GEMM_FIELDS))["% of total"].transform(lambda g: g.sum() >= keep_thr)
        logger.info(f"Removed {len(summary_df) - keep.sum()} out of {len(summary_df)} GEMMs after filtering")
        summary_df = summary_df[keep]

    csv_file = output_dir / "summary.csv"
    summary_df.to_csv(csv_file, index=False)
    logger.info(f"Saved CSV summary in '{csv_file}'")

    uniq_df = summary_df[list(GEMM_FIELDS)].drop_duplicates().reset_index(drop=True)
    logger.info(f"Found {len(uniq_df)} unique GEMMs after filtering")

    csv_file = output_dir / "gemms.csv"
    uniq_df.to_csv(csv_file, index=False)
    logger.info(f"Saved unique GEMMs in '{csv_file}'")

    return summary_df, uniq_df
