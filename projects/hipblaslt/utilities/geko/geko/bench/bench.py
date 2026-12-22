# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from __future__ import annotations

"""Core benchmarking functionality for kernel performance evaluation.

Executes hipblaslt-bench tool with custom configurations and parses results
into structured DataFrames. Supports comparison between reference and tuned
solution libraries with accuracy verification.

Key functions:
    run: Execute single benchmark configuration.
    compare: Compare reference vs tuned kernel performance across libraries.
"""

import os
import copy
import math
import yaml
import glob
import logging
import pandas as pd
import numpy as np

from threading import Lock
from tqdm import tqdm
from pathlib import Path
from typing import List, Sequence

from geko.bench.utils import parse_benchmark_output, update_lib_source, is_built_custom_library
from geko import library
from geko.constants import GEMM_FIELDS, GEMM_LOG_FIELDS
from geko.bench import log
from geko.bench.log import verify_output, dump as dump_bench_yaml, read as read_bench_yaml
from geko.concurrency.runner import Runner, Worker
from geko.concurrency.utils import resolve_stall_timeout, run_monitored, stale_devices
from geko.utils import parse_devices

logger = logging.getLogger("GEKO")

__all__ = ["run", "standard_benchmark", "compare", "incomplete_file"]


UNIQ_COLS = (
    "hipblaslt-Gflops", 
    "hipblaslt-GB/s", 
    "us", 
    "error", 
    "kernel", 
    "solution", 
    "lib", 
    "lib_source", 
    "solutionIdx",
    "lowest_avg_freq", 
    "lowest_median_freq", 
    "avg_MCLK", 
    "median_MCLK",
    # Adaptive timing outputs: measured per run, so they must not be merge keys.
    "batch",
    "samples",
    "hot_iters",
    "mean_us",
    "min_us",
    "cv",
    "rel_iqr",
    "status",
)


def incomplete_file(output_file: str | Path) -> Path:
    """Return the path of the retry file that run keeps next to output_file.

    The file exists only while the results in output_file are incomplete. It is
    a benchmark YAML with the GEMMs that still have to be benchmarked, and can
    be passed to run or used as a workload to retry them.
    """
    output_file = Path(output_file)
    return output_file.with_name(f"{output_file.stem}_incomplete.yaml")


def run(
    hipblaslt_path: str | Path,
    bench_file: str | Path,
    output_file: str | Path,
    custom_lib_dir: str | Path = None,
    devices: Sequence[int] | None = None,
    cache: bool = False,
    bench_freq: bool = False,
    min_chunk_size: int = 1,
    silent: bool = False,
    stall_timeout: float | None = None,
) -> pd.DataFrame:
    """Execute hipBLASLt benchmark and parse results.

    Runs hipblaslt-bench with specified configuration and parses
    the output into a structured DataFrame.

    Every hipblaslt-bench process is monitored: it is killed when its output
    file has not changed for stall_timeout seconds (a hang), or when the
    workflow is asked to stop (SIGINT / SIGTERM / SIGHUP).

    Two consecutive independent stalls or an unkillable subprocess retire
    a device for the rest of this process. With several devices the
    other chunks carry on, and the GEMMs of every chunk that did not finish are
    automatically retried as single-GEMM items on the remaining healthy
    devices. Only GEMMs that still fail after the retry are written to
    incomplete_file(output_file); that file is removed once output_file is
    complete.

    Args:
        hipblaslt_path (str | Path): Path to hipBLASLt installation.
        bench_file (str | Path): YAML file with benchmark configuration.
        output_file (str | Path): Output file for benchmark results.
        custom_lib_dir (str | Path, optional): Custom library directory.
            Defaults to None.
        devices (Sequence[int], optional): GPU device IDs used by the 
            concurrency runner. Defaults to None, which is interpreted as [0].
        cache (bool, optional): Whether to use cached results if available.
            Defaults to False.
        bench_freq (bool, optional): If True, set HIPBLASLT_BENCH_FREQ=true so
            hipblaslt-bench collects clock frequency telemetry. Default is
            False to avoid the small collection/output overhead; enable when
            you actually want the frequency data. Defaults to False.
        silent (bool, optional): If True, disable progress logging. Defaults to False.
        stall_timeout (float, optional): Seconds hipblaslt-bench may leave its
            output file unchanged before it is killed as hung. 0 disables the
            check. Defaults to None, which reads GEKO_STALL_TIMEOUT and falls
            back to 900 seconds.

    Returns:
        pd.DataFrame: DataFrame with benchmark results including performance metrics.
            With several devices it holds only the rows that were produced
            when a chunk did not finish; check incomplete_file(output_file).

    Raises:
        ValueError: If the sole requested device is stale, hipblaslt-bench
            fails, hangs, or is stopped on a single device, or if stall_timeout
            is invalid.
        FileNotFoundError: If hipBLASLt path or benchmark file does not exist.
        SystemExit: With code 130 if the workflow is interrupted while
            hipblaslt-bench runs outside a concurrency runner.

    Note:
        Sets HIPBLASLT_TENSILE_LIBPATH environment variable when using custom library.
    """
    if devices is None:
        devices = [0]
    devices = parse_devices(devices)
    stall_timeout = resolve_stall_timeout(stall_timeout)

    hipblaslt_path = Path(hipblaslt_path)
    if not hipblaslt_path.is_dir():
        raise FileNotFoundError(f"hipBLASLt path not found: '{hipblaslt_path}'")

    bench_file = Path(bench_file)
    if not bench_file.is_file():
        raise FileNotFoundError(f"Benchmark file does not exist '{bench_file}")

    output_file = Path(output_file)
    if custom_lib_dir:
        custom_lib_dir = Path(custom_lib_dir)
        if not is_built_custom_library(custom_lib_dir):
            raise ValueError(
                f"Custom library in '{custom_lib_dir}' is not built. "
                "Expected files matching 'library/**/TensileLibrary_lazy_gfx*.dat'."
            )

    def hipblaslt_bench(_bench_file: Path, _output_file: Path, _device: int):
        cmd = hipblaslt_path / "build/release/clients/hipblaslt-bench"

        env = os.environ.copy()
        if bench_freq:
            env["HIPBLASLT_BENCH_FREQ"] = "true"
        if custom_lib_dir:
            lib_path = custom_lib_dir / "library"
            arch_dirs = list(lib_path.glob("gfx*"))
            if arch_dirs:
                lib_path = arch_dirs[0]
            env["HIPBLASLT_TENSILE_LIBPATH"] = str(lib_path)

        # Retried files have different names; identify a GEMM across chunk
        # splitting and search stages by its input shape and types.
        workload_ids = frozenset(
            tuple(row.get(k, row.get(k.lower())) for k in GEMM_LOG_FIELDS)
            for row in read_bench_yaml(_bench_file)
        )
        result = run_monitored(
            [cmd, "--yaml", _bench_file, "--device", str(_device)],
            _output_file,
            env=env,
            stall_timeout=stall_timeout,
            name=Path(_bench_file).name,
            device=_device,
            workload_ids=workload_ids,
        )
        if result.stalled:
            raise ValueError(
                f"hipblaslt-bench hung on device {_device}: no output for {stall_timeout:.0f}s. "
                f"Check '{_output_file}' for the last GEMM it reached"
            )
        if result.stopped:
            raise ValueError(f"hipblaslt-bench was stopped before it finished '{_bench_file}'")
        if not result.ok:
            raise ValueError(f"hipblaslt-bench failed to run, check '{_output_file}' for more information")
    
    prev_level = logger.level
    mute_for_progress = (logger.getEffectiveLevel() > logging.DEBUG) and silent
    if mute_for_progress:
        logger.setLevel(logging.WARNING)

    retry_file = incomplete_file(output_file)

    using_cache = cache and verify_output(output_file, bench_file)
    if using_cache:  # Using an old benchmark
        logger.info(f"Using cached output in '{output_file}'")
        if mute_for_progress:
            logger.setLevel(prev_level)
        retry_file.unlink(missing_ok=True)
        return parse_benchmark_output(output_file)

    # Retain the multi-device recovery contract even if just one GPU remains.
    requested_devices = devices
    devices = stale_devices.healthy(requested_devices)
    if len(devices) == 0:
        if mute_for_progress:
            logger.setLevel(prev_level)
        if len(requested_devices) > 1:
            output_file.parent.mkdir(parents=True, exist_ok=True)
            dump_bench_yaml(read_bench_yaml(bench_file), retry_file)
            logger.error("No healthy devices left. Unstarted benchmark saved in '%s'", retry_file)
            return pd.DataFrame()
        raise ValueError(
            f"Cannot benchmark '{bench_file}': every requested device {requested_devices} "
            "was marked stale after a hang"
        )
    if len(devices) < len(requested_devices):
        skipped = [d for d in requested_devices if d not in devices]
        logger.warning(f"Not benchmarking on stale devices {skipped}; using {devices}")

    if len(requested_devices) == 1:
        logger.info(
            f"Running hipblaslt-bench for '{bench_file}' in device {devices[0]}, output will be saved in '{output_file}'"
        )
        try:
            hipblaslt_bench(bench_file, output_file, devices[0])
        finally:
            if mute_for_progress:
                logger.setLevel(prev_level)
        retry_file.unlink(missing_ok=True)
        return parse_benchmark_output(output_file)

    workdir = output_file.parent / f"{output_file.stem}_chunks"
    workdir.mkdir(parents=True, exist_ok=True)

    attempted_on: dict[Path, int] = {}
    _queue_lock = Lock()

    class BenchWorker(Worker[Path]):
        """Worker that runs hipblaslt-bench for a given benchmark file."""

        def setup(self) -> None:
            self.bench_file = self.item
            
            if not self.bench_file.is_file():
                raise FileNotFoundError(f"Benchmark file does not exist '{self.bench_file}'")
           
            self.output_file = self.bench_file.with_suffix(".out")
            
        def run(self) -> bool:
            using_cache = cache and verify_output(self.output_file, self.bench_file)
            if using_cache:  # Using an old benchmark
                logger.info(f"Using cached output in '{self.output_file}'")
                return True
            logger.info(
                f"Running hipblaslt-bench for '{self.bench_file}' in device {self.device}, output will be saved in '{self.output_file}'"
            )

            with _queue_lock:
                attempted_on[self.item] = self.device
            hipblaslt_bench(self.bench_file, self.output_file, self.device)
            return verify_output(self.output_file, self.bench_file)

        def teardown(self) -> None:
            pass  # Merge only the items that Runner reports as successful.
    
    data = read_bench_yaml(bench_file)

    chunks = np.array_split(data, max(1, min(len(data) // min_chunk_size, len(devices))))
    items = []
    for i in range(len(chunks)):
        chunk_bench_file = workdir / f"chunk_{i}.yaml"
        dump_bench_yaml(chunks[i].tolist(), chunk_bench_file)
        items.append(chunk_bench_file)

    runner = Runner(
        items=items,
        worker_impl=BenchWorker,
        devices=devices,
        n_slots=1,
        estimate_workload_fn=None,
        job_logger_fn=None,
    )

    logger.info(f"Running benchmark with {len(chunks)} chunks across devices {devices[:len(chunks)]}")

    try:
        completed = runner(workdir, silent=silent)
    finally:
        if mute_for_progress:
            logger.setLevel(prev_level)

    # Retry failed and never-started chunks as single GEMMs. Failed logs are
    # diagnostic only: merging their prefixes would duplicate retried rows.
    unfinished = [item for item in items if item not in completed]

    healthy = stale_devices.healthy(devices)
    if len(unfinished) > 0 and len(healthy) > 0:
        retry_rows = [(item, row) for item in unfinished for row in read_bench_yaml(item)]
        retry_total = len(retry_rows)
        retry_items = []
        original_device = {}
        for j, (original, row) in enumerate(retry_rows):
            retry_file_j = workdir / f"retry_{j}.yaml"
            dump_bench_yaml([row], retry_file_j)
            retry_items.append(retry_file_j)
            original_device[retry_file_j] = attempted_on.get(original)

        logger.info(
            f"Retrying {retry_total} GEMMs from {len(unfinished)} failed chunks "
            f"as single-GEMM items on healthy devices {healthy}"
        )

        retry_runner = Runner(
            items=retry_items,
            worker_impl=BenchWorker,
            devices=healthy,
            avoid_device_fn=original_device.get,
            n_slots=1,
            estimate_workload_fn=None,
            job_logger_fn=None,
        )

        prev_level = logger.level
        mute_for_progress = (logger.getEffectiveLevel() > logging.DEBUG) and silent
        if mute_for_progress:
            logger.setLevel(logging.WARNING)
        try:
            retry_completed = retry_runner(workdir, silent=silent)
        finally:
            if mute_for_progress:
                logger.setLevel(prev_level)

        retry_failed = len(retry_items) - len(retry_completed)
        logger.info(
            f"Retry summary: passed {len(retry_completed)} out of {retry_total} GEMMs"
            + (f", {retry_failed} still failed" if retry_failed else "")
        )

        # Recompute unfinished from the retry: only GEMMs that still failed.
        succeeded = set(retry_completed)
        unfinished = [item for item in retry_items if item not in succeeded]
        completed.extend(retry_completed)

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w") as f:
        for item in completed:
            f.write(item.with_suffix(".out").read_text())
            f.write("\n")

    # GEMMs that still failed after the retry pass are kept for a manual retry.
    if len(unfinished) > 0:
        rows = [row for item in unfinished for row in read_bench_yaml(item)]
        dump_bench_yaml(rows, retry_file)
        logger.warning(
            f"Benchmark of '{bench_file}' is incomplete: {len(unfinished)} item(s) "
            f"({len(rows)} of {len(data)} GEMMs) did not finish. "
            f"They are saved in '{retry_file}' to be retried later"
        )
        if not completed:
            return pd.DataFrame()
    else:
        retry_file.unlink(missing_ok=True)

    return parse_benchmark_output(output_file)


def standard_benchmark(
    hipblaslt_path: str | Path,
    bench_file: str | Path,
    output_file: str | Path,
    custom_lib_dir: str | Path = None,
    devices: Sequence[int] | None = None,
    duration: float = 0.5,
    initial_iters: int = 10,
    initial_cold_iters: int = 2,
    bench_freq: bool = False,
    adaptive: bool = True,
) -> pd.DataFrame:
    """Run a standard benchmark of every row in a benchmark file.

    With adaptive timing (default) every row is run once with adaptive timing
    fields derived from duration, so no probe pass is needed. Without it, a probe
    benchmark runs first with initial_iters and initial_cold_iters, per-GEMM
    latency (us) is parsed, and cold_iters and iters are set on each row so the
    cold and timed phases each approximate duration seconds, using the same
    scaling rule as bench.log.update.

    Args:
        hipblaslt_path (str | Path): Path to hipBLASLt installation.
        bench_file (str | Path): YAML file with benchmark configuration.
        output_file (str | Path): Output file for the final benchmark results.
        custom_lib_dir (str | Path, optional): Custom library directory.
            Defaults to None.
        devices (Sequence[int], optional): GPU device IDs used by the 
            concurrency runner. Defaults to None, which is interpreted as [0] if not specified.
        duration (float, optional): With adaptive timing, the measurement time
            in seconds. Otherwise the target seconds for the cold phase and for
            the timed phase. Defaults to 0.5.
        initial_iters (int, optional): Timed iterations for the probe run
            (non-adaptive only). Defaults to 10.
        initial_cold_iters (int, optional): Cold iterations for the probe run
            (non-adaptive only). Defaults to 2.
        bench_freq (bool, optional): Forwarded to run for both probe and
            scaled passes. Defaults to False.
        adaptive (bool, optional): Whether to use adaptive timing. Rows may
            carry either timing style; the one selected here replaces it.
            Defaults to True.

    Returns:
        pd.DataFrame: DataFrame from the final benchmark (same columns as run).

    Raises:
        ValueError: If the YAML is not a non-empty list, hipblaslt-bench fails, the device
            ID is invalid, or probe output row count does not match the benchmark file.
        FileNotFoundError: If hipBLASLt path or benchmark file does not exist.

    Note:
        Benchmark passes call run with cache=False. Writes the scaled YAML (and, when
        not adaptive, the probe YAML) in the same directory as output_file, using
        output_file's stem in the filenames.
        Adaptive timing is about 2.4x faster than the 1 s fixed-iteration setting
        and its ratios are about 3.8x more repeatable.
    """
    if devices is None:
        devices = [0]
    bench_file = Path(bench_file)
    output_file = Path(output_file)
    if not bench_file.is_file():
        raise FileNotFoundError(f"Benchmark file does not exist '{bench_file}'")

    with open(bench_file) as f:
        rows = yaml.safe_load(f)
    if not isinstance(rows, list) or len(rows) == 0:
        raise ValueError(f"Benchmark file must be a non-empty YAML list: '{bench_file}'")

    # Rows may carry either timing style; the requested one replaces it.
    rows = copy.deepcopy(rows)
    for row in rows:
        for key in log.ADAPTIVE_ROW_KEYS:
            row.pop(key, None)

    scaled_yaml = output_file.parent / f"{output_file.stem}_standard_scaled.yaml"

    if adaptive:
        adaptive_row = log.adaptive_fields(duration * 1000.0)  # duration is in seconds, measure_time in ms
        scaled_rows = copy.deepcopy(rows)
        for row in scaled_rows:
            row.update(adaptive_row)
        dump_bench_yaml(scaled_rows, scaled_yaml)
        logger.info(
            f"standard_benchmark adaptive run: measure_time={duration}s, yaml='{scaled_yaml}'"
        )
        return run(
            hipblaslt_path,
            scaled_yaml,
            output_file,
            custom_lib_dir=custom_lib_dir,
            devices=devices,
            cache=False,
            bench_freq=bench_freq,
        )

    probe_rows = copy.deepcopy(rows)
    for row in probe_rows:
        row["iters"] = int(initial_iters)
        row["cold_iters"] = int(initial_cold_iters)

    probe_yaml = output_file.parent / f"{output_file.stem}_standard_probe.yaml"
    probe_out = output_file.parent / f"{output_file.stem}_standard_probe.out"
    dump_bench_yaml(probe_rows, probe_yaml)

    logger.info(
        f"standard_benchmark probe: iters={initial_iters} cold_iters={initial_cold_iters} "
        f"yaml='{probe_yaml}'"
    )
    df_probe = run(
        hipblaslt_path,
        probe_yaml,
        probe_out,
        custom_lib_dir=custom_lib_dir,
        devices=devices,
        cache=False,
        bench_freq=bench_freq,
    )

    if incomplete_file(probe_out).is_file():
        # No final timings were collected. Do not publish probe timings as
        # benchmark results or leave a previous run's summary looking valid.
        dump_bench_yaml(rows, incomplete_file(output_file))
        return pd.DataFrame()
    if len(df_probe) != len(rows):
        raise ValueError(
            f"Probe output rows ({len(df_probe)}) do not match bench rows ({len(rows)}); "
            f"check '{probe_out}'"
        )
    df_probe = log.realign_rows(rows, df_probe)

    scaled_rows = copy.deepcopy(rows)
    for i, row in enumerate(scaled_rows):
        us = float(df_probe["us"].iloc[i])
        if math.isfinite(us) and us > 0:
            scaled = max(math.ceil(duration * 1e6 / us), 1)
            row["cold_iters"] = scaled
            row["iters"] = scaled
        else:
            row["cold_iters"] = int(initial_cold_iters)
            row["iters"] = int(initial_iters)
            logger.warning(
                f"standard_benchmark: non-positive or invalid us at row {i} ({us!r}); "
                f"keeping probe iteration counts"
            )

    dump_bench_yaml(scaled_rows, scaled_yaml)
    logger.info(
        f"standard_benchmark final run: duration={duration}s per phase, yaml='{scaled_yaml}'"
    )
    return run(
        hipblaslt_path,
        scaled_yaml,
        output_file,
        custom_lib_dir=custom_lib_dir,
        devices=devices,
        cache=False,
        bench_freq=bench_freq,
    )


def _merge_reference_tuned(dfr: pd.DataFrame, dft: pd.DataFrame) -> pd.DataFrame:
    """Merge reference and tuned results on every column that is not a per-run result.

    Columns in UNIQ_COLS (already suffixed with _reference/_tuned) are results
    and are kept side by side; every other column is a benchmark input and a
    merge key. A result column missing from UNIQ_COLS makes the keys disagree
    between both runs and silently drops rows, so that case raises instead.

    Raises:
        ValueError: If the merge loses rows, naming the key columns whose
            values differ between both runs.
    """
    keys = [c for c in dfr.columns if c.split("_reference")[0] not in UNIQ_COLS]
    df = dfr.merge(dft, on=keys)
    if len(df) >= min(len(dfr), len(dft)):
        return df

    unstable = [
        c for c in keys
        if c in dft.columns
        and sorted(dfr[c].astype(str)) != sorted(dft[c].astype(str))
    ]
    raise ValueError(
        f"Merging reference and tuned results kept {len(df)} of {len(dfr)} rows. "
        f"These columns differ between both runs and are probably results that "
        f"should be listed in UNIQ_COLS: {unstable}"
    )


def compare(
    hipblaslt_path: str | Path,
    lib_dir: str | Path,
    custom_lib_dir: str | Path = "build",
    ref_custom_lib_dir: str | Path | None = None,
    match_table_path: str | Path | None = None,
    benchmark_dir: str | Path = "benchmarks",
    verify: bool = True,
    cache: bool = False,
    duration: float = 0.5,
    beta: bool = False,
    devices: Sequence[int] | None = None,
    bench_freq: bool = False,
) -> pd.DataFrame:
    """Compare performance between reference and tuned solution libraries.

    Benchmarks all library files against both reference (default) and
    tuned implementations, optionally including accuracy verification.

    Args:
        hipblaslt_path (str | Path): Path to hipBLASLt installation.
        lib_dir (str | Path): Directory containing library YAML files to benchmark.
        custom_lib_dir (str | Path, optional): Directory for custom library creation.
            Defaults to "build".
        ref_custom_lib_dir (str | Path | None, optional): Optional pre-built
            reference custom library directory used for the reference pass.
            If None, compare against the default shipped hipBLASLt library.
        match_table_path (str | Path | None, optional): MatchTable.yaml path
            used to annotate reference lib source in update_lib_source.
            Defaults to hipBLASLt build MatchTable when None.
        benchmark_dir (str | Path, optional): Output directory for benchmark files.
            Defaults to "benchmarks".
        verify (bool, optional): Whether to run accuracy verification tests.
            Defaults to True.
        cache (bool, optional): Whether to reuse existing TensileLite library and results.
            Defaults to False.
        duration (float, optional): Measurement time in seconds of each benchmark
            (adaptive timing is always used).
            Defaults to 0.5 seconds.
        beta (bool, optional): Whether to use non-zero beta values in benchmarks.
            Defaults to False.
        devices (Sequence[int], optional): GPU device IDs used by the 
            concurrency runner. Defaults to None, which is interpreted as [0] if not specified.
        bench_freq (bool, optional): Forwarded to run for every reference,
            tuned, and verify pass. Defaults to False.

    Returns:
        pd.DataFrame: DataFrame with comparison results including performance ratios
            and error metrics (if verify=True).

    Raises:
        ValueError: If no valid libraries found in lib_dir.
        RuntimeError: If a benchmark did not produce a result for every GEMM,
            for example because a device hung. Raised after all libraries
            were benchmarked.

    Note:
        - Creates TensileLite library if not cached.
        - Generates benchmark input files for each library.
        - Compares reference vs tuned performance with ratio calculation.
    """
    if devices is None:
        devices = [0]
    lib_dir = Path(lib_dir)
    libs = library.load_collection(lib_dir)
    if len(libs) == 0:
        raise ValueError(f"No valid libraries found in '{lib_dir}'")

    custom_lib_dir = Path(custom_lib_dir)
    benchmark_dir = Path(benchmark_dir)
    ref_custom_lib_dir = Path(ref_custom_lib_dir) if ref_custom_lib_dir is not None else None
    match_table_path = (
        Path(match_table_path)
        if match_table_path is not None
        else Path(hipblaslt_path) / "build/release/device-library/MatchTable.yaml"
    )
    if ref_custom_lib_dir is not None and not is_built_custom_library(ref_custom_lib_dir):
        raise ValueError(f"Reference custom library not built in '{ref_custom_lib_dir}'")

    # Build custom library with TensileCreateLibrary if not found
    if not cache or not is_built_custom_library(custom_lib_dir):
        logger.debug(f"Creating custom library cache={cache} custom_lib_dir={custom_lib_dir}")
        library.operations.create(hipblaslt_path, lib_dir, custom_lib_dir)

    benchmark_dir.mkdir(parents=True, exist_ok=True)

    prev_level = logger.level
    mute_for_progress = logger.getEffectiveLevel() > logging.DEBUG
    if mute_for_progress:
        logger.setLevel(logging.WARNING)

    try:
        ref, tuned, error = [], [], []
        incomplete: List[Path] = []
        for lib in tqdm(libs, desc=f"Benchmarking libraries in '{lib_dir}'"):
            logger.debug(f"Benchmarking library {lib.name}")
            bench_file, verif_file = lib.create_bench_input(
                benchmark_dir,
                duration=duration,
                verify=verify,
                beta=beta,
                adaptive=True,
            )

            # Benchmark default library
            bench_file = Path(bench_file)
            log_file = benchmark_dir / (bench_file.stem + "-reference.out")
            res = run(
                hipblaslt_path, bench_file, log_file,
                custom_lib_dir=ref_custom_lib_dir,
                devices=devices,
                cache=cache,
                bench_freq=bench_freq,
                silent=True
            )
            incomplete.append(incomplete_file(log_file))

            # add lib_source column
            if not res.empty:
                res = update_lib_source(res, match_table_path)

            res.rename({c: c + "_reference" for c in UNIQ_COLS}, axis=1, inplace=True)
            res["lib"] = bench_file.stem.split("_bench")[0] + ".yaml"
            ref.append(res)

            # Benchmark optimized library
            log_file = benchmark_dir / (bench_file.stem + "-tuned.out")
            res = run(
                hipblaslt_path, bench_file, log_file,
                custom_lib_dir=custom_lib_dir, devices=devices, cache=cache, bench_freq=bench_freq,
                silent=True
            )
            incomplete.append(incomplete_file(log_file))
            res.rename({c: c + "_tuned" for c in UNIQ_COLS}, axis=1, inplace=True)
            tuned.append(res)

            # Verify optimized library
            if verif_file is not None:
                verif_file = Path(verif_file)
                log_file = benchmark_dir / (verif_file.stem + "-tuned.out")
                res = run(
                    hipblaslt_path, verif_file, log_file,
                    custom_lib_dir=custom_lib_dir, devices=devices, cache=cache, bench_freq=bench_freq,
                    silent=True
                )
                incomplete.append(incomplete_file(log_file))
                res.rename({c: c + "_tuned" for c in UNIQ_COLS}, axis=1, inplace=True)
                error.append(res)

            logger.debug(
                f"Library benchmark summary: lib={lib.name} ref_rows={len(ref[-1])} "
                f"tuned_rows={len(tuned[-1])} verify_rows={(len(error[-1]) if len(error) > 0 else 0)}"
            )
    finally:
        if mute_for_progress:
            logger.setLevel(prev_level)

    # Every library was still benchmarked, so with cache=True a rerun only
    # repeats the benchmarks listed here.
    incomplete = [f for f in incomplete if f.is_file()]
    if len(incomplete) > 0:
        raise RuntimeError(
            f"{len(incomplete)} benchmarks are incomplete, so the libraries were not compared. "
            f"The GEMMs without a result are in: {', '.join(str(f) for f in incomplete)}"
        )

    dfr = pd.concat(ref, ignore_index=True).reset_index(drop=True)
    dft = pd.concat(tuned, ignore_index=True).reset_index(drop=True)
    if len(error) > 0: # if verify is true, we will have error.
        dfv = pd.concat(error, ignore_index=True).reset_index(drop=True)
        dfv = dfv[list(GEMM_FIELDS) + ["norm_error", "atol", "rtol"]]
        failed_mask = (dfv["atol"] == "failed") | (dfv["rtol"] == "failed")
        if failed_mask.any():
            logger.warning(
                f"{failed_mask.sum()} cases failed verification (atol or rtol); "
                f"setting error_pr to 1e6 for these cases"
            )
            dfv.loc[failed_mask, "norm_error"] = 1e6
        dft["error_tuned"] = dft.merge(dfv, on=[c for c in dfv.columns if c not in ["norm_error", "atol", "rtol"]])["norm_error"]
        dft["error_tuned"] = dft["error_tuned"] / dft["batch_count"] # normalized by batch_count

    df = _merge_reference_tuned(dfr, dft)
    df["ratio"] = df["us_reference"] / df["us_tuned"]
    logger.debug(
        f"Benchmark compare result: rows={len(df)} ratio_mean={df['ratio'].mean():.6f} "
        f"ratio_min={df['ratio'].min():.6f} ratio_max={df['ratio'].max():.6f}"
    )

    return df
