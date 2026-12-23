# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from __future__ import annotations

"""GEMM Kernel Optimization module.

Implements the main optimization workflow.
Generates TensileLite configurations for specific GEMM types and executes multi-GPU
optimization with automatic load balancing and progress monitoring.

Key functions:
    configure: Generate TensileLite configs for GEMM types.
    run: Execute optimization across multiple GPUs.
    analyze: Benchmark and filter optimized kernels.
    process_duplicates: Replace TensileLite estimates for shared sizes with bench results.

Integrates with hipBLASLt for benchmarking and TensileLite for kernel compilation.
"""

import os
import subprocess
import re
import shutil
import time
import pandas as pd
import yaml

import logging

logger = logging.getLogger("GEKO")

from pathlib import Path
from typing import Any, List, Mapping, Sequence, Union, Tuple
from threading import Lock
from dataclasses import dataclass

from geko import bench
import geko.library as library
from geko.bench.utils import is_built_custom_library
from geko.config_generator import config_generator as cg
from geko.config_generator.load_input_config import apply_input_config_defaults, resolve_mx_defaults
from geko.config_generator.constants import HARDWARE_MAP
from geko.constants import GEMM_FIELDS, canonical_arch, runtime_env
from geko.schemas import GemmConfig
from geko.concurrency.runner import Runner, Worker
from geko.utils import (
    build_tensilelite_client,
    parse_devices,
    tensile_pythonpath,
)
from geko.concurrency.utils import wait_process_or_stop, DeviceActivityTracker, stale_devices
from geko.optim.utils import *
from geko.optim import _metrics


__all__ = ["configure", "run", "analyze", "process_duplicates"]

_THIS_FILE = Path(__file__).resolve()
if len(_THIS_FILE.parents) < 4:
    raise RuntimeError(f"Invalid GEKO layout: expected at least 4 parent levels for '{_THIS_FILE}'")

GEKO_ROOT = _THIS_FILE.parents[1]
if  GEKO_ROOT.name != "geko" or not (GEKO_ROOT / "__init__.py").is_file():
    raise RuntimeError(
        f"Invalid GEKO_ROOT '{GEKO_ROOT}'. Expected root package directory containing "
        f"'__init__.py'."
    )
TD_PATH = _THIS_FILE.parents[3]


@dataclass
class DeviceState:
    free_slots: int
    workload: float


def _log_work(tuning_dir: Path, name: str):
    """Collect last observed GA generation from active build dirs and save a sorted summary log."""

    def _extract_last_generation(content: str) -> int:
        # Ductile logs contain table rows like: "   3   |  1829   | ..."
        matches = re.findall(r"^\s*(\d+)\s*\|", content, flags=re.MULTILINE)
        if len(matches) > 0:
            return int(matches[-1])

        return 0

    jobs = []
    try:
        running_markers = list(tuning_dir.glob("build_*/.running"))
    except (FileNotFoundError, OSError):
        # Directory may be deleted by concurrent worker during glob; return empty
        running_markers = []

    for marker in running_markers:
        build_dir = marker.parent
        try:
            info = dict(
                line.split("=", 1)
                for line in marker.read_text().splitlines()
                if "=" in line
            )
            device_id = info.get("device", "?")
            slot_id = info.get("slot", "?")
        except (FileNotFoundError, OSError, ValueError):
            continue
        try:
            logs = list(build_dir.glob("*-tensilelite.log"))
            if not logs:
                n_gen = 0
                path = marker
            else:
                path = logs[0]
                with open(path, "r") as f:
                    content = f.read()
                n_gen = _extract_last_generation(content)
        except (FileNotFoundError, OSError):
            continue
        jobs.append((device_id, slot_id, n_gen, path))

    jobs.sort(key=lambda x: (x[0], x[1]))
    content = "\n".join([f"device={d} | slot={s} | n_gen={n:02d} | log='{p}'" for d, s, n, p in jobs])
    with open(tuning_dir / f"{name}.log", "w") as f:
        f.write(content)


def configure(
    hipblaslt_path: str | Path,
    gemm_configs: Union[GemmConfig, Sequence[GemmConfig]],
    output_dir: str | Path,
    arch: str = "gfx950",
    backend: str = "ductile",
    search_space: str | None = None,
    config_overrides: Mapping[str, Any] | None = None,
) -> dict:
    """Generate tuning YAML configs for one or more GEMM types.

    Builds a config dict from gemm_configs (each a GemmConfig with its
    GemmType and size list), applies ARCH-specific defaults via
    apply_input_config_defaults, and runs config_generator.run to write
    TensileLite tuning YAML (and side artifacts) under output_dir.

    Each GemmConfig carries its own ``mx`` flag. MX-only data types (F4)
    auto-enable MX in GemmConfig.__post_init__; for F8, MX is set by the
    caller (CLI inline arg, workload log scaleA/scaleB, or YAML config).

    Args:
        hipblaslt_path (str | Path): Path to hipBLASLt installation.
        gemm_configs (GemmConfig | Sequence[GemmConfig]): One GemmConfig
            or a sequence of them.  All entries are placed into
            config["GemmProblems"] and emitted in a single generator pass.
        output_dir (str | Path): Output directory for generated config files.
        arch (str, optional): Target GPU architecture (gfx-style string written
            into config["ARCH"]). Defaults to "gfx950".
        backend (str, optional): "ductile" or "tensile". 
            Defaults to "ductile".
        search_space (str, optional): "heuristic", "generic", or None 
            (auto-inferred from backend).
        config_overrides (Mapping[str, Any] | None, optional): Extra input-config
            keys merged into the generator's config dict (e.g. LIST_FORWARDED_KEYS
            forwarded from a ``--list`` YAML). arch, backend and search_space take
            precedence; per-ARCH defaults fill every key left unset.

    Returns:
        dict: The fully populated config dict (after defaults and the
            generator pass), including GemmProblems and ARCH-derived
            hardware fields.
    """
    arch = canonical_arch(arch)
    gcs: List[GemmConfig] = (
        [gemm_configs] if isinstance(gemm_configs, GemmConfig) else list(gemm_configs)
    )
    gcs = resolve_mx_defaults(gcs, arch)

    for gc in gcs:
        logger.info(f"{gc.gemm_type} with {len(gc.sizes)} sizes (mx={gc.mx})")
        gt = gc.gemm_type
        logger.debug(
            f"Preparing optimization config: gemm_type={gc.gemm_type} "
            f"arch={arch} backend={backend} n_sizes={len(gc.sizes)}"
        )
        logger.debug(
            f"GEMM datatype mapping: DataType={gt.data_type} "
            f"DestDataType={gt.dest_data_type} ComputeDataType={gt.compute_data_type} "
            f"TRANSA={gt.transA} TRANSB={gt.transB} gemm_name={gt.gemm_name}"
        )

    config: dict = {
        **(config_overrides or {}),
        "ARCH": arch,
        "backend": backend.lower(),
        "search_space": search_space,
    }
    config["GemmProblems"] = gcs

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    apply_input_config_defaults(config)

    cg.run(
        config,
        hipblaslt_path,
        output_dir,
        write_shell_scripts=False,
    )

    names = ", ".join(gc.name for gc in gcs)
    logger.info(f"Saved GEMM config(s) to '{output_dir}': {names}")
    return config

def run(
    hipblaslt_path: str | Path,
    tuning_dir: str | Path,
    devices: Sequence[int] | None = None,
    client_build_dir: str | Path = Path("build_tmp"),
    n_slots: int = 4,
    retry: bool = True,
    stall_timeout: float = 900.0,
    abort_after_consecutive_failures: int = 8,
    max_shape_failures: int = 0,
) -> None:
    """Run TensileLite optimization across every tuning YAML under tuning_dir.

    Builds the TensileLite client once and dispatches one job per discovered
    config to the shared Runner abstraction. Scheduling matches the previous
    run() implementation (workload-based assignment with LPT ordering);
    progress reporting follows search.run() (queue-driven completion updates).

    Args:
        hipblaslt_path (str | Path): Path to hipBLASLt installation. Used both
            for the TensileLite binary and to add tensilelite to PYTHONPATH.
        tuning_dir (str | Path): Directory containing per-GEMM optimization
            YAML configs (see configure).
        devices (Sequence[int], optional): GPU device IDs used by the load
            balancer. 
            Defaults to None, which is interpreted as all 8 devices if not specified.
        client_build_dir (str | Path, optional): Build directory for the
            TensileLite client (see build_tensilelite_client).
            Defaults to Path("build_tmp").
        n_slots (int, optional): Maximum concurrent jobs per device. Defaults
            to 4.
        retry (bool, optional): Resume failed builds and retry stalled configs
            once after the initial pass, preferring another healthy device.
            Defaults to True.
        stall_timeout (float, optional): Seconds a worker may go without writing
            to its TensileLite log before it is killed and its slot released.
            0 disables. Defaults to 900.0.
        abort_after_consecutive_failures (int, optional): Stop scheduling new
            jobs after this many consecutive job failures across all devices;
            0 disables. Defaults to 8.
        max_shape_failures (int, optional): Retire a shape after this many
            failed attempts (tracked in a persistent .failcount file); 0
            disables retirement. Defaults to 0.

    Raises:
        FileNotFoundError: If hipblaslt_path does not exist.
        ValueError: If n_slots is less than 1.

    Note:
        Writes timing.log, periodic running_jobs.log snapshots, optional
        failed_jobs.log and incomplete_jobs.log, and per-config build_* artifact
        trees underneath tuning_dir. Retry logs are separate under stall_retry/.
    """
    if devices is None:
        devices = list(range(8))  # Default to all 8 devices if not specified
    devices = parse_devices(devices)
    logger.debug(
        f"Starting optimization run_new with tuning_dir={tuning_dir} devices={devices} "
        f"n_slots={n_slots} retry={retry}"
    )

    hipblaslt_path = Path(hipblaslt_path)
    if not hipblaslt_path.is_dir():
        raise FileNotFoundError(f"hipBLASLt path not found: '{hipblaslt_path}'")

    tuning_dir = Path(tuning_dir)
    client_build_dir = Path(client_build_dir)

    if n_slots < 1:
        raise ValueError("n_slots must be >= 1")

    configs = list_optimization_configs(tuning_dir, max_shape_failures)

    if len(configs) == 0:
        logger.info("No optimizations to run")
        return

    build_tensilelite_client(
        hipblaslt_path,
        build_dir=client_build_dir,
        gpu_targets=_gpu_targets_from_configs(configs),
    )

    _timing_lock = Lock()
    _device_activity = DeviceActivityTracker()
    stalled_on: dict[str, int] = {}
    stall_lock = Lock()

    class OptimWorker(Worker):
        def setup(self) -> None:
            self.start_time = time.time()
            self.config = Path(self.item)
            self.config_name = self.config.stem
            self.build_dir = tuning_dir / f"build_{self.config_name}"
            self.retry_allowed = retry
            self.should_run = True

            self.had_prior_failure = shape_failure_count(self.build_dir) > 0

            self.state = get_build_state(self.build_dir)

            if self.state == "running":
                (self.build_dir / ".running").unlink(missing_ok=True)
                self.state = get_build_state(self.build_dir)

            if self.stop_event.is_set() or self.state == "completed":
                self.should_run = False
                return
            
            if self.state in ("failed", "resumable"):
                if self.retry_allowed:
                    clean_failed_build(self.build_dir)
                else:
                    # Failed/resumable jobs are reported without mutating existing artifacts.
                    self.should_run = False

        def run(self) -> bool:
            if not self.should_run:
                return self.state == "completed"

            logger.debug(
                f"Worker starting config={self.config_name} device={self.device} slot={self.slot_id}"
            )

            with open(self.config) as f:
                content = re.sub(r"Device:\s*\d+", f"Device: {self.device}", f.read())
            with open(self.config, "w") as f:
                f.write(content)

            self.build_dir.mkdir(parents=True, exist_ok=True)
            (self.build_dir / ".running").write_text(f"device={self.device}\nslot={self.slot_id}\n")

            tuning_config = yaml.safe_load(content)
            env = {
                "PYTHONPATH": tensile_pythonpath(hipblaslt_path),
                **runtime_env((tuning_config.get("LibraryLogic") or {}).get("ArchitectureName")),
            }
            cu_count = HARDWARE_MAP.get(tuning_config.get("Backend", {}).get("Arch"), {}).get("CUs")
            if cu_count is not None:
                env["CU"] = str(cu_count)

            with open(self.build_dir / f"{self.config_name}-tensilelite.log", "w") as f:
                tensile_cmd = [
                    hipblaslt_path / "tensilelite/tensilelite/bin/Tensile",
                    self.config,
                    self.build_dir,
                    "--prebuilt-client",
                    client_build_dir / "tensilelite/client/tensilelite-client",
                    "--client-lock",
                    (tuning_dir / f"gpulock_{self.device}").resolve(),
                ]
                # Tensile sizes its pool from this process's CPU affinity.
                # GEKO_CPU_SLICES is a comma-separated list of taskset ranges,
                # one per visible device, so concurrent jobs do not each inherit
                # the full mask. taskset is Linux-only.
                cpu_slices = [
                    s.strip()
                    for s in os.environ.get("GEKO_CPU_SLICES", "").split(",")
                    if s.strip()
                ]
                if cpu_slices and os.name != "nt":
                    cpu_slice = cpu_slices[self.device % len(cpu_slices)]
                    tensile_cmd = ["taskset", "-c", cpu_slice, *tensile_cmd]
                proc = subprocess.Popen(
                    tensile_cmd,
                    env=os.environ | env,
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    start_new_session=(os.name != "nt"),
                    creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
                )
                stalled = wait_process_or_stop(
                    proc,
                    self.stop_event,
                    self.config_name,
                    progress_path=self.build_dir / f"{self.config_name}-tensilelite.log",
                    stall_timeout=stall_timeout,
                    device_activity=_device_activity,
                    device=self.device,
                )

            if stalled or proc.returncode != 0:
                # A failed process may have written some valid YAMLs. Don't
                # mistake those for a completed build on retry or at merge.
                logic = self.build_dir / "3_LibraryLogic"
                if logic.is_dir():
                    logic.rename(self.build_dir / "3_LibraryLogic.failed")
                if self.stop_event.is_set():
                    return False

                failures = record_shape_failure(self.build_dir)
                logger.debug("Tuning failed for %s on device %s (attempt %d)", self.config_name, self.device, failures)
                if stalled and retry and (not max_shape_failures or failures < max_shape_failures):
                    with stall_lock:
                        stalled_on.setdefault(self.item, self.device)
                return False

            shutil.copyfile(self.config, self.build_dir / self.config.name)
            return True

        def teardown(self) -> None:
            (self.build_dir / ".running").unlink(missing_ok=True)
            if not self.should_run or get_build_state(self.build_dir) != "completed":
                return
            elapsed = int(time.time() - self.start_time)
            hours, remainder = divmod(elapsed, 3600)
            minutes, seconds = divmod(remainder, 60)
            timings_log = tuning_dir / "timing.log"
            with _timing_lock:
                with open(timings_log, "a") as f:
                    f.write(f"Time taken for {self.config_name}: {hours}h {minutes}m {seconds}s\n")

    runner_options = dict(
        worker_impl=OptimWorker,
        n_slots=n_slots,
        estimate_workload_fn=estimate_workload,
        job_logger_fn=lambda: _log_work(tuning_dir, "running_jobs"),
        abort_after_consecutive_failures=abort_after_consecutive_failures,
    )

    runner = Runner(items=configs, devices=devices, **runner_options)
    completed = set(runner(tuning_dir))
    n_not_run = len(runner.not_run)

    retry_items = [item for item in configs if item in stalled_on and item not in completed]
    healthy = stale_devices.healthy(devices)
    if retry_items and healthy:
        logger.info("Retrying %d stalled config(s) on devices %s", len(retry_items), healthy)
        retry_runner = Runner(
            items=retry_items,
            devices=healthy,
            avoid_device_fn=stalled_on.get,
            **runner_options,
        )
        # Runner owns its failure logs and removes them on a clean pass.
        completed.update(retry_runner(tuning_dir / "stall_retry"))
        n_not_run += len(retry_runner.not_run)

    if len(completed) < len(configs):
        logger.warning(
            "Tuning incomplete: %d of %d configs succeeded; %d jobs were not run. "
            "See runner logs under '%s'.",
            len(completed), len(configs), n_not_run, tuning_dir,
        )


def analyze(
    hipblaslt_path: str | Path,
    lib_dir: str | Path,
    output_dir: str | Path,
    benchmark_dir: str | Path = Path("benchmarks"),
    custom_lib_dir: str | Path = Path("build"),
    ref_custom_lib_dir: str | Path | None = None,
    match_table_path: str | Path | None = None,
    devices: Sequence[int] | None = None,
    error_thr: float = 0.03,
    up_thr: float = 1.03,
    duration: float = 0.5,
    beta: bool = False,
    log_summary: str | Path = None,
    verify: bool = True,
    bench_freq: bool = False,
    device: int | None = None,
) -> Tuple[pd.DataFrame | None, pd.DataFrame]:
    """Benchmark and analyze optimized kernels against reference libraries.

    Compares performance of tuned kernels vs reference implementation,
    filters results by accuracy and performance thresholds.

    Args:
        hipblaslt_path (str | Path): Path to hipBLASLt installation.
        lib_dir (str | Path): Directory containing optimized library files.
        output_dir (str | Path): Output directory for analysis results.
        benchmark_dir (str | Path, optional): Directory for benchmark files.
            Defaults to "benchmarks".
        custom_lib_dir (str | Path, optional): Directory for custom library creation.
            Defaults to "build".
        ref_custom_lib_dir (str | Path | None, optional): Optional pre-built
            reference custom library directory for the reference benchmark pass.
            Defaults to None.
        match_table_path (str | Path | None, optional): Optional MatchTable.yaml
            used by bench.compare to annotate reference lib source.
            Defaults to None.
        devices (Sequence[int], optional): GPU device IDs used by the load
            Defaults to None, which is interpreted as [0] if not specified.
        error_thr (float, optional): Maximum acceptable numerical error threshold.
            Defaults to 0.03.
        up_thr (float, optional): Minimum performance improvement ratio threshold.
            Defaults to 1.03.
        duration (float, optional): Measurement time in seconds of each
            benchmark (adaptive timing is always used).
            Defaults to 0.5.
        beta (bool, optional): Whether to use non-zero beta values.
            Defaults to False.
        log_summary (str | Path, optional): CSV file with GEMM contribution to
            calculate weighted uplift. Defaults to None.
        bench_freq (bool, optional): Forwarded to bench.compare (controls
            HIPBLASLT_BENCH_FREQ). Defaults to False.
        device (int, optional): Backward-compatible single-device alias.
            If set, overrides devices.

    Returns:
        Tuple[pd.DataFrame | None, pd.DataFrame]: Tuple containing the final filtered DataFrame 
            and the full DataFrame with winner column.

    Note:
        - Creates raw_results.csv with all benchmark data.
        - Creates final_results.csv with filtered results.
        - Reports average and weighted GEMM uplift percentages.
    """
    if device is not None:
        devices = [device]
    if devices is None:
        devices = [0]  # Default to device 0 if not specified
    devices = parse_devices(devices)

    df = bench.compare(
        hipblaslt_path,
        lib_dir,
        custom_lib_dir=custom_lib_dir,
        ref_custom_lib_dir=ref_custom_lib_dir,
        match_table_path=match_table_path,
        benchmark_dir=benchmark_dir,
        verify=verify,
        cache=True,
        duration=duration,
        beta=beta,
        devices=devices,
        bench_freq=bench_freq,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if "error_tuned" not in df.columns:
        df["error_tuned"] = 0.0

    # Distinguish "verification ran and passed" (verified=True, error<thr)
    # from "verification was skipped" (verified=False, error_tuned silently 0).
    df["verified"] = bool(verify)
    df["valid"] = df["error_tuned"] < error_thr
    logger.debug(
        f"Analyze thresholds: rows={len(df)} valid={int(df['valid'].sum())} "
        f"invalid={int((~df['valid']).sum())} error_thr={error_thr:.6f} up_thr={up_thr:.6f}"
    )

    # Enrich raw results with derived metrics so raw_results.csv is also informative.
    df_enriched = _metrics.enrich(df, summary_csv=log_summary)
    df_enriched.drop("lib", axis=1, errors="ignore").to_csv(
        output_dir / "raw_results.csv", index=False
    )
    logger.info(f"RAW benchmark results saved in '{output_dir}/raw_results.csv'")

    # TODO also minimum diff, e.g. half a us
    mask = (df["kernel_reference"] != df["kernel_tuned"]) * (df["ratio"] >= up_thr) * df["valid"]
    final_df = df[mask]
    final_enriched = df_enriched[mask]

    # Run-level summary stats on the full (raw) and kept (final) sets.
    # Run unconditionally so empty-result runs still produce a metrics.json.
    stats = _metrics.summarize(
        df_raw=df_enriched,
        df_final=final_enriched,
        summary_csv=log_summary,
        up_thr=up_thr,
        error_thr=error_thr,
        verify=verify,
    )
    _metrics.write_metrics_json(stats, output_dir / "metrics.json")
    logger.info(f"Run-level metrics saved in '{output_dir}/metrics.json'")

    # Human-readable log lines (preserve historical log-line shape for log scrapers).
    if stats["uplift_kept"].get("mean_uplift_pct") is not None:
        gm = stats["uplift_kept"].get("geomean_uplift_pct")
        gm_str = f"{gm:.4f}" if gm is not None else "n/a"
        logger.info(
            f"Average GEMM uplift of {stats['uplift_kept']['mean_uplift_pct']:.4f}% "
            f"(geomean {gm_str}%) for a total of {stats['counts']['n_kept']} kept GEMMs"
        )
    if stats["e2e"].get("e2e_uplift_pct") is not None:
        logger.info(f"Weighted GEMM uplift of {stats['e2e']['e2e_uplift_pct']:.4f}%")

    df["winner"] = "reference"
    df.loc[mask, "winner"] = "tuned"
    df = df.drop("valid", axis=1, errors="ignore")
    if mask.sum() == 0:
        logger.info(f"No kernels improved over the base library")
        return None, df

    final_enriched.drop(["valid", "lib"], axis=1, errors="ignore").to_csv(
        output_dir / "final_results.csv", index=False
    )
    logger.info(f"FINAL benchmark results saved in '{output_dir}/final_results.csv'")

    bench.utils.as_dashboard_format(final_df.drop("valid", axis=1, errors="ignore")).to_csv(
        output_dir / "dashboard_data.csv", index=False
    )

    return final_df.drop("valid", axis=1, errors="ignore"), df


def _size_key(lib_name: str, size: list) -> tuple | None:
    """Return a duplicate key of library name plus [M, N, batch, K].

    The library name encodes datatype and transpose, so sizes from different
    layouts are not treated as the same problem.
    """
    if not size or not isinstance(size[0], (list, tuple)) or len(size[0]) < 4:
        return None
    return (lib_name, *(int(dim) for dim in size[0][:4]))


def process_duplicates(
    hipblaslt_path: str | Path,
    input_dir: str | Path,
    devices: Sequence[int] | None = None,
) -> None:
    """Replace TensileLite performance estimates for duplicated problem sizes.

    A completed config is a ``build_<name>`` directory whose ``3_LibraryLogic``
    directory is non-empty. A problem size is duplicated when the same library
    name and ``[M, N, batch, K]`` appear more than once, including repeated rows
    inside one file. The library name keeps different datatypes and layouts
    apart. Each config that contains such a size is built, benchmarked with
    that library, and the measured ``hipblaslt-Gflops`` is written back onto
    the matching ExactLogic rows.
    The solution index is left unchanged so the row still points at the kernel
    that was tuned. Sizes that are not duplicated are left as they are.

    Args:
        hipblaslt_path: hipBLASLt checkout root.
        input_dir: Optimizations directory that contains the tuning YAMLs and
            ``build_*`` outputs.
        devices: GPU ids forwarded to hipblaslt-bench.
    """
    input_dir = Path(input_dir)
    completed: list[tuple[Path, list[tuple[Path, library.Library]]]] = []
    for config_path in list_optimization_configs(input_dir):
        build_dir = input_dir / f"build_{Path(config_path).stem}"
        if get_build_state(build_dir) != "completed":
            continue
        logic_dir = build_dir / "3_LibraryLogic"
        loaded = [
            (path, library.load_library(path))
            for path in sorted(logic_dir.glob("*.yaml"))
        ]
        if loaded:
            completed.append((build_dir, loaded))

    occurrences: dict[tuple, list[Path]] = {}
    keyed = [
        (key, build_dir)
        for build_dir, loaded in completed
        for _, lib in loaded
        for size in lib.sizes or []
        if (key := _size_key(lib.name, size)) is not None
    ]
    for key, build_dir in keyed:
        occurrences.setdefault(key, []).append(build_dir)
    duplicated = {key for key, builds in occurrences.items() if len(builds) > 1}
    selected = {build for key in duplicated for build in occurrences[key]}
    if not duplicated:
        logger.info("No duplicate problem sizes among completed configs")
        return

    logger.info(
        "Benchmarking %s completed config(s) that share %s problem size(s)",
        len(selected),
        len(duplicated),
    )

    class DuplicateBenchWorker(Worker[tuple[Path, list[tuple[Path, library.Library]]]]):
        """Build one config's library and benchmark its duplicated sizes."""

        def setup(self) -> None:
            self.build_dir, self.loaded = self.item

        def run(self) -> bool:
            lib_out = self.build_dir / "lib"
            if not is_built_custom_library(lib_out):
                library.create(hipblaslt_path, self.build_dir / "3_LibraryLogic", lib_out)

            bench_dir = self.build_dir / "duplicate_bench"
            for yaml_path, lib in self.loaded:
                targets = [
                    (size, key[1:])
                    for size in lib.sizes or []
                    if (key := _size_key(lib.name, size)) in duplicated
                ]
                if not targets:
                    continue
                bench_file, _ = lib.create_bench_input(bench_dir)
                output = Path(bench_file).with_suffix(".out")
                results = bench.run(
                    hipblaslt_path,
                    bench_file,
                    output,
                    custom_lib_dir=lib_out,
                    devices=[self.device],
                    cache=True,
                )
                if bench.incomplete_file(output).is_file():
                    raise RuntimeError(f"Incomplete duplicate benchmark for '{yaml_path}'")
                measured = {
                    (int(row["m"]), int(row["n"]), int(row["batch_count"]), int(row["k"])): float(row["hipblaslt-Gflops"])
                    for _, row in results.iterrows()
                }
                for size, problem in targets:
                    if problem not in measured:
                        raise RuntimeError(f"Missing duplicate measurement for {problem} in '{yaml_path}'")
                    size[1][1] = measured[problem]
                lib.dump(yaml_path.parent, name=yaml_path.name)
                logger.info("Wrote measured performance for duplicate sizes in '%s'", yaml_path)
            return True

        def teardown(self) -> None:
            pass

    device_list = list(devices) if devices else [0]
    work = [(build_dir, loaded) for build_dir, loaded in completed if build_dir in selected]
    runner = Runner(
        items=work,
        worker_impl=DuplicateBenchWorker,
        devices=device_list,
        n_slots=1,
    )
    results = runner(input_dir / "duplicate_bench_runner")
    if len(results) != len(work):
        raise RuntimeError(
            f"Duplicate benchmarking incomplete: {len(results)} of {len(work)} configs completed. "
            f"See logs in '{input_dir / 'duplicate_bench_runner'}'."
        )
