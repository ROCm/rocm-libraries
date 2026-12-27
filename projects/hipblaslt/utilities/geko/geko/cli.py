# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Command-line entry point for the geko executable.

Defines the argparse parser (build_parser), runs validation / normalization
(parse_cli_args), and dispatches into the high-level pipeline functions in
geko.pipeline (run_configure, run_optimize, run_search, run_bench) or, for
--specialize, into geko.specialize.writer.run (CPU only, no --devices).

Workload may be supplied as a hipBLASLt log YAML, a generator-style tuning
YAML (via load_prepared_config_from_yaml), or a single inline GEMM
description. The four top-level modes -- --tune, --search, --bench and
--specialize -- are mutually exclusive.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import yaml

from geko import logger, _set_log_level
import geko.device as device
from geko.config_generator.load_input_config import load_prepared_config_from_yaml, validate_mx_arch_support
from geko.config_generator.constants import LIST_FORWARDED_KEYS, mx_format, mx_scale_code
from geko.constants import SUPPORTED_ARCH, canonical_arch
from geko.paths import resolve_hipblaslt_path
from geko.pipeline import run_bench, run_configure, run_optimize, run_search
from geko.schemas import GemmConfig, GemmType
from geko.search import SEARCH_PROFILES
from geko.utils import ensure_tensile_importable, parse_devices

# Sample tuning YAML path shown when --list input is missing or invalid.
_SAMPLE_GEMM_LIST_YAML = Path(__file__).resolve().parent / "config_generator" / "config.yaml"


def _alloc_run_root() -> Path:
    """Return a unique cwd-relative run directory (timestamp + microsecond suffix)."""
    base = datetime.now().strftime("geko_%Y%m%d_%H%M%S_%f")
    root = Path(base)
    n = 0
    while root.exists():
        n += 1
        root = Path(f"{base}_{n}")
    return root


def _rows_from_gemm_config_yaml(path: Path, arch: str | None) -> Tuple[List[dict], Dict[str, Any]]:
    """Flatten GemmProblems from load_prepared_config_from_yaml to workload-log dicts.

    Returns:
        Tuple of (rows, config_overrides), where config_overrides holds the
        LIST_FORWARDED_KEYS present in the prepared config (e.g. EPILOGUES,
        LIBRARY_TYPE) for forwarding into optim.configure.
    """
    prepared = load_prepared_config_from_yaml(config_path=path, arch=arch)
    resolved_arch = prepared["ARCH"]
    problems: List[GemmConfig] = prepared["GemmProblems"]
    rows: List[dict] = []
    for gc in problems:
        rows.extend(gc.workload_log_rows(mx_scale=mx_scale_code(resolved_arch, mx_format(gc, resolved_arch))))
    config_overrides = {k: prepared[k] for k in LIST_FORWARDED_KEYS if k in prepared}
    return rows, config_overrides


def build_parser() -> argparse.ArgumentParser:
    """Construct the argparse parser (mutually exclusive --tune/--search/--bench and workload sources)."""
    parser = argparse.ArgumentParser(
        description="GEKO: tune, search, benchmark or specialize a hipBLASLt GEMM workload log.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog="Optional route facts for --specialize: geko route-facts TRACE --api-log API_TRACE --out JSON "
               "(see 'geko route-facts --help').",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--tune", action="store_true", help="Tuning workflow: configure then optimize")
    mode.add_argument("--search", action="store_true", help="Dense-search tuning workflow")
    mode.add_argument("--bench", action="store_true", help="Benchmark GEMMs from the workload log only")
    mode.add_argument(
        "--specialize",
        action="store_true",
        help="Bespoke logic per traced call (mask-128 traces; CPU only, --devices not needed)",
    )
    workload_src = parser.add_mutually_exclusive_group(required=True)
    workload_src.add_argument(
        "--workload-log",
        type=str,
        metavar="PATH",
        dest="workload",
        help="hipBLASLt GEMM workload log YAML (often produced with HIPBLASLT_LOG_MASK=64); with "
        "--specialize: one mask-128 log, or a directory of per-run-configuration trace directories",
    )
    workload_src.add_argument(
        "--list",
        type=str,
        metavar="PATH",
        dest="gemm_config",
        help="Generator tuning YAML (via load_prepared_config_from_yaml): set ARCH in file or pass --arch; "
        "supports multiple sizes per GEMM type and multiple GemmProblems when applicable",
    )
    workload_src.add_argument(
        "--inline",
        nargs="+",
        metavar="ARG",
        help=(
            "Single GEMM: M N batch_count K DataType DestDataType ComputeDataType transA transB [MX]. "
            "DataType/DestDataType/ComputeDataType are Tensile letters (e.g. B B S). "
            "transA/transB: N, T, or C (conjugate-transpose, complex only). "
            "Optional 10th arg 'MX' enables Microscaling mode (only for F8/F4); requires --arch. "
            "Example: --inline 1024 1024 1 1024 F8 S S N T MX --arch gfx950"
        ),
    )
    parser.add_argument(
        "--hipblaslt",
        type=str,
        default=None,
        metavar="PATH",
        help=(
            "hipBLASLt checkout root (overrides auto-detection and $GEKO_HIPBLASLT_PATH). "
            "Auto-detected from the launcher location when omitted."
        ),
    )
    parser.add_argument(
        "--arch",
        type=canonical_arch,
        default=None,
        choices=SUPPORTED_ARCH,
        metavar="ARCH",
        help="Target gfx architecture (required with --tune).",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        type=int,
        default=1,
        choices=[0, 1, 2],
        help="Logging verbosity: 0=WARNING, 1=INFO, 2=DEBUG",
    )
    parser.add_argument(
        "--devices",
        "-d",
        action="store",
        type=str,
        default=None,
        help=(
            "Comma-separated list of GPU device IDs (e.g., 0,1,2,3). "
            "Required except with --specialize."
        ),
    )
    parser.add_argument(
        "--n_slots",
        "-n",
        action="store",
        type=int,
        default=4,
        help="Max concurrent optimization jobs per device",
    )
    parser.add_argument(
        "--keep_thr",
        type=float,
        default=None,
        help="Keep threshold for workload filtering (default: 0.0 for --tune/--bench, 0.1 for --search)",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="ductile",
        choices=["ductile", "tensile"],
        help="Tuning backend: Ductile or Tensile (only used with --tune)",
    )
    parser.add_argument(
        "--search-space",
        type=str,
        default=None,
        choices=["heuristic", "generic", "subtile"],
        dest="search_space",
        help="Search space strategy. Defaults to 'generic' for ductile, 'heuristic' for tensile (only used with --tune)",
    )
    parser.add_argument(
        "--workdir",
        type=str,
        default=None,
        metavar="PATH",
        help="Output directory (defaults to autogenerated run directory)",
    )
    parser.add_argument(
        "--up_thr",
        type=float,
        default=1.03,
        help="Performance uplift threshold for kernel filtering",
    )
    parser.add_argument(
        "--search-profile",
        dest="search_profile",
        type=str,
        default="thorough",
        choices=sorted(SEARCH_PROFILES),
        help=(
            "Search profile used with --search: bundles the hipblaslt-bench "
            "--adaptive timing knobs. 'fast' (single dense pass, cheapest), "
            "'balanced' (two-stage: cheap screen + strict re-verify of its "
            "top-K candidates), or 'thorough' (tightest convergence/ceiling "
            "knobs, most expensive). Defaults to 'thorough'."
        ),
    )
    parser.add_argument(
        "--benchmark-duration",
        type=float,
        default=0.5,
        metavar="SEC",
        help=(
            "Used with --bench: measurement time in seconds of each GEMM "
            "benchmark. With --no-benchmark-adaptive, target seconds per cold "
            "and per timed phase instead."
        ),
    )
    parser.add_argument(
        "--no-benchmark-adaptive",
        dest="adaptive_benchmark",
        action="store_false",
        default=True,
        help=(
            "Used with --bench: disable adaptive timing and use fixed "
            "iteration counts scaled from a probe run instead."
        ),
    )
    parser.add_argument(
        "--custom-lib-src",
        type=str,
        default=None,
        metavar="PATH",
        help=(
            "Source library directory (.yaml logic files) used to build a "
            "reference custom library. Used by --bench and --search."
        ),
    )
    parser.add_argument(
        "--custom-lib-dir",
        type=str,
        default=None,
        metavar="PATH",
        help=(
            "Pre-built custom library directory containing "
            "library/**/TensileLibrary_lazy_gfx*.dat. Used by --bench."
        ),
    )
    parser.add_argument(
        "--no_retry",
        action="store_true",
        help="Do not retry failed operations (used with --tune)",
    )
    parser.add_argument(
        "--bench-freq",
        dest="bench_freq",
        action="store_true",
        default=False,
        help=(
            "Enable HIPBLASLT_BENCH_FREQ during hipblaslt-bench runs to collect "
            "clock frequency telemetry. Off by default to avoid the small "
            "collection / output overhead during offline tuning."
        ),
    )
    parser.add_argument(
        "--skip-gpu-check",
        dest="skip_gpu_check",
        action="store_true",
        default=False,
        help=(
            "Skip the GPU device pre-flight check (verifies at least as many "
            "GPU devices are visible as requested via --devices). The check "
            "relies on a device-enumerator tool (amdgpu-arch / "
            "rocm_agent_enumerator / rocminfo on Linux, hipinfo on Windows) "
            "being on PATH (e.g. $ROCM_PATH/bin); if none is found the check "
            "is skipped with a warning rather than blocking."
        ),
    )
    specialize = parser.add_argument_group("--specialize options")
    specialize.add_argument("--route-facts", dest="route_facts", metavar="PATH", default=None,
                            help="Optional route facts JSON per run configuration (a <cfg>.json directory or one "
                            "file) from 'geko route-facts'; they prove the runtime route and only make facts "
                            "stricter. Without them the facts come from the trace and the baseline")
    specialize.add_argument("--logic-root", dest="logic_root", metavar="DIR", default=None,
                            help="Stock logic directory the --hipblaslt library was built from (default: "
                            "params.txt logic=, else the source checkout the MatchTable names)")
    specialize.add_argument("--keep-beta", dest="keep_beta", action="store_true",
                            help="Keep UseBeta: true for beta-0 calls (manifest stage keep-beta)")
    specialize.add_argument("--exclude-controls", dest="exclude_controls", metavar="YAML", default=None,
                            help="Narrowing facts to withhold per (recipe identity, call identity)")
    specialize.add_argument("--build-library", dest="build_library", metavar="OUT", default=None,
                            help="Also run TensileCreateLibrary on the bespoke logic into OUT")
    specialize.add_argument("--stock-only", dest="stock_only", action="store_true",
                            help="Write the call corpus and manifest for the stock library; no bespoke logic")
    specialize.add_argument("--jobs", dest="jobs", type=int, metavar="N", default=None,
                            help="TensileCreateLibrary jobs for --build-library (default min(CPU affinity, 64); max 64)")
    return parser


@dataclass(frozen=True)
class SpecializeArgs:
    """Normalized --specialize flags (geko.specialize.writer.run keywords)."""

    workload_log: str
    route_facts: str | None
    hipblaslt: str
    arch: str
    workdir: str
    keep_beta: bool
    exclude_controls: str | None
    build_library: str | None
    stock_only: bool
    jobs: int | None
    logic_root: str | None


@dataclass(frozen=True)
class CliArgs:
    """Normalized CLI flags after filesystem and --tune/--arch checks."""

    tune: bool
    bench: bool
    search: bool
    workload: str | None
    gemm_config: str | None
    inline: tuple[int, int, int, int, str, str, str, str, str, bool] | None
    arch: str | None
    hipblaslt: str | None
    verbose: int
    devices: list[int]
    n_slots: int
    keep_thr: float
    backend: str
    search_space: str | None
    workdir: str | None
    up_thr: float
    benchmark_duration: float
    custom_lib_src: str | None
    custom_lib_dir: str | None
    retry: bool
    bench_freq: bool
    skip_gpu_check: bool = False
    search_profile: str = "thorough"
    adaptive_benchmark: bool = True


def parse_cli_args(argv: Sequence[str] | None) -> CliArgs | SpecializeArgs:
    """Parse argv (default sys.argv); invalid paths or rules call parser.error (SystemExit)."""
    parser = build_parser()
    ns = parser.parse_args(list(argv) if argv is not None else None)

    if ns.specialize:
        if ns.workload is None:
            parser.error("--specialize needs --workload-log (mask-128 traces)")
        missing = [flag for flag, value in (("--hipblaslt", ns.hipblaslt), ("--arch", ns.arch),
                                            ("--workdir", ns.workdir)) if value is None]
        if missing:
            parser.error(f"--specialize requires {', '.join(missing)}")
        if ns.arch != "gfx950":
            parser.error(f"--arch {ns.arch}: --specialize is validated on gfx950 only")
        return SpecializeArgs(ns.workload, ns.route_facts, ns.hipblaslt, ns.arch, ns.workdir, ns.keep_beta,
                              ns.exclude_controls, ns.build_library, ns.stock_only, ns.jobs, ns.logic_root)
    if ns.devices is None:
        parser.error("the following arguments are required: --devices/-d")

    workload = ns.workload
    gemm_config = ns.gemm_config
    inline_raw = ns.inline

    if workload is not None:
        wp = Path(workload)
        if not wp.is_file():
            parser.error(f"--workload-log file not found: {wp}")

    if gemm_config is not None:
        p = Path(gemm_config)
        if not p.is_file():
            parser.error(f"--list file not found: {p} (example: {_SAMPLE_GEMM_LIST_YAML})")

    inline: tuple[int, int, int, int, str, str, str, str, str, bool] | None = None
    if inline_raw is not None:
        if len(inline_raw) not in (9, 10):
            parser.error("--inline requires 9 args (M N batch K DataType DestDataType ComputeDataType transA transB) "
                         "plus an optional 10th arg 'MX'")
        m_s, n_s, b_s, k_s, data_t, dest_t, comp_t, ta, tb = inline_raw[:9]
        inline_mx = False
        if len(inline_raw) == 10:
            mx_arg = str(inline_raw[9]).strip().upper()
            if mx_arg != "MX":
                parser.error(f"--inline: optional 10th argument must be 'MX', got '{inline_raw[9]}'")
            inline_mx = True
            if ns.arch is None:
                parser.error("--arch is required when using --inline ... MX")
        try:
            m_i, n_i, b_i, k_i = int(m_s), int(n_s), int(b_s), int(k_s)
        except ValueError:
            parser.error("--inline: M, N, batch, and K must be integers")
        trans_a = str(ta).strip().upper()
        trans_b = str(tb).strip().upper()
        if trans_a not in ("N", "T", "C") or trans_b not in ("N", "T", "C"):
            parser.error("--inline: transA and transB must each be N, T, or C")
        dt, dd, cd = str(data_t).strip(), str(dest_t).strip(), str(comp_t).strip()
        inline = (m_i, n_i, b_i, k_i, dt, dd, cd, trans_a, trans_b, inline_mx)

    if ns.tune and ns.arch is None:
        parser.error("--arch is required with --tune")

    try:
        devices = parse_devices(ns.devices)
    except ValueError as e:
        parser.error(str(e))

    keep_thr = ns.keep_thr if ns.keep_thr is not None else (0.1 if ns.search else 0.0)

    return CliArgs(
        tune=ns.tune,
        bench=ns.bench,
        search=ns.search,
        workload=workload,
        gemm_config=gemm_config,
        inline=inline,
        arch=ns.arch,
        hipblaslt=ns.hipblaslt,
        verbose=ns.verbose,
        devices=devices,
        n_slots=ns.n_slots,
        keep_thr=keep_thr,
        backend=ns.backend,
        search_space=ns.search_space,
        workdir=ns.workdir,
        up_thr=ns.up_thr,
        search_profile=ns.search_profile,
        benchmark_duration=ns.benchmark_duration,
        custom_lib_src=ns.custom_lib_src,
        custom_lib_dir=ns.custom_lib_dir,
        retry=not ns.no_retry,
        bench_freq=ns.bench_freq,
        skip_gpu_check=ns.skip_gpu_check,
        adaptive_benchmark=ns.adaptive_benchmark,
    )


def dispatch(args: CliArgs, anchor: str | None = None) -> int:
    """Materialize a run dir, build a workload YAML if needed, then bench or full tune.

    anchor is a path inside the hipBLASLt checkout (the launcher's location),
    used to auto-detect the hipBLASLt root when --hipblaslt / the environment
    variable are not set. The installed geko console script has no checkout
    anchor, so it relies on --hipblaslt or $GEKO_HIPBLASLT_PATH.
    """
    hipblaslt_path = resolve_hipblaslt_path(
        explicit=args.hipblaslt, anchor=anchor, require_built=True
    )
    ensure_tensile_importable(hipblaslt_path)

    run_root = Path(args.workdir) if args.workdir is not None else _alloc_run_root()
    run_root.mkdir(parents=True, exist_ok=True)
    run_root_str = str(run_root.resolve())

    _set_log_level(args.verbose)
    logger.info(f"Run directory: {run_root_str}")
    logger.info(f"hipBLASLt path: '{hipblaslt_path}'")

    if not args.skip_gpu_check:
        gpu_check_rc = device.main(len(args.devices))
        if gpu_check_rc == 1:
            logger.error("GPU check: device enumeration timed out; aborting.")
            return 1
        if gpu_check_rc == 2:
            logger.error("GPU check: insufficient GPU devices found; aborting.")
            return 2

    log_path: Path
    config_overrides: Dict[str, Any] = {}
    if args.workload is not None:
        log_path = Path(args.workload)
    elif args.gemm_config is not None:
        try:
            rows, config_overrides = _rows_from_gemm_config_yaml(Path(args.gemm_config), args.arch)
        except (ValueError, FileNotFoundError) as e:
            logger.error(str(e))
            logger.error("Example tuning YAML: %s", _SAMPLE_GEMM_LIST_YAML)
            return 1
        log_path = run_root / "synthetic_workload.yaml"
        with log_path.open("w") as f:
            yaml.safe_dump(rows, f, default_flow_style=None, sort_keys=False, width=5000)
    elif args.inline is not None:
        m, n, batch_count, k, data_t, dest_t, comp_t, trans_a, trans_b, inline_mx = args.inline
        try:
            gtype = GemmType.from_tensile(trans_a, trans_b, data_t, dest_t, comp_t)
            gconfig = GemmConfig(gtype, [[m, n, batch_count, k]], mx=inline_mx)
            if args.arch is not None:
                validate_mx_arch_support([gconfig], args.arch)
            rows = gconfig.workload_log_rows(mx_scale=mx_scale_code(args.arch, mx_format(gconfig, args.arch)))
        except ValueError as e:
            logger.error(str(e))
            return 1
        log_path = run_root / "synthetic_workload.yaml"
        with log_path.open("w") as f:
            yaml.safe_dump(rows, f, default_flow_style=None, sort_keys=False, width=5000)
    else:
        logger.error("Expected exactly one of --workload-log, --list, or --inline (parser bug?)")
        return 1

    if args.bench:
        return run_bench(
            hipblaslt_path,
            str(log_path),
            run_root_str,
            devices=args.devices,
            benchmark_duration=args.benchmark_duration,
            bench_freq=args.bench_freq,
            custom_lib_src=args.custom_lib_src,
            custom_lib_dir=args.custom_lib_dir,
            adaptive_benchmark=args.adaptive_benchmark,
        )
    if args.search:
        run_search(
            hipblaslt_path,
            str(log_path),
            devices=args.devices,
            keep_thr=args.keep_thr,
            up_thr=args.up_thr,
            workdir=run_root_str,
            verbose=args.verbose,
            profile=args.search_profile,
            bench_freq=args.bench_freq,
            custom_lib_src=args.custom_lib_src,
        )
        logger.info(f"Search outputs under '{run_root_str}'")
        return 0
    if args.tune:
        run_configure(
            hipblaslt_path,
            str(log_path),
            devices=args.devices,
            keep_thr=args.keep_thr,
            arch=args.arch,
            backend=args.backend,
            search_space=args.search_space,
            workdir=run_root_str,
            verbose=args.verbose,
            bench_freq=args.bench_freq,
            config_overrides=config_overrides,
        )
        run_optimize(
            hipblaslt_path,
            workdir=run_root_str,
            devices=args.devices,
            n_slots=args.n_slots,
            up_thr=args.up_thr,
            retry=args.retry,
            verbose=args.verbose,
            bench_freq=args.bench_freq,
        )
        logger.info(f"Tuning outputs under '{run_root_str}'")
        return 0
    raise NotImplementedError("Expected --tune, --search, or --bench (parser bug?)")


def main(argv: Sequence[str] | None = None, anchor: str | None = None) -> int:
    """Console script entry: parse_cli_args → dispatch; maps SystemExit to int code.

    ``geko route-facts ...`` runs the route-facts producer (geko.specialize.route_facts).
    anchor is forwarded to dispatch for hipBLASLt root auto-detection;
    in-tree launchers (bin/geko) pass their location, the installed console
    script leaves it None and relies on --hipblaslt / the env var.
    """
    argv = list(argv) if argv is not None else sys.argv[1:]
    try:
        if argv[:1] == ["route-facts"]:
            from geko.specialize.route_facts import main as route_facts_main
            return route_facts_main(argv[1:])
        args = parse_cli_args(argv)
        if isinstance(args, SpecializeArgs):
            from geko.specialize.writer import run as run_specialize
            return run_specialize(**vars(args))
        return dispatch(args, anchor=anchor)
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else 1


if __name__ == "__main__":
    raise SystemExit(main())
