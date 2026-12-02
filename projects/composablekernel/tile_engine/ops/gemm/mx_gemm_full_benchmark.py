#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Full MX GEMM (fp4/fp8 microscaling) benchmark sweep driven through the
Dispatcher bridge.

Same three phases as gemm_full_benchmark.py, whose multi-GPU Phase 3 runner it
reuses:
  Phase 1: Expand the Tile Engine MX sweep JSON, fit the configs whose pipeline
           has shape traits to each problem's shape (--no-shape-specialize: as
           configured), and compile every kernel to a .so (parallel, no GPU)
  Phase 2: Load problems (M, N, K shapes; read in Phase 1 to fit those configs)
  Phase 3: Benchmark via subprocess isolation across all visible GPUs

The sweep JSON is the one the Old-TE mx_gemm CMake build reads
(mx_gemm/configs/, tile_config/trait_config schema). The kernel list comes from
the Old-TE MxGemmKernelBuilder, so a bridge sweep runs exactly the kernels of an
Old-TE build of the same JSON. Kernels need gfx950 or gfx1250.

Examples:
    # Default: fp4, the arch's CI sweep config + example problems, all GPUs.
    python mx_gemm_full_benchmark.py

    # Full fp8 sweep with verification on 4 GPUs:
    python mx_gemm_full_benchmark.py mx_gemm/configs/default_config.json \\
        --dtype fp8 --verify --devices 4 --csv mx_out.csv

    # Adaptive search instead of the full sweep (see README), then a re-check
    # of its confirmed winners:
    python mx_gemm_full_benchmark.py my_sweep.json --arch gfx1250 --problems p.json \\
        --search-config mx_gemm/configs/search_settings_gfx1250_mx_tdm_scheduled.json \\
        --search-output-dir runs/mx-search-001
    python mx_gemm_full_benchmark.py my_sweep.json --arch gfx1250 --problems p.json \\
        --pairs runs/mx-search-001/winners.json --verify

A bare config file name is looked up in mx_gemm/configs/. When no config is
given the driver uses bridge_ci_config_<arch>.json, a small sweep covering every
MX pipeline of the arch; default_config[_<arch>].json is the Old-TE full sweep.
"""

import argparse
import concurrent.futures
import os
import sys
import time
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
_CONFIG_DIR = _THIS_DIR / "mx_gemm" / "configs"

import gemm_full_benchmark as gfb  # noqa: E402  (also sets up sys.path)
from dispatcher_common import normalize_arch  # noqa: E402
from mx_gemm_shape_fit import has_shape_traits, specialize_configs  # noqa: E402
from mx_gemm_utils import (  # noqa: E402
    _get_arch,
    expand_mx_sweep,
    setup_multiple_mx_gemm_dispatchers,
)

SUPPORTED_DTYPES = ("fp4", "fp8")
EXAMPLE_PROBLEMS = _CONFIG_DIR / "example_problems.json"


def resolve_configs(configs, arch):
    """Positional configs (paths or bare names in mx_gemm/configs/) -> paths."""
    if not configs:
        names = (f"bridge_ci_config_{arch}.json", "default_ci_config.json")
        return [next(_CONFIG_DIR / n for n in names if (_CONFIG_DIR / n).exists())]
    return [Path(c) if Path(c).exists() else _CONFIG_DIR / c for c in configs]


def built_kernel_indices(configs, lib_paths, built_kernels):
    """The built_kernels index of each config's kernel (None for a failed build), with
    gfb.unique_built_kernels' key."""

    def key(cfg, lib):
        return str(lib.resolve()), tuple(sorted(getattr(cfg, "launch_env", {}).items()))

    index = {key(cfg, lib): i for i, (cfg, lib) in enumerate(built_kernels)}
    return [
        None if lib is None else index[key(cfg, lib)]
        for cfg, lib in zip(configs, lib_paths)
    ]


def fit_configs(configs, problems, specialize):
    """(build_configs, config_pairs, dropped): the configs to build and, per
    problem, the indices into them a full run measures on it. With
    ``specialize`` the configs whose pipeline has shape traits are fitted to
    each problem (specialize_configs; ``dropped`` counts the (config, problem)
    pairs a fitted config cannot run) and the others run every problem;
    without it every config runs every problem."""
    if not specialize:
        return configs, [list(range(len(configs))) for _ in problems], 0
    shaped = [c for c in configs if has_shape_traits(c)]
    other = [c for c in configs if not has_shape_traits(c)]
    fitted, shaped_pairs, dropped = specialize_configs(shaped, problems)
    n_other = len(other)
    pairs = [list(range(n_other)) + [n_other + i for i in idx] for idx in shaped_pairs]
    return other + fitted, pairs, sum(dropped)


def resolve_names(configs, workers):
    """Look up every config's kernel name (one codegen call each, cached on the
    config) in ``workers`` threads instead of one at a time."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        list(ex.map(lambda c: c.name, configs))


def select_pairs(path, problems, configs, config_pairs):
    """The pairs of a --pairs file: (problems, configs, config_pairs, unpaired),
    with only its problems, each with the listed kernels among those a full run
    pairs with it ("*": all of them), and only the configs they use;
    ``unpaired`` counts the listed pairs a full run does not measure. Raises
    ValueError for a problem or kernel name this run does not have."""
    requested = gfb.load_pair_list(path)
    keys = [gfb.problem_key(p) for p in problems]
    unknown = sorted(set(requested) - set(keys))
    names = {c.name for c in configs}
    absent = sorted({n for v in requested.values() if v != "*" for n in v} - names)
    for what, items in (("problems", unknown), ("kernels", absent)):
        if items:
            raise ValueError(
                f"lists {len(items)} {what} this run does not have (same configs, "
                f"problems, dtype and arch?): {', '.join(items[:3])}"
                + (" ..." if len(items) > 3 else "")
            )
    out_problems, out_pairs, unpaired = [], [], 0
    for prob, key, idx in zip(problems, keys, config_pairs):
        if key not in requested:
            continue
        want = requested[key]
        chosen = [i for i in idx if want == "*" or configs[i].name in want]
        if want != "*":
            unpaired += len(set(want) - {configs[i].name for i in chosen})
        out_problems.append(prob)
        out_pairs.append(chosen)
    used = sorted({i for idx in out_pairs for i in idx})
    new = {old: i for i, old in enumerate(used)}
    return (
        out_problems,
        [configs[i] for i in used],
        [[new[i] for i in idx] for idx in out_pairs],
        unpaired,
    )


def run_search(
    args, settings, arch, config_paths, problems, configs, config_pairs, devices, worker
):
    """Search mode: the adaptive search over each problem's pairs instead of the
    full build and measurement (mx_gemm_search.run_mx_gemm_search). Kernels are
    built into ``--output-dir`` when given (reused as is, and locked against
    other search runs), else into build/ under ``--search-output-dir``."""
    from mx_gemm_search import DriverHooks, mx_record, run_mx_gemm_search

    build_dir = args.output_dir or Path(args.search_output_dir) / "build"

    def build(cfgs, verbose=True, max_workers=None, errors=None, build_timeout=None):
        return setup_multiple_mx_gemm_dispatchers(
            cfgs,
            output_dir=build_dir,
            gfx_arch=arch,
            max_workers=max_workers,
            errors=errors,
            build_timeout=build_timeout,
        )

    hooks = DriverHooks(
        build=build,
        measure=gfb.benchmark_on_devices,
        record=mx_record,
        problem_key=gfb.problem_key,
        load_pairs=gfb.load_pair_list,
        build_reason=gfb.build_failure_summary,
        build_dir=args.output_dir,
    )
    context = {
        "arch": arch,
        "layout": "rcr",
        "configs": [str(p) for p in config_paths],
        "build_dir": str(build_dir),
    }
    eligible = [[configs[i].name for i in idx] for idx in config_pairs]
    return run_mx_gemm_search(
        args,
        settings,
        hooks,
        problems=problems,
        configs=configs,
        eligible=eligible,
        devices=devices,
        worker=worker,
        context=context,
    )


def main():
    parser = argparse.ArgumentParser(
        description="MX GEMM Benchmark Sweep (via Dispatcher)"
    )
    parser.add_argument(
        "configs",
        nargs="*",
        help="TE MX sweep config JSON files (default: bridge_ci_config_<arch>.json)",
    )
    parser.add_argument(
        "--arch",
        default=None,
        help="gfx950 or gfx1250. Auto-detected via rocminfo when omitted.",
    )
    parser.add_argument("--dtype", default="fp4", choices=SUPPORTED_DTYPES)
    parser.add_argument(
        "--problems",
        default=str(EXAMPLE_PROBLEMS),
        help="JSON file of M,N,K problems (default: mx_gemm/configs/example_problems.json)",
    )
    parser.add_argument("--csv", type=str, default="mx_gemm_results.csv")
    parser.add_argument("--workers", type=int, default=8, help="Parallel build workers")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Build dir for generated headers and .so files; reusing it skips "
        "rebuilding kernels (default: a fresh temp dir)",
    )
    parser.add_argument(
        "--devices",
        default=None,
        help="GPUs to use: int count (e.g. 4) or comma-list (e.g. 0,2,5); "
        "bare digit is a count, not an id; default auto-detects all visible",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=20,
        help="Kernels per subprocess (overhead vs fault isolation)",
    )
    parser.add_argument(
        "--kernel-timeout", type=int, default=60, help="Per-kernel timeout (s)"
    )
    parser.add_argument(
        "--max-kernels", type=int, default=0, help="Limit to first N kernels (0=all)"
    )
    parser.add_argument(
        "--max-instances",
        type=int,
        default=None,
        help="Sample at most N kernels per config, like the Old-TE "
        "MX_GEMM_MAX_INSTANCES CMake option (same Sobol/LHS sampler)",
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="Sampling seed for --max-instances"
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Check each kernel's output against the numpy microscaled "
        "reference (global max|out-ref|/max|ref|); a mismatch counts as a failure",
    )
    parser.add_argument(
        "--verify-tol",
        type=float,
        default=gfb.DEFAULT_VERIFY_TOL,
        help=f"Relative tolerance for --verify (default {gfb.DEFAULT_VERIFY_TOL})",
    )
    parser.add_argument(
        "--init",
        choices=("grid", "trig"),
        default="grid",
        help="A, B and scale data: grid (exact fp4/fp8 grid values, scales 2^-3..2^2) "
        "or trig (fp4 only: example 56's -data=trig, E2M1 codes of sin/cos of the "
        "element index, scales 2^-3..2^3)",
    )
    parser.add_argument(
        "--compile-only",
        action="store_true",
        help="Run Phase 1 only (compile all kernels, skip benchmarking)",
    )
    parser.add_argument(
        "--no-shape-specialize",
        action="store_true",
        help="Run every kernel on every problem with its configured shape traits "
        "(default: fit the shape traits of each config whose pipeline has them to "
        "each problem, and skip the configs that cannot run it)",
    )
    parser.add_argument(
        "--pairs",
        default=None,
        metavar="PATH",
        help="Measure only listed pairs: a JSON object mapping 'MxNxK' to kernel "
        'names, or "*" for every kernel paired with that problem (a search\'s '
        "winners.json is accepted). Only the listed kernels are built",
    )
    parser.add_argument(
        "--search-config",
        default=None,
        metavar="PATH",
        help="Adaptive search instead of measuring every pair: a search settings "
        "JSON (see README, e.g. mx_gemm/configs/search_settings_gfx1250_mx_tdm_"
        "scheduled.json). Builds and measures only the kernels the search proposes, "
        "re-verifies the best and writes the confirmed winners as a --pairs file. "
        "Needs --search-output-dir",
    )
    parser.add_argument(
        "--search-output-dir",
        default=None,
        metavar="DIR",
        help="Output of --search-config (winners.json, run.json, trials.jsonl, "
        "summary.json, rounds/, artifacts/, and build/ unless --output-dir is "
        "given); must not hold an earlier run",
    )
    args = parser.parse_args()

    search_settings = None
    if args.search_config is not None or args.search_output_dir is not None:
        # Imported only in search mode, so a run without it loads nothing new.
        from mx_gemm_search import SettingsError, check_search_options

        try:
            search_settings = check_search_options(args)
        except SettingsError as e:
            parser.error(str(e))

    arch = normalize_arch(args.arch) if args.arch else _get_arch()
    config_paths = resolve_configs(args.configs, arch)
    devices = gfb.resolve_devices(args.devices)
    if not args.compile_only and not devices:
        parser.error("No GPUs detected; set --devices explicitly or use --compile-only")

    # ========================================================================
    # Phase 1: Compile kernels (parallel, no GPU)
    # ========================================================================
    print(f"\n{'=' * 80}")
    print("Phase 1: Compile MX GEMM kernels")
    print(f"{'=' * 80}")
    print(f"  Configs: {', '.join(map(str, config_paths))}")
    print(f"  Arch: {arch}  Dtype: {args.dtype}  Layout: rcr")

    all_configs = []
    for cfg_path in config_paths:
        all_configs.extend(
            expand_mx_sweep(
                cfg_path,
                arch,
                dtype=args.dtype,
                max_instances=args.max_instances,
                seed=args.seed,
            )
        )
    if args.max_kernels > 0:
        all_configs = all_configs[: args.max_kernels]

    print(f"  Expanded configs: {len(all_configs)}")
    if not all_configs:
        print(f"  ERROR: 0 configs expanded for {args.dtype} on {arch}")
        return 1

    n_shaped = sum(map(has_shape_traits, all_configs))
    specialize = bool(n_shaped) and not args.no_shape_specialize
    # --pairs and a search name each problem's kernels, so they need the pairing too.
    listed = args.pairs is not None or search_settings is not None
    problems, config_pairs = None, None
    build_configs = all_configs
    if specialize or listed:
        problems = gfb.load_problems(args.problems, gfb.DEFAULT_VARIANT)
        build_configs, config_pairs, dropped = fit_configs(
            all_configs, problems, specialize
        )
        if specialize:
            n_fitted = len(build_configs) - (len(all_configs) - n_shaped)
            print(
                f"  Shape-specialized for {len(problems)} problems: "
                f"{n_shaped} configs -> {n_fitted}, {dropped} "
                "(config, problem) pairs dropped"
            )
    if listed:
        resolve_names(build_configs, args.workers)
    if args.pairs:
        try:
            problems, build_configs, config_pairs, unpaired = select_pairs(
                args.pairs, problems, build_configs, config_pairs
            )
        except (OSError, ValueError) as e:
            print(f"  ERROR: --pairs {args.pairs}: {e}")
            return 1
        print(
            f"  Pair list: {sum(map(len, config_pairs))} pairs over {len(problems)} "
            f"problems ({args.pairs})"
            + (
                f"; {unpaired} listed pairs are not paired with their problem"
                if unpaired
                else ""
            )
        )

    base_env = os.environ.copy()
    base_env["GEMM_PYPATH"] = os.pathsep.join(
        [str(gfb._DISPATCHER_ROOT / "python"), str(_THIS_DIR)]
    )
    worker = (_THIS_DIR / "run_one_mx_gemm_kernel.py", base_env)
    if search_settings is not None:
        return run_search(
            args,
            search_settings,
            arch,
            config_paths,
            problems,
            build_configs,
            config_pairs,
            devices,
            worker,
        )
    print(f"  Build workers: {args.workers}")

    t0 = time.perf_counter()
    lib_paths = setup_multiple_mx_gemm_dispatchers(
        build_configs,
        output_dir=args.output_dir,
        gfx_arch=arch,
        max_workers=args.workers,
    )
    build_time = time.perf_counter() - t0
    built_kernels, duplicate_count = gfb.unique_built_kernels(build_configs, lib_paths)
    n_build_fail = sum(lib is None for lib in lib_paths)

    print(
        f"\n  Built {len(build_configs)} configs -> {len(built_kernels)} unique kernels "
        f"({duplicate_count} duplicates filtered, {n_build_fail} build failures) "
        f"in {build_time:.0f}s"
    )
    if not built_kernels:
        print("  ERROR: No kernels built successfully")
        return 1
    if args.compile_only:
        print("\n  --compile-only: skipping benchmark phases")
        return 1 if n_build_fail else 0

    # ========================================================================
    # Phase 2: Load problems
    # ========================================================================
    print(f"\n{'=' * 80}")
    print("Phase 2: Load test problems")
    print(f"{'=' * 80}")

    if problems is None:
        problems = gfb.load_problems(args.problems, gfb.DEFAULT_VARIANT)
    print(f"  Problems: {len(problems)}  Init: {args.init}")
    if config_pairs is not None:
        kernel_of = built_kernel_indices(build_configs, lib_paths, built_kernels)
        pairs = []
        for indices in config_pairs:
            kernels = []
            for i in indices:
                if kernel_of[i] is not None and kernel_of[i] not in kernels:
                    kernels.append(kernel_of[i])
            pairs.append(kernels)
        print(f"  Total measurements: {sum(map(len, pairs))}")
    else:
        pairs = [range(len(built_kernels))] * len(problems)
        print(
            f"  Total measurements: {len(built_kernels)} x {len(problems)} = "
            f"{len(built_kernels) * len(problems)}"
        )

    csv_path = Path(args.csv)
    stats = gfb.benchmark_on_devices(
        problems,
        pairs,
        built_kernels,
        devices,
        args,
        *worker,
        csv_path,
        extra={"dtype": args.dtype, "arch": arch, "init": args.init},
    )
    gfb.print_summary(build_time, stats, devices, csv_path)
    if n_build_fail:
        print(f"  Build failures: {n_build_fail}")
    return 1 if stats["failures"] or n_build_fail else 0


if __name__ == "__main__":
    sys.exit(main())
