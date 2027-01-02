#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Grouped GEMM benchmark and opt-in adaptive search via the Dispatcher.

One problem is one ordered list of (M,N,K) triples run in a single launch.
Configs with a streamk_config block select grouped Stream-K. Both kinds may
be searched or swept together. Builds are parallel; GPU work is serial, in
disposable subprocesses. A search builds only the proposed kernels and always
verifies every group, including in fresh confirmation calls.

Usage:
    python grouped_gemm_full_benchmark.py grouped_gemm/configs/default_config.json \
        --arch gfx942 --verify --csv grouped_gemm_results.csv

Use --problems with a JSON file of [{"groups": [[M,N,K], ...]}, ...].
"""

import argparse
import csv
import json
import math
import subprocess
import sys
import time
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_THIS_DIR))

import gemm_full_benchmark as gfb  # noqa: E402  (also sets up sys.path)
import adaptive_search  # noqa: E402
from gemm_search import host_input_rate  # noqa: E402
from gemm_utils import (  # noqa: E402
    STATUS_OK,
    STATUS_UNSUPPORTED,
    STREAMK_BUDGET_ENV,
    _fp8_uses_ocp,
    _resolve_arch,
    add_streamk_args,
    expand_sweep,
    numpy_dtype_for,
    streamk_budgets_arg,
    unique_by_name,
    with_streamk_budgets,
)

DEFAULT_PROBLEMS = [
    {"groups": [[1024, 1024, 1024]] * 4},
    {"groups": [[2048, 2048, 2048]] * 4},
    {"groups": [[1024, 1024, 1024]] * 8},
    {
        "groups": [
            [512, 1024, 2048],
            [1024, 512, 1024],
            [2048, 2048, 512],
            [256, 768, 1024],
        ]
    },
]


def load_problems(path):
    if not path:
        return DEFAULT_PROBLEMS
    with open(path) as f:
        data = json.load(f)
    problems = data.get("problems") if isinstance(data, dict) else data
    if not isinstance(problems, list) or not problems:
        raise ValueError(f"{path}: expected a nonempty list of grouped problems")
    out = []
    for i, p in enumerate(problems):
        groups = p.get("groups") if isinstance(p, dict) else None
        if not isinstance(groups, list) or not groups:
            raise ValueError(f"{path}: problem {i}: expected a nonempty groups list")
        for j, dims in enumerate(groups):
            if not (
                isinstance(dims, list)
                and len(dims) == 3
                and all(type(d) is int and d > 0 for d in dims)
            ):
                raise ValueError(
                    f"{path}: problem {i} group {j}: expected positive integer "
                    f"[M,N,K], got {dims!r}"
                )
        out.append({"groups": groups})
    return out


def problem_key(prob):
    """Keep order and multiplicity, not just the count or aggregate FLOPs."""
    return ";".join(f"{m}x{n}x{k}" for m, n, k in prob["groups"])


def _problem_dims(prob):
    """Aggregate (group_count, total_flops) for reporting."""
    groups = prob["groups"]
    flops = sum(2.0 * m * n * k for (m, n, k) in groups)
    return len(groups), flops


def _expand_configs(args):
    configs = []
    for path in args.configs:
        with open(path) as f:
            data = json.load(f)
        if not isinstance(data, dict) or not isinstance(
            data.get("streamk_config", {}), dict
        ):
            raise ValueError(
                f"{path}: expected a sweep object with optional streamk_config object"
            )
        streamk = "streamk_config" in data
        expanded = expand_sweep(
            path,
            args.arch,
            dtype=args.dtype,
            layout=args.layout,
            variant="grouped_stream_k" if streamk else "grouped",
            reduction_strategies=(
                [args.reduction_strategy]
                if streamk and args.reduction_strategy
                else None
            ),
        )
        if not expanded:
            print(
                f"  WARNING: {path}: no kernels for {args.arch} {args.dtype} "
                f"{args.layout}; check warp tiles, pipelines and reductions"
            )
        configs.extend(expanded)
    # The cap counts physical kernels, not their launch-time budget variants.
    kernels = unique_by_name(configs)
    if args.max_kernels:
        kernels = kernels[: args.max_kernels]
    return with_streamk_budgets(kernels, args.budget_pct)


def _select_pairs(path, problems, configs):
    """Restrict a recheck to the listed winners before any compilation."""
    pairs = gfb.load_pair_list(path)
    unknown = set(pairs) - {problem_key(p) for p in problems}
    if not pairs or unknown:
        raise ValueError(
            f"--pairs {path}: empty or unknown group lists {sorted(unknown)}; "
            "use the same --problems"
        )
    names = {c.name for c in configs}
    for key, wanted in pairs.items():
        if wanted == "*":
            pairs[key] = names
        elif not wanted or set(wanted) - names:
            raise ValueError(
                f"--pairs {path}: empty or unknown kernels for {key}: "
                f"{sorted(set(wanted) - names)}; check configs, dtype, "
                "layout, arch and --budget-pct"
            )
    needed = {n for wanted in pairs.values() for n in wanted}
    return pairs, [c for c in configs if c.name in needed]


def _failure(status, diag):
    return {"status": status, "diag": diag}


def _measurement(result, cfg, prob, args):
    """Accept a timing only for the requested kernel and the entire group list."""
    if result.get("kernel") != cfg.kernel_config.name:
        return _failure(
            "invalid_measurement", f"unexpected kernel {result.get('kernel')!r}"
        )
    error = str(result.get("error", "worker failed"))
    if result.get("skipped") or result.get("status") == STATUS_UNSUPPORTED:
        return _failure("unsupported", f"{error} (unsupported group list)")
    if result.get("ok") is not True or result.get("status", STATUS_OK) != STATUS_OK:
        why = adaptive_search.memory_failure("grouped worker", None, error)
        if why:
            return _failure(adaptive_search.HOST_MEMORY, why)
        if result.get("invalid_measurement"):
            return _failure("invalid_measurement", error)
        return _failure(
            "numeric_fail" if result.get("verified") is False else "run_error", error
        )
    count, flops = _problem_dims(prob)
    ms = result.get("ms")
    if result.get("group_count") != count or not adaptive_search.valid_latency(ms):
        return _failure(
            "invalid_measurement",
            f"expected {count} groups and positive ms; "
            f"got groups={result.get('group_count')!r}, ms={ms!r}",
        )
    if result.get("non_zero") != 1:
        return _failure("numeric_fail", "empty or all-zero output")
    row = {
        "status": "ok",
        "latency_ms": ms,
        "tflops": flops / (ms * 1e9),
        "non_zero": 1,
    }
    if args.verify:
        rel, index = result.get("max_rel"), result.get("worst_group")
        if (
            type(index) is not int
            or not 0 <= index < count
            or type(rel) not in (int, float)
            or not math.isfinite(rel)
            or rel < 0
        ):
            return _failure(
                "invalid_measurement", f"invalid verification result: {result}"
            )
        if result.get("verified") is not True or rel > args.verify_tol:
            return _failure(
                "numeric_fail",
                f"group {index} {prob['groups'][index]}: "
                f"verified={result.get('verified')!r}, max_rel={rel:.5g}, "
                f"tolerance={args.verify_tol:g}",
            )
        row.update(verified=True, max_rel=rel, worst_group=index)
    return row


def measure_batch(prob, batch, args, worker, host_cache=None):
    """One isolated worker. A verified search always supplies a singleton batch."""
    path, env = worker
    items = [
        {
            "problem": prob,
            "so_path": str(lib),
            "kernel_name": cfg.kernel_config.name,
            "dtype": cfg.dtype_a,
            "layout": cfg.layout,
            "arch": cfg.gfx_arch,
            "env": cfg.launch_env,
        }
        for cfg, lib in batch
    ]
    payload = {
        "items": items,
        "verify": args.verify,
        "verify_tol": args.verify_tol,
        "check_identity": True,
        "host_cache": host_cache,
    }
    timeout = args.kernel_timeout * len(batch)
    if args.verify:
        # The worker shares the encoded inputs and references across the batch.
        inputs = sum((m + n) * k for m, n, k in prob["groups"])
        timeout += adaptive_search.host_allowance_s(
            _problem_dims(prob)[1], inputs, host_input_rate(args.dtype)
        )

    def fail_batch(status, error):
        return [_failure(status, error) for _ in batch]

    try:
        proc = subprocess.run(
            [sys.executable, str(path)],
            input=json.dumps(payload),
            env=env,
            text=True,
            errors="replace",
            capture_output=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return fail_batch("timeout", f"{len(batch)} kernel(s) exceeded {timeout}s")
    except OSError as e:
        return fail_batch("run_error", f"cannot start {path}: {e}")

    tail = proc.stderr.strip()[-500:]
    if proc.returncode:
        why = adaptive_search.memory_failure(
            "grouped worker", proc.returncode, "", tail
        )
        if why:
            return fail_batch(adaptive_search.HOST_MEMORY, why)
        return fail_batch(
            "run_error", f"worker exited with code {proc.returncode}: {tail}"
        )
    results = {}
    for line in proc.stdout.splitlines():
        try:
            result = json.loads(line)
        except ValueError:
            return fail_batch("invalid_measurement", f"bad worker output: {line[:200]}")
        idx = result.get("idx") if isinstance(result, dict) else None
        if type(idx) is not int or not 0 <= idx < len(batch) or idx in results:
            return fail_batch(
                "invalid_measurement", f"bad or duplicate worker index {idx!r}"
            )
        results[idx] = _measurement(result, batch[idx][0], prob, args)
    return [
        results.get(i, _failure("run_error", f"missing worker result {i}: {tail}"))
        for i in range(len(batch))
    ]


def main():
    parser = argparse.ArgumentParser(
        description="Grouped GEMM Benchmark Sweep (via Dispatcher)"
    )
    parser.add_argument("configs", nargs="+", help="TE grouped sweep config JSON files")
    parser.add_argument("--arch", help="GPU target (default: auto-detect)")
    parser.add_argument(
        "--dtype", default="fp16", choices=("fp16", "bf16", "fp8", "bf8")
    )
    parser.add_argument("--layout", default="rcr", choices=("rcr", "rrr", "crr", "ccr"))
    parser.add_argument("--problems", help="JSON file of grouped problems")
    parser.add_argument(
        "--csv", help="Sweep results (default: grouped_gemm_results.csv)"
    )
    parser.add_argument(
        "--pairs",
        help="Benchmark only these group-list/kernel pairs "
        "(e.g. a search's winners.json)",
    )
    parser.add_argument("--workers", type=int, default=8, help="Parallel build workers")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=20,
        help="Kernels per subprocess (overhead vs fault isolation; always 1 in search)",
    )
    parser.add_argument(
        "--kernel-timeout", type=int, default=60, help="Per-kernel timeout (s)"
    )
    parser.add_argument(
        "--max-kernels", type=int, default=0, help="Limit to first N kernels (0=all)"
    )
    add_streamk_args(parser)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Check each group against an FP32 reference",
    )
    parser.add_argument(
        "--verify-tol",
        type=float,
        default=gfb.DEFAULT_VERIFY_TOL,
        help="Maximum relative error in any group (default: 0.02)",
    )
    parser.add_argument(
        "--search-config", help="Adaptive search settings JSON (implies --verify)"
    )
    parser.add_argument(
        "--search-output-dir", help="Fresh directory for the search results"
    )
    args = parser.parse_args()
    if args.workers < 1 or args.batch_size < 1 or args.kernel_timeout < 1:
        parser.error("--workers, --batch-size and --kernel-timeout must be positive")
    if args.max_kernels < 0:
        parser.error("--max-kernels cannot be negative")
    if not math.isfinite(args.verify_tol) or args.verify_tol <= 0:
        parser.error("--verify-tol must be finite and positive")
    args.budget_pct = streamk_budgets_arg(parser, args)

    settings = pairs = None
    csv_path = Path(args.csv or "grouped_gemm_results.csv")
    try:
        if args.search_config is not None or args.search_output_dir is not None:
            settings = adaptive_search.check_search_options(
                args, conflicts=(("--csv", "csv"), ("--pairs", "pairs"))
            )
            if settings.warm_start and settings.warm_start.ranked_csv:
                parser.error(
                    "grouped search cannot use single-GEMM ranked_csv; "
                    "use warm_start.cover or a grouped winners.json as pairs_file"
                )
        elif any(
            csv_path.resolve() == Path(f).resolve()
            for f in [*args.configs, args.problems, args.pairs]
            if f
        ):
            parser.error("--csv must not overwrite an input file")
        problems = load_problems(args.problems)
        args.arch = _resolve_arch(args.arch)
        # Fail before building if the worker cannot encode this dtype.
        numpy_dtype_for(args.dtype, use_ocp=_fp8_uses_ocp(args.arch))
        configs = _expand_configs(args)
        if args.pairs:
            pairs, configs = _select_pairs(args.pairs, problems, configs)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as e:
        parser.error(str(e))
    if not configs:
        print(
            "  ERROR: No grouped kernels expanded; check configs, arch, dtype and layout"
        )
        return 1
    print(
        f"  {args.arch} {args.dtype} {args.layout}: {len(configs)} candidates, "
        f"{len(problems)} grouped problems"
    )
    _, env = gfb.worker_setup()
    env.pop(STREAMK_BUDGET_ENV, None)
    worker = _THIS_DIR / "run_one_grouped_gemm_kernel.py", env
    if settings is not None:
        from grouped_gemm_search import run_grouped_search

        return run_grouped_search(
            args, settings, problems, configs, worker, problem_key, measure_batch
        )

    t0 = time.perf_counter()
    errors = {}
    lib_paths = gfb.build_kernels(
        configs, verbose=True, max_workers=args.workers, errors=errors
    )
    build_time = time.perf_counter() - t0
    built_kernels, _ = gfb.unique_built_kernels(configs, lib_paths)
    build_failures = {
        c.kernel_config.name for c, lib in zip(configs, lib_paths) if lib is None
    }
    for name in sorted(build_failures):
        print(f"  {name}: build failed: {gfb.build_failure_summary(errors.get(name))}")
    if not built_kernels:
        print("  ERROR: No kernels built successfully")
        return 1

    csv_fields = [
        "kernel",
        "problem_idx",
        "group_count",
        "total_flops",
        "latency_ms",
        "tflops",
        "non_zero",
        "problem",
        "budget_pct",
        "status",
        "max_rel",
        "verified",
        "worst_group",
    ]
    total_measurements = total_failures = skipped = unmeasured = 0
    bench_t0 = time.perf_counter()
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for prob_idx, prob in enumerate(problems):
            key = problem_key(prob)
            if pairs is not None and key not in pairs:
                continue
            kernels = [
                x for x in built_kernels if pairs is None or x[0].name in pairs[key]
            ]
            count, flops = _problem_dims(prob)
            print(f"\nProblem {prob_idx}: {key} ({len(kernels)} kernels)")
            before = total_measurements
            for start in range(0, len(kernels), args.batch_size):
                batch = kernels[start : start + args.batch_size]
                rows = measure_batch(prob, batch, args, worker)
                for (cfg, _), row in zip(batch, rows):
                    if row["status"] != "ok":
                        print(f"  {cfg.name}: {row['status']}: {row['diag']}")
                        if row["status"] == "unsupported":
                            skipped += 1
                        else:
                            total_failures += 1
                        continue
                    check = f" verified rel={row['max_rel']:.2e}" if args.verify else ""
                    print(
                        f"  {cfg.name}: {row['latency_ms']:.4f} ms "
                        f"{row['tflops']:.2f} TFLOPS{check}"
                    )
                    writer.writerow(
                        {
                            "kernel": cfg.name,
                            "problem_idx": prob_idx,
                            "problem": key,
                            "group_count": count,
                            "total_flops": flops,
                            "budget_pct": getattr(cfg, "budget_pct", ""),
                            **row,
                        }
                    )
                    f.flush()
                    total_measurements += 1
            if total_measurements == before:
                print(f"  ERROR: no valid measurement for {key}")
                unmeasured += 1
    bench_time = time.perf_counter() - bench_t0
    print(f"\n{'=' * 80}")
    print("BENCHMARK COMPLETE")
    print(f"{'=' * 80}")
    print(f"  Build time: {build_time:.0f}s")
    print(f"  Benchmark time: {bench_time:.0f}s")
    print(f"  Total time: {build_time + bench_time:.0f}s")
    print(f"  Successful measurements: {total_measurements}")
    print(f"  Failed measurements: {total_failures}")
    print(f"  Unsupported: {skipped}")
    print(f"  Output: {csv_path}")
    return int(bool(build_failures or total_failures or unmeasured))


if __name__ == "__main__":
    sys.exit(main())
