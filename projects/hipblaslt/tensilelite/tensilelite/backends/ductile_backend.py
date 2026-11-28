# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""
DuctileBackend: Genetic algorithm-based parameter search strategy.

This backend uses a genetic algorithm to search the fork parameter space,
iteratively evaluating promising candidates and culling poor performers.
It requires the Ductile GA modules.
"""

from typing import List, Dict, Any, Callable, Tuple
import numpy as np
import csv
import functools
import os
import shutil
import time
from copy import deepcopy

import rocisa

from ..Common import Path, print1, printExit, printWarning, BENCHMARK_DATA_DIR
from ..Common.GlobalParameters import defaultSolution, globalParameters
from ..Common.TimingInstrumentation import record_timing, timing_context
from ..SolutionStructs.Naming import getKernelFileBase, getSolutionNameMin
from ..KernelWriterAssembly import KernelWriterAssembly
from ..Components.TDMFuse import tdmABShareOneLoad
from .base import OptimizationBackend


from ..ductile import config as ductile_config
from ..ductile.core import SearchSpace, Selection, Crossover, Mutation, Mating, Survival
from ..ductile.core.population import Individual
from ..ductile.algorithm import GeneticAlgorithm


def _generate_single_solution_with_groups(perm, problemType, constantParams, assembler, debugConfig, isaInfoMap, silent=False):
    """Generate a single solution from a permutation, handling group_ parameter expansion."""
    from ..BenchmarkProblems import _build_and_validate_solution

    solution = {
        "ProblemType": deepcopy(problemType.state),
        "ISA": next(iter(isaInfoMap.keys()))
    }
    solution.update(constantParams)
    solution.update(perm)

    # Expand group_ parameters
    for p in list(perm.keys()):
        if p.startswith("group_"):
            solution.update(perm[p])
            if p in solution:
                del solution[p]

    return _build_and_validate_solution(solution, assembler, debugConfig, isaInfoMap, silent=silent)


def _repeats_equal_hint_kernel(solution) -> bool:
    """True when the solution builds the TemporalHintA=TemporalHintB=0 code under another name.

    Where one TDM load moves both A and B (tdmABShareOneLoad), a TemporalHint is
    emitted only when TemporalHintA and TemporalHintB agree, so a disagreeing pair
    issues the same instructions as both hints at 0. Its kernel name differs, so
    the GA would build and time it as a separate kernel.
    """
    return tdmABShareOneLoad(solution) and solution["TemporalHintA"] != solution["TemporalHintB"]


def _validate_solution(problemType, constantParams, assembler, debugConfig, isaInfoMap, perm, get_kernel_src=False, rocIsaData=None):
    """Validate a solution candidate for GA SearchSpace constraint checking.

    Besides TensileLite's own rejection, a candidate that only renames another
    kernel (_repeats_equal_hint_kernel) is invalid here, so the GA redraws it.
    """
    if rocIsaData is not None:
        rocisa.rocIsa.getInstance().setData(rocIsaData)

    solution_object = _generate_single_solution_with_groups(
        perm, problemType, constantParams, assembler, debugConfig, isaInfoMap, silent=True
    )
    if solution_object is None or _repeats_equal_hint_kernel(solution_object):
        return False

    kernelWriterAssembly = KernelWriterAssembly(assembler, debugConfig)
    try:
        kernelWriterAssembly._initKernel(solution_object, {}, {})
        if get_kernel_src:
            kernelWriterAssembly._getKernelSource(solution_object)
    except RuntimeError:
        return False

    return True


def _generate_ga_solutions(problemType, constantParams, individuals, assembler, debugConfig, isaInfoMap):
    """Match Ductile/BenchmarkProblems.py generateGASolutions behavior.

    Important: returns a list aligned with individuals, inserting None for duplicates
    or invalid candidates so the GA index mapping remains stable.
    """
    solutions = []
    solutionSet = set()
    baseSet = set()

    for perm in individuals:
        solutionObject = _generate_single_solution_with_groups(
            perm, problemType, constantParams, assembler, debugConfig, isaInfoMap
        )

        if solutionObject is not None:
            base = getKernelFileBase(debugConfig.splitGSU, solutionObject)
            if solutionObject not in solutionSet and base not in baseSet:
                solutionSet.add(solutionObject)
                baseSet.add(base)
                solutions.append(solutionObject)
            else:
                solutions.append(None)
        else:
            solutions.append(None)

    return solutions


_UNSET = object()

# Solution parameters Tensile reads with state.get(name, default) that defaultSolution leaves out.
_IMPLICIT_DEFAULTS = {"TDMFuse": 0, "PrefetchGlobalReadA": -1, "PrefetchGlobalReadB": -1}


def _tensile_default(name: str):
    return defaultSolution.get(name, _IMPLICIT_DEFAULTS.get(name, _UNSET))


def _seed_value(seed: Dict[str, Any], name: str):
    """The seed's value of ``name``, Tensile's default when the seed leaves it out, else _UNSET."""
    return seed[name] if name in seed else _tensile_default(name)


def _entry_matches(seed: Dict[str, Any], entry: Dict[str, Any]) -> bool:
    return all(_seed_value(seed, p) is _UNSET or _seed_value(seed, p) == v for p, v in entry.items())


def _widen_for_seeds(fork_params: Dict[str, list], param_groups: List[List[Dict[str, Any]]],
                     constant_params: Dict[str, Any], weights, seeds: List[Dict[str, Any]], tile_params=()):
    """Widen the search space so that it holds every seed. Updates fork_params in place and returns the param
    groups and weights to use, with a list of what was added.

    A forked parameter gains the seed's value, and a constant the seed differs from becomes a forked parameter with
    both values. A parameter the seed leaves out stands for Tensile's default, which the seeded kernel uses, so a
    forked parameter gains it and a constant that differs from it is forked with both values. A
    group without a matching entry gains one with the seed's values, copied from an entry with the same
    MatrixInstruction so its other parameters stay valid, and weighted like the least likely entry. Seed values of
    ``tile_params`` are offered only on the seed's tile: an entry of the MatrixInstruction group that carries them.
    """
    groups = [list(group) for group in param_groups]
    weights = [dict(w) for w in (weights or [])]
    grouped = {p for group in groups for entry in group for p in entry}
    tile_group = next((i for i, group in enumerate(groups) if any("MatrixInstruction" in e for e in group)), None)
    added = []
    for seed in seeds:
        on_tile = {}
        for name, value in seed.items():
            if name in grouped:
                continue
            if name in fork_params:
                offered = list(fork_params[name])
            elif name in constant_params:
                offered = [constant_params[name]]
            else:
                offered = [] if _tensile_default(name) is _UNSET else [_tensile_default(name)]
            if value in offered:
                continue
            if tile_group is not None and (name in tile_params or not offered):
                on_tile[name] = value
            else:
                fork_params[name] = offered + [value]
                added.append(f"{name}={fork_params[name]}")
        for name, values in list(fork_params.items()):
            default = _tensile_default(name)
            if name not in seed and name not in grouped and default is not _UNSET and default not in values:
                fork_params[name] = list(values) + [default]
                added.append(f"{name}={fork_params[name]}")
        for name, value in constant_params.items():
            default = _tensile_default(name)
            if (name not in seed and name not in grouped and name not in fork_params and default is not _UNSET
                    and value != default):
                fork_params[name] = [value, default]
                added.append(f"{name}={fork_params[name]}")
        for i, group in enumerate(groups):
            extra = on_tile if i == tile_group else {}
            matches = [entry for entry in group if _entry_matches(seed, entry)]
            if matches:
                entry = {**max(matches, key=len), **extra}
            else:
                mi = _seed_value(seed, "MatrixInstruction")
                same_mi = [e for e in group if e.get("MatrixInstruction") == mi]
                entry = dict(same_mi[0] if same_mi else group[0])
                entry.update({p: _seed_value(seed, p) for p in entry if _seed_value(seed, p) is not _UNSET})
                entry.update(extra)
            if entry in group:
                continue
            group.append(entry)
            added.append(f"group_{i}+={entry}")
            for w in weights:
                if f"group_{i}" in w and len(w[f"group_{i}"]) == len(group) - 1:
                    w[f"group_{i}"] = list(w[f"group_{i}"]) + [max(w[f"group_{i}"])]
    return groups, weights, added


def _seed_individuals(space_map: Dict[str, list], seeds: List[Dict[str, Any]]):
    """Turn known kernels into GA individuals for the first generation.

    Each seed maps Tensile parameter names to values, e.g. a tuned kernel's fork parameters; a parameter it leaves
    out takes Tensile's default. A plain variable takes the seed's value; a ``group_<i>`` variable takes the entry
    whose parameters all equal the seed's, the one with the most parameters when several match; a plain variable
    that entry sets is overridden by it and takes its first value. Raises ValueError when a seed holds a value the
    search space does not offer.
    """
    individuals = []
    for n, seed in enumerate(seeds):
        X, problems, from_groups = {}, [], set()
        for var, values in space_map.items():
            if var.startswith("group_"):
                matches = [i for i, entry in enumerate(values) if _entry_matches(seed, entry)]
                if matches:
                    X[var] = max(matches, key=lambda i: len(values[i]))
                    from_groups.update(values[X[var]])
                else:
                    problems.append(f"{var}: no entry matches")
        for var, values in space_map.items():
            if var.startswith("group_"):
                continue
            if var in from_groups:
                X[var] = 0
            elif _seed_value(seed, var) is _UNSET:
                problems.append(f"{var}: missing")
            elif _seed_value(seed, var) in values:
                X[var] = values.index(_seed_value(seed, var))
            else:
                problems.append(f"{var}={_seed_value(seed, var)!r} not in {values}")
        if problems:
            raise ValueError(f"DuctileBackend: seed {n} does not fit the search space: {'; '.join(problems)}")
        individuals.append(Individual(X))
    return individuals


def _read_and_validate_scores_csv(results_filename: str, expected_cols: List[str]) -> np.ndarray:
    """Read benchmark scores from CSV and validate expected columns and row data.

    Validates:
      - non-empty CSV with a header row
      - presence of all expected columns
      - each data row has all expected columns
      - each selected cell is parseable as float
    """
    with open(results_filename, "r") as f:
        reader = csv.reader(f)
        try:
            headers = [h.strip() for h in next(reader)]
        except StopIteration:
            printExit(f"BenchmarkProblems: Empty CSV results file: {results_filename}")

        if not headers:
            printExit(f"BenchmarkProblems: Missing CSV header row in results file: {results_filename}")

        col_indices = []
        for solution_name in expected_cols:
            if solution_name not in headers:
                printExit(
                    "BenchmarkProblems: Missing expected result column for valid solution "
                    f"'{solution_name}' in {results_filename}"
                )
            col_indices.append(headers.index(solution_name))

        rows = []
        for row_num, row in enumerate(reader, start=2):
            row_scores = []
            for solution_name, col_idx in zip(expected_cols, col_indices):
                if col_idx >= len(row):
                    printExit(
                        "BenchmarkProblems: Malformed CSV row in results file "
                        f"'{results_filename}': row {row_num} is missing value for column "
                        f"'{solution_name}'"
                    )
                try:
                    row_scores.append(float(row[col_idx]))
                except ValueError:
                    printExit(
                        "BenchmarkProblems: Non-float result value in results file "
                        f"'{results_filename}': row {row_num}, column '{solution_name}', "
                        f"value '{row[col_idx]}'"
                    )
            rows.append(row_scores)

    if not rows:
        printExit(f"BenchmarkProblems: No data rows found in results file: {results_filename}")

    return np.array(rows, dtype=np.float32)


class DuctileBackend(OptimizationBackend):
    """Backend for genetic algorithm-based parameter optimization.
    
    Uses Ductile's GA implementation to iteratively search the fork parameter space,
    focusing effort on promising regions and avoiding exhaustive enumeration.
    """

    def run(self, 
            backend_config: Dict[str, Any],
            benchmark_config: Dict[str, Any],
            benchmark_runner: Callable[[List[Any]], Tuple[str, int]],
            cacheValid: bool = False,
            buildOnly: bool = False) -> None:
        """Execute GA optimization loop.
        
        Creates GA instance with _evaluate callback, runs optimization,
        and performs post-optimization verification.
        
        Args:
            backend_config: Configuration dict containing backend-specific settings.
            benchmark_config: Backend step configuration containing:
                - forkParams, constantParams, paramGroups
                - problemType, assembler, debugConfig, isaInfoMap
                - sourcePath
            benchmark_runner: Function returning (resultsFileName, returncode)
            cacheValid: DuctileBackend does not support caching; warns and forces False
            buildOnly: DuctileBackend does not support build-only mode; warns and forces False
            
        Returns:
            None
        """
        setup_start_ns = time.perf_counter_ns()
        source_path = benchmark_config.get("sourcePath", None)

        if cacheValid:
            printWarning("DuctileBackend: cacheValid is not supported; running with cacheValid=False")
        if buildOnly:
            printWarning("DuctileBackend: buildOnly is not supported; running full benchmark")

        if "benchmarkStep" not in benchmark_config or benchmark_config["benchmarkStep"] is None:
            raise ValueError("BenchmarkProblems: Missing required backend config key: benchmarkStep")
        
        benchmark_step = benchmark_config["benchmarkStep"]
        fork_params = benchmark_step.forkParams.copy()
        param_groups = benchmark_step.paramGroups
        constant_params = benchmark_step.constantParams
        problem_type = benchmark_config.get("problemType")
        assembler = benchmark_config.get("assembler")
        debug_config = benchmark_config.get("debugConfig")
        isa_info_map = benchmark_config.get("isaInfoMap")

        if problem_type is None or assembler is None or debug_config is None or isa_info_map is None:
            raise ValueError("DuctileBackend: Missing required config keys: problemType, assembler, debugConfig, isaInfoMap")

        rocisa_data = rocisa.rocIsa.getInstance().getData()
        validate_fn = functools.partial(
            _validate_solution, problem_type, constant_params, assembler, debug_config, isa_info_map,
            rocIsaData=rocisa_data,
        )

        # Merge once per run from defaults.yaml + overrides.
        merged_config = ductile_config.update(backend_config)

        seeds = merged_config.get("seeds") or []
        if seeds:
            param_groups, merged_config["weights"], added = _widen_for_seeds(
                fork_params, param_groups, constant_params, merged_config.get("weights"), seeds,
                merged_config.get("seed_tile_params") or (),
            )
            if added:
                print1(f"# DuctileBackend: Widened the search space for {len(seeds)} seed(s): {'; '.join(added)}")

        # Apply group_x logic from Ductile/BenchmarkProblems.py.
        for i, group in enumerate(param_groups):
            if len(group) == 1:
                for p in group:
                    constant_params.update(p)
            else:
                fork_params[f"group_{i}"] = group

        space = SearchSpace(
            fork_params,
            valid=validate_fn,
            max_iters=merged_config["max_iters"]
        )

        selection = Selection.get(**ductile_config.populate(merged_config, "selection"))
        crossover = Crossover.get(**ductile_config.populate(merged_config, "crossover"))
        mutation = Mutation(space, **merged_config["mutation"])
        mating = Mating(
            space=space,
            selection=selection,
            crossover=crossover,
            mutation=mutation,
            max_iters=merged_config["max_iters"]
        )
        survival = Survival.get(**ductile_config.populate(merged_config, "survival"))
        
        print1(f"# DuctileBackend: Starting GA optimization")

        _last_results_file = [None]

        def _evaluate(individuals):
            """Fitness callback for GA - returns multi-dimensional fitness array.
            
            Takes GA individuals (parameter dicts), benchmarks them, reads CSV results,
            and returns fitness scores array matching multi-dimensional benchmark results.
            Uses Ductile/BenchmarkProblems.py error handling patterns.
            
            Args:
                individuals: List of parameter dicts from GA population
                
            Returns:
                2D numpy array of fitness scores with shape (n_sizes, len(individuals))
                where n_sizes is the number of benchmark problem sizes
            """
            # Ductile path uses Ductile-native generation to preserve per-individual alignment and duplicate handling.
            with timing_context("python_ductile_generate_solutions"):
                converted = _generate_ga_solutions(
                    problem_type,
                    constant_params,
                    individuals,
                    assembler,
                    debug_config,
                    isa_info_map,
                )
            solutions = []
            for idx, solution in enumerate(converted):
                if solution is not None:
                    solution.solIdx = idx
                    solutions.append(solution)
            
            print1(f"# DuctileBackend: Generated {len(solutions)} valid solutions from {len(individuals)} candidates")
            
            # Ductile always clears previous run artifacts before re-benchmarking each population.
            if source_path and os.path.isdir(source_path):
                with timing_context("python_ductile_clear_artifacts"):
                    shutil.rmtree(source_path)

            # Benchmark solutions - Ductile forces no cache and no build-only.
            results_filename, returncode = benchmark_runner(solutions, isCached=False, buildOnly=False)
            _last_results_file[0] = results_filename

            if not results_filename or not os.path.isfile(results_filename):
                printExit(f"BenchmarkProblems: Expected results file does not exist: {results_filename}")

            expected_cols = [getSolutionNameMin(solution, debug_config.splitGSU) for solution in solutions]
            if len(set(expected_cols)) != len(expected_cols):
                printExit("BenchmarkProblems: Duplicate solution names detected in expected results columns")

            with timing_context("python_ductile_read_scores"):
                scores = _read_and_validate_scores_csv(results_filename, expected_cols)
            
            # Extract scores from CSV
            n_sizes = scores.shape[0]
            if n_sizes == 1:
                scores = scores[None, ...]
            
            # Build multi-dimensional fitness array: (n_sizes, len(individuals))
            # nGFlops[i, j] = performance of solution j at problem size i.
            # Candidates that never produced a solution (duplicates/invalid params) keep
            # the -1.0 sentinel below, distinguishing "never built" from "built but
            # nan/inf/negative", which the guard below coalesces to 0.
            nGFlops = np.full((n_sizes, len(individuals)), -1.0, dtype=np.float32)
            idxs = [si.solIdx for si in solutions]
            nGFlops[:, idxs] = scores

            # Guard against non-finite fitness values (e.g. inf from a zero-time benchmark
            # measurement) in addition to negative/failed scores, so a single bad sample
            # can't poison best.F for the rest of the run.
            nGFlops[~np.isfinite(nGFlops) | np.isnan(nGFlops)] = 0
            nGFlops[nGFlops < 0] = -1.0
            
            return nGFlops
        

        # Time inside _evaluate (which includes benchmark_runner and so the build and client
        # timers), and the gaps around it while ga.optimize() runs. The gap before the first
        # evaluation is the initial population sampling (validity checks in joblib workers); the
        # gaps between evaluations are the GA's own selection/mating/survival/checkpoint work.
        evaluate_ns = [0]
        gap = {"active": False, "last_end": 0, "evals": 0, "sampling_ns": 0, "between_ns": 0}
        _evaluate_inner = _evaluate

        def _evaluate(individuals):
            start = time.perf_counter_ns()
            if gap["active"]:
                if gap["evals"] == 0:
                    gap["sampling_ns"] += start - gap["last_end"]
                else:
                    gap["between_ns"] += start - gap["last_end"]
                gap["evals"] += 1
            try:
                return _evaluate_inner(individuals)
            finally:
                end = time.perf_counter_ns()
                evaluate_ns[0] += end - start
                gap["last_end"] = end

        root = Path(benchmark_config.get("rootPath", "."))
        cfg_name = benchmark_config["configName"]
        if benchmark_config.get("totalBenchmarkSteps", 1) == 1:
            log_file = root / f"{cfg_name}-optimization.log"
        else:
            log_file = root / f"cfg-{cfg_name}__step-{benchmark_config.get('benchmarkStepIdx', 0):02d}__optimization.log"

        ckpt_path = root / f"step-{benchmark_config.get('benchmarkStepIdx', 0):02d}__ductile.checkpoint"

        # Per-iteration benchmark data saving
        ga_iters_dir = root / BENCHMARK_DATA_DIR / "GA_iters"

        def _save_iteration_csv(gen):
            """Copy the benchmark results CSV for this generation to GA_iters."""
            results_file = _last_results_file[0]
            if not results_file or not os.path.isfile(results_file):
                return
            os.makedirs(ga_iters_dir, exist_ok=True)
            group_name = Path(results_file).parent.parent.name
            csv_suffix = "_CSVWinner" if globalParameters.get("CSVExportWinner") else ""
            iter_name = f"{group_name}{csv_suffix}_iter{gen}.csv"
            shutil.copy(results_file, ga_iters_dir / iter_name)

        # Create GA instance with evaluate callback
        ga = GeneticAlgorithm(
            space,
            mating,
            evaluate=_evaluate,
            survival=survival,
            pop_size=merged_config["pop_size"],
            n_gen=merged_config["n_gen"],
            soo=merged_config["soo"],
            period=merged_config["period"],
            tol=merged_config["tol"],
            div_thr=merged_config["div_thr"],
            seed=merged_config["seed"],
            verbose=merged_config["verbose"],
            log_file=log_file,
            checkpoint_path=ckpt_path,
            weights=merged_config["weights"],
            weight_beta=merged_config["weight_beta"],
            auto_pop_size=merged_config.get("auto_pop_size", True),
            on_generation_end=_save_iteration_csv,
            seeds=_seed_individuals(space.map, seeds) if seeds else None,
        )
        record_timing("python_ductile_setup", (time.perf_counter_ns() - setup_start_ns) / 1e6)

        if ckpt_path.is_file():
            printWarning(f"DuctileBackend: Found existing checkpoint at {ckpt_path}, resuming optimization from checkpoint")
            try:
                ga.load(ckpt_path)
            except Exception as e:
                printWarning(f"DuctileBackend: Failed to load checkpoint: {e}. Starting fresh optimization.")
                
        # Run GA optimization - GA internally calls _evaluate and orchestrates the loop
        gap["last_end"] = time.perf_counter_ns()
        gap["active"] = True
        best, _ = ga.optimize()
        gap["active"] = False
        # Whatever follows the last evaluation (final survival, logging, checkpoint) is also GA work.
        gap["between_ns"] += time.perf_counter_ns() - gap["last_end"]
        record_timing("python_ductile_initial_sampling", gap["sampling_ns"] / 1e6)
        record_timing("python_ductile_ga_between_evaluations", gap["between_ns"] / 1e6)

        verify_start_ns = time.perf_counter_ns()
        verify_evaluate_before_ns = evaluate_ns[0]
        netv_original = globalParameters.get("NumElementsToValidate", 128)
        # The GA's fitness comes from short benchmark bursts. With rerank.top_k > 1, the last evaluation, whose
        # results Tensile picks the winner from, measures that many of the best distinct candidates under
        # rerank.global_parameters (for example longer syncs) instead of the GA's best alone.
        rerank = merged_config.get("rerank") or {}
        top_k = int(rerank.get("top_k") or 0)
        candidates = []
        if top_k > 1:
            candidates = list(best) + [x for x in ga.top(top_k) if x not in best]
            candidates = candidates[:max(top_k, len(best))]
            # Candidates that differ only in runtime arguments share a kernel, which is benchmarked once.
            built = _generate_ga_solutions(problem_type, constant_params, candidates, assembler, debug_config,
                                           isa_info_map)
            candidates = [x for x, solution in zip(candidates, built) if solution is not None]
        overrides = dict(rerank.get("global_parameters") or {}) if candidates else {}
        globals_before = {k: globalParameters[k] for k in overrides if k in globalParameters}
        if candidates:
            print1(f"# DuctileBackend: Re-ranking the {len(candidates)} best candidates with {overrides}")
            best = candidates
        try:
            # Temporarily override validation
            globalParameters["NumElementsToValidate"] = merged_config.get("n_elements_to_validate", 0)
            globalParameters.update(overrides)
            
            # Re-evaluate best solutions
            res = ga.evaluate(best)
            
            # Check for validation failures (-1 indicates failed validation)
            if (res == -1).any():
                if res.ndim == 1:
                    res = res[None, ...]
                
                # Find solutions that passed validation
                keep = (res >= 0).all(axis=0)
                
                if keep.sum() == 0:
                    printExit(f"DuctileBackend:No solutions passed the verification stage")
                elif keep.sum() < len(best):
                    printWarning(f"# DuctileBackend: {keep.sum()}/{len(best)} passed verification")
                    best = [best[i] for i in np.where(keep)[0]]
                    
                    # Re-evaluate filtered set
                    res = ga.evaluate(best)

            # A single objective keeps one kernel for all sizes: the candidate with the best mean relative score.
            scores = np.atleast_2d(res)
            if candidates and merged_config.get("soo") and len(best) > 1 and scores.shape[0] > 1:
                relative = scores / np.maximum(scores.max(axis=1, keepdims=True), 1e-30)
                best = [best[int(np.argmax(relative.mean(axis=0)))]]
                res = ga.evaluate(best)

        finally:
            # Always restore original validation setting
            globalParameters["NumElementsToValidate"] = netv_original
            for k in overrides:
                if k in globals_before:
                    globalParameters[k] = globals_before[k]
                else:
                    globalParameters.pop(k, None)
            # Post-optimization verification, minus the evaluations (timed by their own timers).
            record_timing(
                "python_ductile_verification",
                ((time.perf_counter_ns() - verify_start_ns) - (evaluate_ns[0] - verify_evaluate_before_ns)) / 1e6,
            )

    def supports_solution_pool(self) -> bool:
        """DuctileBackend does not support loading solutions from pool files.
        
        The GA-driven backend requires generating solutions through its own
        optimization loop rather than using pre-computed solution pools.
        
        Returns:
            False - DuctileBackend does not use solution pool files
        """
        return False
        
