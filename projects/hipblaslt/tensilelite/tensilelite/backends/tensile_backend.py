# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""
TensileBackend: Exhaustive fork parameter enumeration strategy.

This backend generates all possible fork parameter permutations upfront and
benchmarks all of them. It's the original Tensile strategy for solution generation.
"""

from ..BenchmarkStructs import constructForkPermutations

from ..Common.TimingInstrumentation import timing_context
from ..Common import print1

from .base import OptimizationBackend


class TensileBackend(OptimizationBackend):
    """Backend for exhaustive fork parameter enumeration.

    Generates all possible permutations of fork parameters upfront, then
    benchmarks all of them before returning results.
    """

    def run(self, backend_config, benchmark_config, benchmark_runner, cacheValid=False, buildOnly=False):
        """Derive the exhaustive candidate set for one benchmark step and call benchmark_runner.

        benchmark_config supplies the step's fork and custom-kernel parameters, problem
        type, assembler, debug settings, ISA capabilities and solution-pool index.
        backend_config is accepted for compatibility with OptimizationBackend.run.

        A matching solution-pool entry takes precedence over cacheValid. On a cache
        hit the runner receives None for solutions and isCached=True. Otherwise it
        receives the derived solutions. Forward buildOnly so the runner can skip
        benchmarking. This backend ignores the runner's result and returns None.
        """
        from ..BenchmarkBuild import runBuildStages
        from ..BenchmarkProblems import _poolSize

        stages, isCached = self.planSolutions(benchmark_config, cacheValid)
        solutions = runBuildStages([stages], _poolSize())[0].result()
        benchmark_runner(solutions, isCached=isCached, buildOnly=buildOnly)

    def planSolutions(self, benchmark_config, cacheValid):
        """Return (workflow, isCached) so several steps can share the derivation phase.

        The workflow returns solutions from the matching logic files, or from the
        step's fork permutations and custom kernels. A valid cache entry with no
        matching pool files yields no work and returns None for solutions.
        """
        # Validate required config
        required_keys = [
            "forkParametersEnabled",
            "problemType",
            "assembler",
            "debugConfig",
            "isaInfoMap",
            "benchmarkStep",
            "solutionPoolIndex"
        ]
        for key in required_keys:
            if key not in benchmark_config:
                raise ValueError(f"BenchmarkProblems: Missing required backend config key: {key}")

        # Extract configuration
        forkParametersEnabled = benchmark_config["forkParametersEnabled"]
        problemType = benchmark_config["problemType"]
        assembler = benchmark_config["assembler"]
        debugConfig = benchmark_config["debugConfig"]
        isaInfoMap = benchmark_config["isaInfoMap"]
        benchmarkStep = benchmark_config["benchmarkStep"]
        solutionPoolIndex = benchmark_config["solutionPoolIndex"] or {}

        # The backend describes what this step can compute before it needs a benchmark.
        # The coordinator batches that phase across independent groups.
        from ..BenchmarkProblems import _candidateSolutionStages, _poolSolutionStages

        poolEntries = solutionPoolIndex.get(str(problemType))
        isCached = cacheValid and poolEntries is None

        def solutions():
            if isCached:
                return None
            if poolEntries is not None:
                candidates = yield from _poolSolutionStages(poolEntries, assembler, debugConfig, isaInfoMap)
                print1("# Total {} solutions from {} pool file(s)".format(len(candidates), len(poolEntries)))
                print1("# Actual Solutions: {} / {} after SolutionStructs\n".format(len(candidates), len(candidates)))
                return candidates
            with timing_context("python_solution_generation"):
                with timing_context("python_solgen_fork_permutations"):
                    permutations = (constructForkPermutations(benchmarkStep.forkParams, benchmarkStep.paramGroups)
                                    if forkParametersEnabled else [])
            candidates = yield from _candidateSolutionStages(
                problemType, benchmarkStep.constantParams, permutations, assembler, debugConfig, isaInfoMap,
                benchmarkStep.customKernels, benchmarkStep.internalSupportParams, not benchmarkStep.customKernelWildcard)
            numCustom = sum(1 for s in candidates if getattr(s, "get", lambda *_: "")("CustomKernelName"))
            maxPossible = len(permutations) + numCustom
            print1("# Actual Solutions: {} / {} after SolutionStructs\n".format(len(candidates), maxPossible))
            return candidates

        return solutions(), isCached

    def supports_solution_pool(self) -> bool:
        """TensileBackend supports loading solutions from pool files.

        Returns:
            True - TensileBackend can use solution pool files
        """
        return True

    def uses_benchmark_results(self) -> bool:
        """TensileBackend benchmarks all solutions of a step once and ignores the results.

        Returns:
            False - its steps can be prepared first and built together
        """
        return False
