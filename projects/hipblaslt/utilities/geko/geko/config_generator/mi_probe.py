# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Load GEKO's generic tuning space and probe one ordinary TensileLite kernel."""

from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

MI = tuple[int, int, int, int, int, int, int, int, int]
Settings = dict[str, Any]

# Prefer low-resource values for axes the grid does not vary, when GEKO allows them.
_LOW_RESOURCE = {
    "MIArchVgpr": False,
    "TransposeLDS": -1,
    "StoreVectorWidth": 1,
    "SourceSwap": False,
    "TailloopInNll": False,
    "UnrollLoopSwapGlobalReadOrder": 0,
    "WaveSeparateGlobalReadA": 0,
    "WaveSeparateGlobalReadB": 0,
    "NumElementsPerBatchStore": 0,
    "ScheduleGROverBarrier": 0,
    "ExtraMiLatencyLeft": -1,
    "StorePriorityOpt": False,
    "StoreSyncOpt": 0,
    "WorkGroupMapping": 0,
    "PrefetchGL2": 0,
    "TDMIterateMode": 0,
    "LDSSegmentInterleave": 0,
    "AdaptiveGemm": 0,
}

# TensileLite's KernelWriterAssembly also uses overflowedResources for non-resource
# codegen refusals (e.g. invalid LSU). Only accept register/occupancy or LDS verdicts.
_RESOURCE_OVERFLOW_CODES = frozenset({1, 2, 4, 6, 8})


class SubtileOnly(Exception):
    """This GEMM uses subtile kernels, which do not consume these lists."""


def _parameter_space(step):
    """Replace the MI group with an independent candidate pool and its tunable axes."""
    fork = {key: list(values) for key, values in step.forkParams.items()}
    groups = []
    has_mi = False
    for group in step.paramGroups:
        if any("MatrixInstruction" in entry for entry in group):
            has_mi = True
            for entry in group:
                if entry.get("UseCustomMainLoopSchedule"):
                    continue
                # WorkGroup and GSU are for the original MI and size. Only these axes carry over.
                for key in ("DepthU", "SourceSwap"):
                    if key in entry:
                        values = fork.setdefault(key, [])
                        if entry[key] not in values:
                            values.append(entry[key])
        else:
            groups.append(group)
    if not has_mi:
        raise ValueError("Generic tuning config has no MatrixInstruction group")
    for group in groups:
        for entry in group:
            for key in entry:
                fork.pop(key, None)
    return fork, groups


class GenericProbe:
    """CPU-only TensileLite context for one architecture, GEMM type, and layout."""

    def __init__(self, arch: str, dtype: str, layout: str, hipblaslt: Path):
        from geko.config_generator.config_generator import mi_design_mx_options, run
        from geko.config_generator.constants import ENV_UPDATABLE_KEYS, library_logic_architecture
        from geko.config_generator.load_input_config import (
            apply_input_config_defaults,
            get_gemm_problem,
            validate_input_config,
        )
        from geko.config_generator.mi_candidates import enumerate_candidate_mis
        from geko.utils import ensure_tensile_importable

        ensure_tensile_importable(hipblaslt)

        dt, dest, compute = dtype.split(":")
        config = dict(
            ARCH=arch, DataType=dt, DestDataType=dest, ComputeDataType=compute,
            TRANSA=layout[0], TRANSB=layout[1], Sizes=[[4096, 4096, 1, 4096]], SIZE_OPTION=0,
            backend="ductile", search_space="generic", ONE_SIZE_PER_CONFIG=True,
            CLUSTER=0, BUILDABLE_MIS=False, StreamK=False,
        )
        # Ambient tuning options must not alter the pool or make generation read its own lists.
        overrides = {key: os.environ.pop(key) for key in ENV_UPDATABLE_KEYS if key in os.environ}
        try:
            validate_input_config(config)
            apply_input_config_defaults(config)
            get_gemm_problem(config)
            gemm, = config["GemmProblems"]
            if mi_design_mx_options({**config, "GemmProblem": gemm})[1]:
                raise SubtileOnly(f"{gemm.name} on {arch} uses subtile kernels")
            self.arch = library_logic_architecture(config["ARCH"])
            self.gemm_name = gemm.name
            with TemporaryDirectory(prefix="geko_mi_probe_") as directory:
                run(config, hipblaslt, directory, write_shell_scripts=False)
                path, = Path(directory).glob(f"{gemm.name}_*.yaml")
                self._load_tensile(path)
        finally:
            os.environ.update(overrides)
        self.mis = enumerate_candidate_mis(config["ARCH"], gemm.gemm_type.data_type, "generic")

    def _load_tensile(self, path: Path) -> None:
        from tensilelite import LibraryIO
        from tensilelite.BenchmarkStructs import BenchmarkProcess
        from tensilelite.Common import makeDebugConfig
        from tensilelite.Common.Architectures import baseArchName, gfxToIsa, steppingArchOf
        from tensilelite.Common.Capabilities import applyArchCapOverrides, makeIsaInfoMap
        from tensilelite.Common.Constants import coVersionMap
        from tensilelite.Common.GlobalParameters import (
            assignGlobalParameters,
            globalParameters,
            restoreDefaultGlobalParameters,
        )
        from tensilelite.KernelWriterAssembly import KernelWriterAssembly
        from tensilelite.SolutionStructs.Solution import Solution
        from tensilelite.SolutionStructs.Validators.MatrixInstruction import (
            matrixInstructionToMIParameters,
            validateMIParameters,
        )
        from tensilelite.Toolchain.Assembly import makeAssemblyToolchain
        from tensilelite.Toolchain.Validators import ToolchainDefaults, validateToolchain

        self.isa = gfxToIsa(self.arch)
        restoreDefaultGlobalParameters()
        globalParameters.update(CpuOnly=True, CodeObjectVersion=coVersionMap["4"])
        cxx, bundler = validateToolchain(ToolchainDefaults.CXX_COMPILER, ToolchainDefaults.OFFLOAD_BUNDLER)
        self.assembler = makeAssemblyToolchain(cxx, bundler, "4", debug=False).assembler
        self.isa_info = makeIsaInfoMap([self.isa], cxx)
        applyArchCapOverrides(self.isa_info, [self.arch])
        if not self.isa_info[self.isa].asmCaps["SupportedISA"]:
            raise RuntimeError(f"{cxx} does not support {self.arch}; cannot probe buildable MIs")

        raw = LibraryIO.read(str(path))
        gp = {**raw.get("GlobalParameters", {}), "CpuOnly": True, "PrintSolutionRejectionReason": False}
        assignGlobalParameters(gp, self.isa_info)
        # A stepping shares the base ISA; the writer also needs its concrete name, as in run.py.
        globalParameters["StinkyTofuArchName"] = baseArchName(self.arch) if steppingArchOf(self.arch) else ""
        self.debug = makeDebugConfig(gp)

        problem, phases = raw["BenchmarkProblems"][0]
        benchmark = BenchmarkProcess(problem, phases, False, keyPathPrefix="BenchmarkProblems[0][1]",
                                     srcFile=str(path), gfxName=self.arch)
        self.problem = benchmark.problemType
        step = benchmark[0]
        self.fork, self.groups = _parameter_space(step)
        self.constant = {key: value for key, value in step.constantParams.items() if key not in self.fork}
        wave = self.fork.get("WavefrontSize", [self.constant.get("WavefrontSize", -1)])[0]
        if wave == -1:
            wave = 32 if self.isa_info[self.isa].archCaps["HasWave32"] else 64
        self.wavefront = int(wave)
        self.depths = sorted(d for d in self.fork.get("DepthU", ()) if isinstance(d, int))
        self.operand_bytes = tuple(self.problem[f"DataType{ab}"].numBytes() for ab in "AB")
        self.base = {
            key: _LOW_RESOURCE[key] if key in _LOW_RESOURCE and _LOW_RESOURCE[key] in values else values[0]
            for key, values in self.fork.items()
        }
        self.domains = self.fork.copy()  # Group-owned keys are disjoint from the fork keys.
        for group in self.groups:
            for entry in group:
                for key, value in entry.items():
                    values = self.domains.setdefault(key, [])
                    if value not in values:
                        values.append(value)

        self._convert_mi = matrixInstructionToMIParameters
        self._validate_mi = validateMIParameters
        self._solution_type = Solution
        self._writer_type = KernelWriterAssembly

    def project(self, controls: Settings) -> Settings | None:
        """Apply grid controls without breaking GEKO's correlated parameter groups."""
        if any(key in self.domains and value not in self.domains[key] for key, value in controls.items()):
            return None
        setting = self.base.copy()
        setting.update((key, value) for key, value in controls.items() if key in self.fork)
        for group in self.groups:
            entry = next((e for e in group if all(controls.get(k, v) == v for k, v in e.items())), None)
            if entry is None:
                return None
            setting.update(entry)
        return setting

    def geometry(self, mi: MI, lsu: int, swap: bool) -> Settings | None:
        geom = self._convert_mi(list(mi), self.isa, self.wavefront, self.problem, [1, 1, lsu], self.isa_info, swap)
        try:
            valid = self._validate_mi(
                {**self.constant, **geom, "ProblemType": self.problem, "SourceSwap": swap}, self.isa_info, False,
            )
        except AssertionError:  # validateMIParameters can refuse a geometry by assertion.
            return None
        return geom if valid else None

    def make_solution(self, geom: Settings, setting: Settings) -> tuple[Any | None, bool]:
        """Return the solution, or a refusal with native LDS-over-cap evidence if available."""
        config = {**self.constant, **setting, **geom, "ProblemType": self.problem}
        try:
            sol = self._solution_type(config, self.debug.splitGSU, False, False, self.assembler, self.isa_info)
        except (AssertionError, RuntimeError, ValueError):
            return None, False
        if sol["Valid"]:
            return sol, False
        lds = sol.get("LdsNumBytes")
        return None, lds is not None and 0 < sol.get("MaxLDS", 0) < lds

    def build_full(self, sol: Any) -> bool | None:
        """True: source generated; False: native resource verdict; None: other refusal."""
        writer = self._writer_type(self.assembler, self.debug)
        try:
            error, _ = writer.getSourceFileString(sol)
        except (AssertionError, RuntimeError, ValueError):
            return None
        if error == 0:
            return True
        return False if writer.states.overflowedResources in _RESOURCE_OVERFLOW_CODES else None
