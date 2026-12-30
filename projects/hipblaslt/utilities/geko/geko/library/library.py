# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from __future__ import annotations

"""
Library module.

This module provides classes for managing library data loaded from
YAML library logic files. It supports creation, modification,
benchmark input generation, and serialization of individual libraries and
collections of libraries.

Classes:
    Library
        Represents a single library with architecture, problem, solutions,
        sizes, indexing order, performance metric and type.
        Provides methods for adding epilogues, generating benchmark inputs,
        and dumping to YAML.

    LibraryCollection
        A container for multiple Library instances. Supports iteration,
        indexing, appending libraries, and forwarding operations like
        'add_epilogues', 'create_bench_input', 'trim' and 'dump' to all
        contained libraries.

Usage example:
    >>> from library import Library, LibraryCollection, operations
    >>> lib = operations.load_library(path/to/gfx950_Cijk_Alik_Bljk_BBS_BH_UserArgs.yaml)
    >>> collection = LibraryCollection([lib])
    >>> collection.append(another_lib)
    >>> collection.add_epilogues()
    >>> collection.dump()
"""

import yaml
import copy
import math
import logging
import re

from pathlib import Path
from typing import Callable, Hashable, List, Tuple, Iterator

from geko import bench
from geko.constants import INDEX_TYPE_MAP, MX_SCALE_DATATYPE_ENUM, MX_SCALING_FORMAT_BLK32X32
from geko.config_generator.constants import mx_scale_code
from geko.concurrency import parallel_for

__all__ = ["Library", "LibraryCollection"]

BIAS_MAP = {0: "S", 4: "H", 6: "I", 7: "B"}
SAB_MAP = {"Scalar": "SAB", "Vector": "SABV"}
# TensileLite DataType code -> name character, for the activation compute type tag
# (HA<char>). Int8 (8) accumulates in int32, so it is tagged "I" like int32 (6).
ACTIVATION_TYPE_CHAR = {0: "S", 1: "D", 4: "H", 6: "I", 7: "B", 8: "I"}
SUPPORTED_INITIALIZATIONS = ("trig_float", "rand_int", "hpl")

logger = logging.getLogger("GEKO")

def _reorder_dict_solution(state: dict) -> dict:
    """Match LibraryIO.reorderSolutionDictForDictMerge without importing TensileLite.

    Return a new mapping with naming keys first and other keys alphabetical,
    including InternalSupportParams. Preserve every field and value.

    Args:
        state: One dict-format solution entry.

    Returns:
        New mapping with reordered keys (does not mutate *state*).

    Raises:
        None.
    """
    out = dict(sorted(state.items()))
    if isinstance(out.get("InternalSupportParams"), dict):
        out["InternalSupportParams"] = dict(sorted(out["InternalSupportParams"].items()))
    lead = ("SolutionIndex", "SolutionUID", "KernelNameMin", "SolutionNameMin")
    names = {key: out.pop(key) for key in lead if key in out}
    return {**names, **out}


try:
    DEFAULT_YAML_DUMPER = yaml.CSafeDumper
except (ModuleNotFoundError, AttributeError):
    DEFAULT_YAML_DUMPER = yaml.SafeDumper


class Library:
    """Represents a single Library loaded from a data structure.

    The Library supports both legacy list-format and dict-format logic payloads.
    It provides access to architecture, problem description, solutions, sizes,
    and type, with validation on setters to maintain data integrity.
    """

    def __init__(self, data: List | dict, name: str):
        """Initialize a Library instance with validated data.

        Args:
            data (List | dict): Library logic payload in one of two formats.
                Legacy list format must have at least 9 elements with required
                positions:
                    - data[2]: architecture
                    - data[4]: problem
                    - data[5]: solutions (non-empty list)
                    - data[6]: indexing order
                    - data[7]: sizes
                    - data[10]: performance metric
                    - data[11]: type
                Dict format must contain required keys:
                    - ArchitectureName
                    - ProblemType
                    - DefaultSolution
                    - Solutions (non-empty list)
                    - ExactLogic (sizes)
                    - LibraryType
            name (str): The filename of the library. Must be a non-empty string.

        Raises:
            ValueError: If 'data' is neither list nor dict, is missing required
                        fields for its format, or contains empty solutions.
            ValueError: If 'name' is not a non-empty string.
        """
        if isinstance(data, list):
            self.format = "list"
            if len(data) < 9:
                raise ValueError(f"Library data must have at least 9 elements, got {len(data)}")
            if data[5] is None or len(data[5]) == 0:
                raise ValueError(f"Library logic does not have any Solutions")
        elif isinstance(data, dict):
            self.format = "dict"
            required_keys = ["ArchitectureName", "ProblemType", "DefaultSolution", "Solutions", "LibraryType"]
            for key in required_keys:
                if key not in data:
                    raise ValueError(f"Library data must contain key '{key}'")
            if data["Solutions"] is None or len(data["Solutions"]) == 0:
                raise ValueError(f"Library logic does not have any Solutions")
        else:
            raise ValueError(f"Library logic must be of type 'list' or 'dict', got {type(data)}")
        
        if not isinstance(name, str) or len(name) == 0:
            raise ValueError(f"'name' must be of type 'str' and non-empty")
        
        self.data = data
        self.name = name

    def _get(self, idx: int, dict_key: str):
        if self.format == "dict":
            return self.data.get(dict_key)
        if len(self.data) <= idx:
            return None
        return self.data[idx]

    def _set(self, idx: int, dict_key: str, value) -> None:
        if self.format == "dict":
            self.data[dict_key] = value
        else:
            if len(self.data) <= idx:
                self.data.extend([None] * (idx - len(self.data) + 1))
            self.data[idx] = value

    @property
    def arch(self) -> str:
        """Get the architecture of the library.

        Returns:
            str: Target GPU architecture (e.g., "gfx950", "gfx942").
        """
        if self.format == "dict":
            return self.data.get("ArchitectureName")
        if isinstance(self.data[2], dict):
            return self.data[2].get("Architecture")
        return self.data[2]

    @property
    def schedule(self) -> str:
        """Get the ``--architecture`` value TensileCreateLibrary needs for this library.

        TensileCreateLibrary selects logic files by their architecture, so that is
        the value. ScheduleName can hold a codename instead (gfx942:
        "aquavanjaram"), which ``--architecture`` rejects.

        Returns:
            str: The library's architecture, e.g. "gfx950" or "gfx1250-strict".

        Raises:
            ValueError: For gfx1250 A0 logic in the retired convention
                (ScheduleName "gfx1250v0" over architecture "gfx1250"), which
                TensileCreateLibrary would build into the gfx1250 (B0) library.
        """
        arch = self.arch
        if self._get(1, "ScheduleName") == "gfx1250v0":
            raise ValueError(
                f"Library '{self.name}' is gfx1250 A0 logic in the retired gfx1250v0 convention "
                f"(ScheduleName gfx1250v0, architecture {arch}). Set ScheduleName and "
                "ArchitectureName to gfx1250-strict; as written it would be built into the "
                "gfx1250 library."
            )
        return arch

    @property
    def problem(self) -> dict:
        """Get the problem description of the library.

        Returns:
            dict: Problem specification including GEMM parameters and configuration.
        """
        return self._get(4, "ProblemType")

    @property
    def solutions(self) -> List[dict]:
        """Get the list of solutions in the library.

        Returns:
            List[dict]: List of solution dictionaries with kernel configurations.
        """
        return self._get(5, "Solutions")

    @solutions.setter
    def solutions(self, val: List) -> None:
        """Set the solutions list.

        Args:
            val (List): New solutions list.

        Raises:
            TypeError: If 'val' is not a list.
        """
        if not isinstance(val, list):
            raise TypeError("Must be a list")
        self._set(5, "Solutions", val)

    @property
    def order(self) -> List[int]:
        """Get the indexing order.

        Returns:
            List: List of integers containing the indexing order.
        """
        return self._get(6, "IndexOrder")

    @order.setter
    def order(self, val: List[int]) -> None:
        """Set the indexing order list.

        Args:
            val (List[int]): New indexing order list.

        Raises:
            TypeError: If 'val' is not a list.
        """
        if not isinstance(val, list):
            raise TypeError("Must be a list")
        self._set(6, "IndexOrder", val)

    @property
    def sizes(self) -> List:
        """Get the list of problem sizes in the library.

        Returns:
            List: List of tuples containing size specifications and performance data.
        """
        return self._get(7, "ExactLogic")

    @sizes.setter
    def sizes(self, val: List) -> None:
        """Set the sizes list.

        Args:
            val (List): New sizes list.

        Raises:
            TypeError: If 'val' is not a list.
        """
        if not isinstance(val, list):
            raise TypeError("Must be a list")
        self._set(7, "ExactLogic", val)

    @property
    def metric(self) -> str:
        """Get the library performance metric identifier.

        Returns:
            str: Library performance  specification.
        """
        return self._get(10, "PerfMetric")

    @metric.setter
    def metric(self, val: str) -> None:
        """Set the performance metric of the library.

        Args:
            val (str): New performance metric.

        Raises:
            TypeError: If 'val' is not a string.
        """
        if not isinstance(val, str):
            raise TypeError("Must be a string")
        self._set(10, "PerfMetric", val)

    @property
    def type(self) -> str:
        """Get the library type identifier.

        Returns:
            str: Library type specification.
        """
        return self._get(11, "LibraryType")

    @type.setter
    def type(self, val: str) -> None:
        """Set the type of the library.

        Args:
            val (str): New type.

        Raises:
            TypeError: If 'val' is not a string.
        """
        if not isinstance(val, str):
            raise TypeError("Must be a string")
        self._set(11, "LibraryType", val)
    
    @property
    def default_solution(self) -> str:
        """Get the library default solution.

        Returns:
            dict: Library default solution.
        """
        return self._get(12, "DefaultSolution")

    @default_solution.setter
    def default_solution(self, val: dict) -> None:
        """Set the default solution of the library.

        Args:
            val (dict): New default solution.

        Raises:
            TypeError: If 'val' is not a dict.
        """
        if not isinstance(val, dict):
            raise TypeError("Must be a dict")
        self._set(12, "DefaultSolution", val)

    def add_epilogues(self) -> None:
        """Add epilogue support (bias, activation, scaling) to a library.

        Modifies the library to support activation functions, bias vectors,
        and scaling operations by updating solution names and library metadata.

        Note:
            Assumes no epilogues were previously added. Updates all solution
            names with appropriate suffixes and sets library flags.
        """
        _NO_EPILOGUE_DTYPES = (1, 2, 3)  # f64_r, f32_c, f64_c
        if self.problem.get("DataType") in _NO_EPILOGUE_DTYPES:
            return

        # This assumes no epilogues were added before, otherwise this may create inconsistencies

        epilogue_keys = ("Activation", "ActivationType", "UseBias", "BiasDataTypeList", "UseScaleAlphaVec", "UseScaleAB")
        before = {key: copy.deepcopy(self.problem.get(key)) for key in epilogue_keys}

        self.problem["Activation"] = True
        self.problem["ActivationType"] = "hipblaslt_all"

        # If DestDataType is f8/b8 use [0, 4, 7]. Int8 (DataType == 8) is a
        # special case: Bias is only supported when ComputeDataType is Float
        # (code 0); with int32 compute (MFMA accumulation) there is no
        # bias-capable kernel variant at all, so Bias is fully disabled,
        # including for the bare-int8 variant where ComputeDataType is
        # omitted (defaults to DataType == Int8, i.e. not Float).
        if self.problem["DataType"] == 8:  # Int8
            compute_type = self.problem.get("ComputeDataType", self.problem["DataType"])
            i8_bias_supported = compute_type == 0
            self.problem["UseBias"] = 1 if i8_bias_supported else 0
            bias_list = [0] if i8_bias_supported else []
        else:
            self.problem["UseBias"] = 1
            bias_list = [0, 4, 7] if self.problem["DestDataType"] > 10 else [0, self.problem["DestDataType"]]
        self.problem["BiasDataTypeList"] = sorted(set(bias_list))
        self.problem["UseScaleAlphaVec"] = 1

        # If f8/b8
        if self.problem["DataType"] > 10 or self.problem["DestDataType"] > 10:
            self.problem["UseScaleAB"] = "Scalar"

        sab = SAB_MAP.get(self.problem["UseScaleAB"], None)
        bias_segment = ""
        if self.problem["BiasDataTypeList"]:
            btype = "".join([BIAS_MAP[bt] for bt in self.problem["BiasDataTypeList"]])
            bias_segment = f"_Bias{btype}"

        # TensileLite names the activation as HA + the ActivationComputeDataType
        # character (which defaults to ComputeDataType): HAS for float compute,
        # HAI for int32 compute (e.g. I8II_BH_HAI_SAV_UserArgs).
        act_type = self.problem.get(
            "ActivationComputeDataType",
            self.problem.get("ComputeDataType", self.problem["DataType"]),
        )
        act_char = ACTIVATION_TYPE_CHAR.get(act_type, "S")
        epilogue_suffix = f"{bias_segment}_HA{act_char}{('_' + sab) if sab is not None else ''}_SAV_UserArgs"

        def update_epilogue_string(s: str, suffix: str) -> str:
            if "_UserArgs" not in s:
                return s
            left, right = s.split("_UserArgs", 1)
            pattern = r'_(?:Bias[SBHI]*|HA_?[SIH](?![A-Za-z])|SABV?|SAV)'
            left = re.sub(pattern, '', left)
            s = left + "_UserArgs" + right
            return s.replace("_UserArgs", suffix)

        # If the epilogues changed the ProblemType a generated stamp's name is stale; blank it
        # (TensileLite requires the key) and let TensileCreateLibrary re-create the stamp.
        problem_changed = any(self.problem.get(key) != before[key] for key in epilogue_keys)

        for sol in self.solutions:
            sol["ActivationFuncCall"] = False
            for key in ["BaseName", "KernelNameMin", "SolutionNameMin"]:
                if key in sol:
                    if epilogue_suffix not in sol[key]:
                        sol[key] = update_epilogue_string(sol[key], epilogue_suffix)
                    sol[key] = sol[key].replace("_AFC1_", "_AFC0_")
            ck = sol.get("CustomKernel")
            if isinstance(ck, dict) and ck.get("generated", False) and ck.get("name"):
                if problem_changed:
                    ck["name"] = ""
                else:
                    ck["name"] = ck["name"].replace("_AFC1_", "_AFC0_")

        if epilogue_suffix not in self.name:
            self.name = update_epilogue_string(self.name, epilogue_suffix)

    def create_bench_input(
        self,
        output_dir: str | Path,
        verify: bool = False,
        duration: float = 0.5,
        iters: int = 100,
        cold_iters: int = 100,
        rotating: int = 512,
        beta: bool = False,
        flush: bool = False,
        print_kernel_info: bool = True,
        initialization: str = "trig_float",
        adaptive: bool = True,
    ) -> Tuple[str, str | None]:
        """Generate hipBLASLt benchmark input files for the library.

        Args:
            output_dir (str | Path): Directory to store benchmark files.
            verify (bool, optional): Whether to generate a verification file.
                Defaults to False.
            duration (float, optional): Target benchmark duration in seconds. With
                adaptive timing this is the measurement time.
                Defaults to 0.5.
            iters (int, optional): Number of benchmark iterations.
                Defaults to 100.
            cold_iters (int, optional): Number of warm-up iterations.
                Defaults to 20.
            rotating (int, optional): Memory rotation parameter.
                Defaults to 512.
            beta (bool, optional): Whether to use non-zero beta values.
                Defaults to False.
            flush (bool, optional): Whether to flush GPU caches.
                Defaults to False.
            print_kernel_info (bool, optional): Whether to print solution information.
                Defaults to True.
            initialization (str, optional): Initialization method (trig_float, rand_int, hpl).
                Defaults to "trig_float".
            adaptive (bool, optional): Whether the benchmark file uses adaptive
                timing (see bench.log.update). The verification file never does.
                Defaults to True.

        Returns:
            Tuple[str, str | None]: Paths to benchmark and verification files
                (verification file is None if 'verify=False').

        Raises:
            ValueError: If 'initialization' is not supported.
        """
        if initialization not in SUPPORTED_INITIALIZATIONS:
            raise ValueError(f"Must be on of {SUPPORTED_INITIALIZATIONS}")

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        ccA = self.problem.get("ComplexConjugateA", False)
        ccB = self.problem.get("ComplexConjugateB", False)
        transA = "C" if (self.problem["TransposeA"] and ccA) else ("T" if self.problem["TransposeA"] else "N")
        transB = "C" if (self.problem["TransposeB"] and ccB) else ("T" if self.problem["TransposeB"] else "N")

        if initialization != "rand_int" and INDEX_TYPE_MAP[self.problem["DataType"]] == "i8_r":
            logger.warning(f"Initialization {initialization} is not allowed for int8 datatype. Changing to rand_int")
            initialization = "rand_int"


        common = dict(
            function="matmul",
            transA=transA,
            transB=transB,
            a_type=INDEX_TYPE_MAP[self.problem["DataType"]],
            b_type=INDEX_TYPE_MAP[self.problem["DataType"]],
            c_type=INDEX_TYPE_MAP[self.problem["DestDataType"]],
            d_type=INDEX_TYPE_MAP[self.problem["DestDataType"]],
            initialization=initialization,
            alpha=1.0,
        )

        if "ComputeDataType" in self.problem:
            compute_type = INDEX_TYPE_MAP[self.problem["ComputeDataType"]]

            _COMPLEX_TO_REAL_COMPUTE = {"f32_c": "f32_r", "f64_c": "f64_r"}
            compute_type = _COMPLEX_TO_REAL_COMPUTE.get(compute_type, compute_type)

            common["scale_type"] = compute_type

            if "F32XdlMathOp" in self.problem and self.problem["F32XdlMathOp"] == 10:  # TF32
                compute_type = "x" + compute_type

            if INDEX_TYPE_MAP[self.problem["DataType"]] == "f8b8":
                common["a_type"] = "f8_r"
                common["b_type"] = "bf8_r"
            elif INDEX_TYPE_MAP[self.problem["DataType"]] == "b8f8":
                common["a_type"] = "bf8_r"
                common["b_type"] = "f8_r"

            common["compute_type"] = "c_" + compute_type
        else:
            if common["a_type"] == "f16_r" and self.problem["HighPrecisionAccumulate"]:
                common["compute_type"] = "c_f32_r"
            elif common["a_type"] == "i8_r": 
                common["compute_type"] = "i32_r"
            else:
                common["compute_type"] = common["a_type"]

        if "F32XdlMathOp" in self.problem and self.problem["F32XdlMathOp"] == 9:  # TF32
            common["math_mode"] = 1
        
        # A block-scaled problem must declare its scaling format or the client
        # matches an unscaled kernel instead: fp4 finds none, fp8 finds the
        # wrong one. The format encodes block size and scale type together.
        # Unscaled problems carry MXBlock 0, so test the value, not the key.
        for operand in ("A", "B"):
            block = self.problem.get(f"MXBlock{operand}")
            if not block:
                continue
            scale_enum = self.problem.get(f"DataTypeMXS{operand}", 22)
            if scale_enum not in MX_SCALE_DATATYPE_ENUM:
                raise ValueError(f"Unsupported MX scale DataType {scale_enum} for operand {operand}")
            common[f"scale{operand}"] = mx_scale_code(self.arch, (block, MX_SCALE_DATATYPE_ENUM[scale_enum]))
        # TL stores the 32x32 A scale as MXBlockFreeA 32; the client needs its own scale mode for it.
        if self.problem.get("MXBlockFreeA", 1) == 32:
            common["scaleA"] = MX_SCALING_FORMAT_BLK32X32

        # The bench has to pre-shuffle the operand the library's kernels expect pre-shuffled.
        for operand in ("A", "B"):
            if self.problem.get(f"SwizzleTensor{operand}"):
                common[f"swizzle_{operand.lower()}"] = 1

        gemms = []
        latency = []
        for size in self.sizes:
            dims, (_, gflops) = size
            gemm = copy.deepcopy(common)
            gemm.update({"batch_count": dims[2], "M": dims[0], "N": dims[1], "K": dims[3]})
            if len(dims) >= 8:
                gemm.update({"ldc": dims[4], "ldd": dims[5], "lda": dims[6], "ldb": dims[7]})
            gemms.append(gemm)
            latency.append(0 if gflops <= 0 else (2 * math.prod(dims[:4])) / gflops / 1000)  # us

        gemms = bench.log.update(
            gemms,
            latency,
            duration=duration,
            iters=iters,
            cold_iters=cold_iters,
            rotating=rotating,
            beta=beta,
            flush=flush,
            aux=False,
            print_kernel_info=print_kernel_info,
            adaptive=adaptive,
        )[0]

        bench_file = output_dir / (Path(self.name).stem + "_bench.yaml")
        bench.log.dump(gemms, bench_file)

        if not verify:
            return str(bench_file), None

        for gemm in gemms:
            gemm.update({"norm_check": 1, "norm_check_assert": 0, "allclose_check": 1, "iters": 1, "cold_iters": 0})
            if "flush" in gemm:
                del gemm["flush"]
            if "rotating" in gemm:
                del gemm["rotating"]
            for key in bench.log.ADAPTIVE_ROW_KEYS:
                gemm.pop(key, None)

        verif_file = str(bench_file).replace("_bench.yaml", "_verify.yaml")
        bench.log.dump(gemms, verif_file)

        return str(bench_file), str(verif_file)

    def _solution_keyer(self) -> Callable[[dict], Hashable]:
        """Build the function that fingerprints a solution for deduplication.

        Two solutions with the same key are the same solution. When TensileLite is
        importable the key is ``SolutionNameMin``, recomputed exactly as
        ``TensileMergeLibrary`` does (``sanitizeSolutions`` + ``reNameSolutions``),
        so geko and TensileMergeLibrary agree on what a duplicate is. Otherwise the
        key is the sorted ``(param, value)`` pairs of the solution with the library
        defaults filled in and the bookkeeping fields dropped.

        Returns:
            Callable[[dict], Hashable]: Maps a solution dict to a hashable key.
        """
        defaults = self.default_solution or {}

        def sanitize(sol: dict) -> dict:
            sol = dict(sol)
            if sol.get("StaggerU") == 0:
                sol["StaggerUMapping"] = 0
                sol["StaggerUStride"] = 0
                sol["_staggerStrideShift"] = 0
            return sol

        try:
            from tensilelite.Common.GlobalParameters import defaultSolution
            from tensilelite.ExecutionPolicy import normalize_execution_policy_with_defaults
            from tensilelite.SolutionStructs.Naming import getSolutionNameMin
        except ImportError:
            logger.warning(
                f"{self.name} | TensileLite is not importable, deduplicating solutions by their parameters "
                "instead of SolutionNameMin"
            )
            skip = frozenset({"SolutionIndex", "SolutionUID", "SolutionNameMin", "KernelNameMin", "BaseName"})
            return lambda sol: tuple(
                sorted((k, str(v)) for k, v in {**defaults, **sanitize(sol)}.items() if k not in skip)
            )

        problem = self.problem

        def tensile_key(sol: dict) -> str:
            sol = normalize_execution_policy_with_defaults(sanitize(sol), defaults)
            for param, value in defaultSolution.items():
                sol.setdefault(param, value)
            sol["ProblemType"] = problem
            return getSolutionNameMin(sol, splitGSU=False)

        return tensile_key

    def trim(self) -> None:
        """Remove duplicate solutions for the same problem size, keeping the best performing one.

        For each unique problem size, if multiple solutions exist, only the solution
        with the highest GFLOPS performance is retained. Also removes unused solutions
        that are not referenced by any size and merges solutions that are the same
        (same ``SolutionNameMin`` as ``TensileMergeLibrary`` when TensileLite is
        importable, same parameters otherwise), remapping their sizes to the first
        copy. Solution indices are renumbered to be contiguous.

        If the library has no sizes (``None``), only the solutions are deduplicated.

        Side effects:
            Modifies 'self.sizes' and 'self.solutions' in place.
        """
        no_sizes = self.sizes is None

        # Step 1 — Remove duplicate sizes (keep best performer per size).
        if not no_sizes:
            size_map = {
                tuple(size[0]): [sidx for sidx, sz in enumerate(self.sizes) if sz[0] == size[0]] for size in self.sizes
            }
            keep = set()
            for size, indices in size_map.items():
                if len(indices) == 1:
                    keep.add(indices[0])
                    continue
                keep_idx = max(indices, key=lambda sidx: self.sizes[sidx][1][1])
                keep.add(keep_idx)
                perf = self.sizes[keep_idx][1][1]
                logger.info(
                    f"{self.name} | {len(indices)} solutions found for {size}, keeping solution with highest performance: {perf}"
                )
            self.sizes = [self.sizes[keep_idx] for keep_idx in keep]

        # Step 2 — Trim unused solutions and invalid sizes, and merge duplicate solutions.
        # Done after step 1 so only solutions that are actually used get fingerprinted.
        sizes_by_sol: dict[int, list] = {}
        for size in self.sizes or []:
            sizes_by_sol.setdefault(size[1][0], []).append(size)

        solution_key = self._solution_keyer()
        seen: dict[Hashable, int] = {}
        new_sols = []
        new_sizes_by_sol: list[list] = []
        n_unused = n_duplicates = 0
        for i, sol in enumerate(self.solutions):
            sizes = sizes_by_sol.get(i)
            if not sizes and not no_sizes:
                n_unused += 1
                continue
            key = solution_key(sol)
            kidx = seen.get(key)
            if kidx is None:
                kidx = seen[key] = len(new_sols)
                sol = copy.deepcopy(sol)
                sol["SolutionIndex"] = kidx
                new_sols.append(sol)
                new_sizes_by_sol.append([])
            else:
                n_duplicates += 1
            for size in sizes or []:
                size = copy.deepcopy(size)
                size[1][0] = kidx
                new_sizes_by_sol[kidx].append(size)
        new_sizes = [size for group in new_sizes_by_sol for size in group]

        if not no_sizes and len(new_sizes) < len(self.sizes):
            logger.info(
                f"{self.name} | Removed {len(self.sizes) - len(new_sizes)} sizes that point to non-existing solutions"
            )
        if n_unused:
            logger.info(f"{self.name} | Removed {n_unused} unused solutions")
        if n_duplicates:
            logger.info(f"{self.name} | Merged {n_duplicates} duplicate solutions")

        self.solutions = new_sols
        if not no_sizes:
            self.sizes = new_sizes

    def dump(self, output_dir, name: str | None = None) -> None:
        """Write library data, ordering dict-format keys without changing this library.

        Args:
            output_dir (str | Path): Directory to store the YAML file.
            name (str | None, optional): File name. Defaults to the library's 'name'.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        name = name or self.name
        data = self.data
        if self.format == "dict":
            data = {
                **self.data,
                "Solutions": [_reorder_dict_solution(solution) for solution in self.solutions],
            }

        with open(output_dir / name, "w") as f:
            yaml.dump(data, f, default_flow_style=None, Dumper=DEFAULT_YAML_DUMPER, sort_keys=False)


class LibraryCollection:
    """A collection of Library objects.

    Provides iteration, indexing, length checking, and bulk operations
    like adding epilogues, generating benchmark inputs, or dumping to YAML.

    Example:
        >>> collection = LibraryCollection([lib1, lib2])
        >>> collection.add_epilogues()
        >>> collection.create_bench_input(output_dir="./benchmarks")
    """

    def __init__(self, libs: List[Library] = None):
        """Initialize a LibraryCollection.

        Args:
            libs (List[Library], optional): Initial list of Library objects.
                Defaults to empty list.

        Raises:
            TypeError: If 'libs' is not a list or contains non-Library elements.
        """
        if not libs:
            libs = []

        if not isinstance(libs, list):
            raise TypeError(f"Must be of type 'list'")

        if len(libs) > 0 and not all(isinstance(lib, Library) for lib in libs):
            raise TypeError(f"All libraries must be of type 'Library'")

        self.libs = libs

    def __iter__(self) -> Iterator[Library]:
        return iter(self.libs)

    def __getitem__(self, index) -> Library:
        return self.libs[index]

    def __len__(self) -> int:
        return len(self.libs)

    def append(self, lib: Library) -> None:
        """Append a Library to the collection.

        Args:
            lib (Library): Library to add.

        Raises:
            ValueError: If 'lib' is not a Library instance.
        """
        if not isinstance(lib, Library):
            raise ValueError(f"Must be of type 'Library'")

        self.libs.append(lib)

    def add_epilogues(self) -> None:
        """Call 'add_epilogues' on each Library in the collection."""
        for lib in self.libs:
            lib.add_epilogues()

    def create_bench_input(self, *args, **kwargs) -> None:
        """Call 'create_bench_input' on each Library in the collection.

        All positional and keyword arguments are forwarded to
        'Library.create_bench_input'.

        Args:
            *args: Positional arguments forwarded to 'Library.create_bench_input'.
            **kwargs: Keyword arguments forwarded to 'Library.create_bench_input'.
        """
        for lib in self.libs:
            lib.create_bench_input(*args, **kwargs)

    def trim(self) -> None:
        """Call 'trim' on each Library in the collection."""
        for lib in self.libs:
            lib.trim()

    def dump(self, output_dir: str | Path) -> None:
        """Call 'dump' on each Library in the collection.

        Args:
            output_dir (str | Path): Directory to store YAML files for all libraries.
        """
        parallel_for(lambda lib: lib.dump(output_dir), self.libs)
