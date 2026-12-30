# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Resolve an automatic launch value for one exact problem.

An automatic GlobalSplitU is resolved to the K split of the grid that Origami selects for the
kernel's tile on that problem. hipBLASLt computes its own split at launch
(``ContractionSolution::calculateAutoGSU``), and the two can differ.

The generator is loaded when a solution is bound, and Origami's Python package on the first
CU conversion or grid selection.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from math import prod
from operator import index
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..SolutionStructs.Solution import Solution

# A launch grid counts workgroups in 32 bits.
_LIMIT = 2**32
# What the resolver uses of Origami's Python package.
_USED = (
    "architecture_t",
    "config_t",
    "data_type_t",
    "dim3_t",
    "get_hardware_for_arch",
    "hardware_t",
    "problem_t",
    "select_grid_size",
    "select_reduction",
)


@cache
def _origami():
    """Origami's Python package (``bindings/python/rocm-origami``), or None without it."""
    try:
        import origami
    # The package raises OSError when its ROCm setup finds no native library.
    except (ImportError, OSError):
        return None
    # Another distribution can own the name.
    return origami if all(hasattr(origami, name) for name in _USED) else None


def _member(enumeration, name):
    """The member of an Origami enumeration called ``name``, or None."""
    found = getattr(enumeration, name, None) if isinstance(name, str) else None
    return found if isinstance(found, enumeration) else None


def _held(origami, architecture):
    """Origami's CUs in one unit that HIP reports for a device of an architecture.

    HIP reports one processor per two CUs where it runs in WGP mode. Origami's
    ``get_hardware_for_properties`` multiplies the reported count by the same ratio.
    """
    try:
        simds = origami.hardware_t.get_simds_per_cu(architecture)
        return origami.hardware_t.OCCUPANCY_SIMDS // simds
    except AttributeError:
        raise UnresolvedSplit(
            "Origami's Python package is too old to convert the CU count HIP reports (its "
            "hardware_t lacks get_simds_per_cu or OCCUPANCY_SIMDS). Reinstall it from "
            "bindings/python/rocm-origami"
        ) from None


def _hardware(origami, architecture, reported):
    """Origami's hardware of an architecture, for a device that reports ``reported`` units."""
    # The selection reads the architecture's table and the CU count. The capacities and the
    # clock feed the latency model only, and the planner has neither.
    return origami.get_hardware_for_arch(
        arch=architecture,
        N_CU=reported * _held(origami, architecture),
        lds_capacity=0,
        rf_capacity=0,
        L2_capacity=0,
        compute_clock_khz=1_000_000,
    )


def reported_units(architecture: str, compute_units: int) -> int | None:
    """The count HIP reports for a device that has ``compute_units`` of Origami's CUs.

    None without Origami's package or its ratio, for an architecture it has no hardware table
    for, and for a count that is not a whole number of reported units that ``resolve`` takes.
    """
    origami = _origami()
    member = None if origami is None else _member(origami.architecture_t, architecture)
    if member is None:
        return None
    try:
        reported, rest = divmod(compute_units, _held(origami, member))
    except UnresolvedSplit:
        return None
    return reported if not rest and 0 < reported < _LIMIT else None


class UnresolvedSplit(ValueError):
    """The automatic split of this solution or exact problem cannot be resolved."""


@dataclass(frozen=True)
class AutomaticSplit:
    """What Origami's grid selection reads of one ordinary GEMM solution and its device.

    ``compute_units`` is the count HIP reports for the device, as a logic file's CUCount is.
    ``architecture`` and the data types are Origami's names.
    """

    tile_rows: int
    tile_columns: int
    depth_u: int
    compute_units: int
    architecture: str
    a_dtype: str
    mi_dtype: str
    transpose_c01: bool = False

    @classmethod
    def bind(cls, solution: Solution, compute_units: int | None) -> AutomaticSplit:
        from ..Common.Architectures import isaToGfx
        from ..Common.DataType import DataType
        from ..Contractions import SizeMapping
        from ..SolutionStructs.Problem import getRealDataTypeA

        if compute_units is None:
            raise UnresolvedSplit("Logic has no CUCount; pass --compute-units N")
        problem = solution["ProblemType"]
        if (
            problem.get("OperationType") != "GEMM"
            or problem.get("GroupedGemm") is not False
            or problem.get("FusedA2A") != "Disabled"
            or problem.get("IndicesFree") != [0, 1]
            or problem.get("IndicesBatch") != [2]
            or problem.get("IndicesSummation") != [3]
            or {problem.get("Index01A"), problem.get("Index01B")} != {0, 1}
        ):
            raise UnresolvedSplit(
                "Expected an ordinary GEMM with one batch and one reduction index"
            )

        try:
            mapping = SizeMapping.FromOriginalState(solution.getAttributes())
        except (KeyError, IndexError, TypeError, ValueError, ArithmeticError) as error:
            raise UnresolvedSplit(f"Invalid launch mapping: {error}") from error
        if mapping.tileProcessingStrategy != "None" or mapping.packBatchDims:
            raise UnresolvedSplit("Cannot infer a persistent or packed grid from an exact row")

        if not isinstance(mapping.workGroup, (list, tuple)) or len(mapping.workGroup) != 3:
            raise UnresolvedSplit("Expected three workgroup dimensions")
        tile_rows, tile_columns = mapping.macroTile[:2]
        dimensions = (tile_rows, tile_columns, mapping.depthU, *mapping.workGroup)
        if any(type(size) is not int or not 0 < size < _LIMIT for size in dimensions):
            raise UnresolvedSplit("Invalid tile, depth or workgroup dimensions")
        if prod(mapping.workGroup) >= _LIMIT:
            raise UnresolvedSplit("Workgroup size exceeds the launch limit")
        if mapping.globalAccumulation == 3:
            synchronizer = mapping.synchronizerSizePerWG
            if type(synchronizer) is not int or synchronizer <= 0:
                raise UnresolvedSplit("Invalid synchronizer size per workgroup")

        try:
            # A stored header may leave MacDataTypeA to DataType and DataTypeA to it, and may
            # name one mixed 8-bit type for both operands (SolutionStructs.Problem).
            mi_dtype = DataType(problem.get("MacDataTypeA", problem.get("DataType")))
            mi_dtype = getRealDataTypeA(mi_dtype)
            a_dtype = getRealDataTypeA(DataType(problem.get("DataTypeA", mi_dtype)))
            architecture = isaToGfx(solution["ISA"])
        except (KeyError, IndexError, TypeError, RuntimeError) as error:
            raise UnresolvedSplit(f"Invalid data type or ISA: {error}") from error
        return cls(
            tile_rows=tile_rows,
            tile_columns=tile_columns,
            depth_u=mapping.depthU,
            compute_units=compute_units,
            architecture=architecture,
            a_dtype=a_dtype.toName(),
            mi_dtype=mi_dtype.toName(),
            transpose_c01=problem["Index01B"] == 0,
        )

    def resolve(self, rows: int, columns: int, batch: int, reduction: int) -> int:
        """The K split of the grid Origami selects for one exact problem.

        Workgroups per tile of ``select_grid_size`` for the reduction ``select_reduction``
        picks, rounded up as ``compute_launch_parameters`` rounds its splitting factor. A
        problem without tiles is 1.
        """
        try:
            rows, columns, batch, reduction = map(index, (rows, columns, batch, reduction))
        except TypeError as error:
            raise UnresolvedSplit(f"Invalid problem size: {error}") from error
        if not all(0 <= size < _LIMIT for size in (rows, columns, batch, reduction)):
            raise UnresolvedSplit("Problem sizes must be non-negative and below the launch limit")
        kernel = (self.tile_rows, self.tile_columns, self.depth_u, self.compute_units)
        if any(type(size) is not int or not 0 < size < _LIMIT for size in kernel):
            raise UnresolvedSplit("Tile, DepthU and CU count must be positive")
        # Index 0 of C is then B's free index, which MacroTile0 covers.
        if self.transpose_c01:
            rows, columns = columns, rows
        tiles = -(-rows // self.tile_rows) * -(-columns // self.tile_columns) * batch
        if tiles >= _LIMIT:
            raise UnresolvedSplit("Tile count exceeds the launch limit")
        # Origami's selection divides by the tile count.
        if not tiles:
            return 1

        origami = _origami()
        if origami is None:
            raise UnresolvedSplit(
                "Origami's Python package cannot be imported. From the repository root, run "
                "pip install ./bindings/python/rocm-origami (it needs Python 3.11 and an "
                "installed Origami)"
            )
        architecture = _member(origami.architecture_t, self.architecture)
        if architecture is None:
            raise UnresolvedSplit(f"Origami has no hardware table for {self.architecture}")
        types = []
        for name in (self.a_dtype, self.mi_dtype):
            types.append(_member(origami.data_type_t, name))
            if types[-1] is None:
                raise UnresolvedSplit(f"Origami has no data type {name}")

        try:
            problem = origami.problem_t()
            problem.size = origami.dim3_t(rows, columns, reduction)
            problem.batch = batch
            problem.a_dtype, problem.mi_dtype = types
            hardware = _hardware(origami, architecture, self.compute_units)
            config = origami.config_t()
            config.mt = origami.dim3_t(self.tile_rows, self.tile_columns, self.depth_u)
            # The caller's workspace is unknown, so no grid is refused for its partial tiles.
            config.workspace_size = 2**64 - 1
            selection = config.grid_selection
            config.reduction_strategy = origami.select_reduction(
                problem, hardware, config, selection
            )
            grid = origami.select_grid_size(problem, hardware, config, selection)
        except UnresolvedSplit:
            raise
        except (TypeError, ValueError, RuntimeError, ArithmeticError) as error:
            raise UnresolvedSplit(f"Origami rejected the launch: {error}") from error
        return -(-grid // tiles)

    @staticmethod
    def record_changes(changes: dict, stored: int, resolved: int) -> None:
        """Record the resolved split, in the workspace predicate's arguments too."""
        changes["AutoGSU"] = [stored, resolved]
        if "WorkspaceCheck" in changes:
            original, edited = changes["WorkspaceCheck"]
            if original[-1] == stored:
                changes["WorkspaceCheck"] = [[*original[:-1], resolved], edited]


AUTOMATIC_RESOLVERS = {"auto_gsu": AutomaticSplit}
