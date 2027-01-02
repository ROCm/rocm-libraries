# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Load incumbent solutions using the logic file's ISA, not a local GPU."""

from pathlib import Path
from subprocess import SubprocessError

from yaml import YAMLError

from .. import LibraryIO
from .._rocm import TensileLiteRuntimeError
from ..Common.Architectures import SUPPORTED_GFX, gfxToIsa, supportedSteppings
from ..Common.Capabilities import applyArchCapOverrides, makeIsaInfoMap
from ..Common.GlobalParameters import globalParameters
from ..Toolchain.Component import Assembler
from ..Toolchain.Validators import ToolchainDefaults, validateToolchain


def load_logic(logic_file: str | Path) -> LibraryIO.LibraryLogic:
    """Use TensileLite's library creation path, including per-library defaults."""
    logic, _, _ = _load_with_metadata(logic_file)
    return logic


ROW_ORDER = [2, 3, 0, 1]


def row_order_reason(data: dict) -> str | None:
    """Why the exact rows cannot be read as M, N, batch, K sizes, if they cannot."""
    if data.get("ExactLogic") and data.get("IndexOrder") != ROW_ORDER:
        return "Expected M, N, batch, K exact logic (IndexOrder [2, 3, 0, 1])"
    return None


def _validate_rows(data: dict, *, sizes: bool = True) -> None:
    """Check the solutions and exact rows. ``sizes=False`` leaves the reading of row sizes,
    and with it the index order, to whoever selects a row."""
    exact = data.get("ExactLogic")
    if exact is not None and not isinstance(exact, list):
        raise ValueError("Expected an ExactLogic list")
    if sizes and (reason := row_order_reason(data)):
        raise ValueError(reason)
    solutions = data.get("Solutions")
    if not isinstance(solutions, list) or not all(isinstance(entry, dict) for entry in solutions):
        raise ValueError("Expected a Solutions list of mappings")
    if not sizes:
        for ordinal, row in enumerate(exact or []):
            match row:
                case [[*dims], [slot, *_]] if all(type(dim) is int for dim in dims):
                    if type(slot) is not int or not 0 <= slot < len(solutions):
                        raise ValueError(
                            f"ExactLogic[{ordinal}] references an invalid solution slot"
                        )
                case _:
                    raise ValueError(f"Invalid ExactLogic[{ordinal}] row")
        return
    for ordinal, row in enumerate(exact or []):
        match row:
            case [[dim_m, dim_n, batch, dim_k, *_], [slot, *_]]:
                if type(slot) is not int or not 0 <= slot < len(solutions):
                    raise ValueError(f"ExactLogic[{ordinal}] references an invalid solution slot")
                if any(type(dim) is not int for dim in (dim_m, dim_n, batch, dim_k)):
                    raise ValueError(f"ExactLogic[{ordinal}] requires integer dimensions")
            case _:
                raise ValueError(f"Invalid ExactLogic[{ordinal}] row")


def _library_type(data: dict) -> str:
    """Preserve the matching mode that LibraryIO normalizes to Matching."""
    library_type = data.get("LibraryType")
    if library_type == "Matching":
        library = data.get("Library")
        library_type = library.get("distance") if isinstance(library, dict) else None
    if not isinstance(library_type, str) or not library_type:
        raise ValueError("Expected a library type or matching distance")
    return library_type


def toolchain(arch: str) -> tuple[Assembler, dict]:
    """The assembler and ISA capabilities of an architecture, probed with the ROCm compiler.

    The probe reads the generator's global parameters and fills its ISA table. Raises
    ValueError when TensileLite does not support the architecture, when the ROCm
    installation or the compiler is missing, or when the compiler fails or lacks the target.
    """
    if arch not in SUPPORTED_GFX and arch not in supportedSteppings():
        raise ValueError(f"TensileLite does not support ArchitectureName {arch!r}")
    isa = gfxToIsa(arch)
    try:
        compiler = validateToolchain(ToolchainDefaults.CXX_COMPILER)
        assembler = Assembler(Path(compiler), globalParameters["CodeObjectVersion"])
        capabilities = makeIsaInfoMap([isa], compiler)
        applyArchCapOverrides(capabilities, [arch])
    except (
        OSError,
        RuntimeError,
        SubprocessError,
        TensileLiteRuntimeError,
        ValueError,
    ) as error:
        raise ValueError(f"Unable to probe {arch} with the ROCm compiler: {error}") from error
    if isa not in capabilities or not capabilities[isa].asmCaps.get("SupportedISA"):
        raise ValueError(f"The ROCm compiler does not support {arch}")
    return assembler, capabilities


# utilities/kintsugi imports ``toolchain`` under this name.
_toolchain = toolchain


def _validate_compute_units(units: int | None, source: str) -> None:
    if units is not None and (type(units) is not int or not 0 < units < 2**31):
        raise ValueError(f"{source} must be a positive integer representable by the runtime")


def _load_with_metadata(
    logic_file: str | Path,
) -> tuple[LibraryIO.LibraryLogic, str, int | None]:
    """Keep generator input errors local to the caller, including LibraryIO's fatal exits."""
    filename = str(logic_file)
    if Path(filename).suffix not in (".yaml", ".json"):
        raise ValueError("Expected a YAML or JSON logic file")
    try:
        data = LibraryIO.read(filename, customizedLoader=True)
        if isinstance(data, list):
            data = LibraryIO.parseLibraryLogicList(data, filename)
        return _parse_logic(data, filename)
    except SystemExit as error:
        raise ValueError(f"TensileLite rejected logic file {filename}") from error
    except (YAMLError, KeyError, IndexError, TypeError) as error:
        raise ValueError(f"Invalid logic in {filename}: {error}") from error


def _parse_logic(
    data: object, filename: str, *, sizes: bool = True
) -> tuple[LibraryIO.LibraryLogic, str, int | None]:
    if not isinstance(data, dict) or not isinstance(data.get("ArchitectureName"), str):
        raise ValueError("Expected library logic with an ArchitectureName")
    _validate_rows(data, sizes=sizes)
    exact = data.get("ExactLogic")
    library_type = _library_type(data)
    units = data.get("CUCount")
    _validate_compute_units(units, "CUCount")
    assembler, capabilities = toolchain(data["ArchitectureName"])
    logic = LibraryIO.parseLibraryLogicData(
        data,
        filename,
        assembler,
        splitGSU=False,
        printSolutionRejectionReason=False,
        printIndexAssignmentInfo=False,
        isaInfoMap=capabilities,
        lazyLibraryLoading=False,
    )
    if len(logic.solutions) != len(data["Solutions"]):
        raise ValueError("LibraryIO skipped a solution; exact row positions are no longer safe")
    if data.get("ExactLogic") is not exact:
        _validate_rows(data, sizes=sizes)
    return logic, library_type, units
