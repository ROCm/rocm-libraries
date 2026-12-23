# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from __future__ import annotations

"""
Library operations module.

This module provides tools to manage and manipulate TensileLite solution libraries including
loading, merging, and creating optimized GEMM solution libraries. It handles YAML
manipulation, solution library operations, and integration with the TensileLite framework.

The operations module enables the final step of the optimization workflow by merging
individual optimized solutions into hipBLASLt libraries.

Functions:
    load_library(path) -> Library
        Load a single library from a YAML file.
    load_collection(lib_dir) -> LibraryCollection
        Load all YAML libraries in a folder into a collection.
    merge_solutions(input_dir) -> LibraryCollection
        Merge optimized solutions from multiple build directories into single libraries.
    extract_solutions(df, match_table_path, hipblaslt_path=None) -> LibraryCollection
        Build library from DataFrame with GEMMs and solution UIDs.
        Same-name libraries with different default solutions are merged with
        TensileMergeLibrary when hipblaslt_path is given.
    merge(hipblaslt_path, orig_dir, inc_dir, output_dir) -> None
        Merge incremental library into original using TensileMergeLibrary.
    create(hipblaslt_path, input_dir, output_dir) -> None
        Create a TensileLite library from YAML library logic files using TensileCreateLibrary.
    from_dataframe(df, lib_dir) -> LibraryCollection
        Create filtered libraries from a DataFrame of selected solutions.
    prune_library(hipblaslt_path, base_lib) -> Library
        Prune a library to its minimum required solutions, without losing performance.

Example:
    >>> from library import operations
    >>> lib = operations.load_library("path/to/lib.yaml")
    >>> collection = operations.load_collection("path/to/libs")
    >>> lib = operations.from_dataframe(df, "path/to/libs")
"""

import yaml
import logging
import copy
import pandas as pd
import glob
import shutil
import tempfile

from pathlib import Path
from typing import List, Tuple, Sequence
from threading import Lock

from geko.utils import run_silent_command, parse_devices
from geko.bench.utils import ensure_scale_columns
from geko.concurrency import parallel_for
from geko.concurrency.runner import Runner, Worker
from geko.library import Library, LibraryCollection
from geko.library.solution_uid import (
    decode_solution_uid,
    decode_solution_uid_column,
    load_solution_uid_index,
    require_solution_uid_column,
)
from geko.constants import GEMM_LOG_FIELDS, INDEX_TYPE_MAP
from geko.library import _bank
from geko.library.uid_uniqueness import (
    assign_fresh_solution_uids,
    claim_unique_solution_uids,
    fill_missing_solution_uids,
    require_solution_id_gen,
)

logger = logging.getLogger("GEKO")

try:
    SafeLoader = yaml.CSafeLoader
except (ModuleNotFoundError, AttributeError):
    logger.warning("yaml.CSafeLoader not found, using yaml.SafeLoader")
    logger.warning("Please update the yaml package to the latest version")
    logger.warning("You can do this by running: pip install --upgrade pyyaml")
    SafeLoader = yaml.SafeLoader


__all__ = [
    "load_library",
    "load_collection",
    "merge_solutions",
    "extract_solutions",
    "merge",
    "create",
    "normalize",
    "from_dataframe",
    "from_full_dataframe",
    "prune_library",
]


def load_library(path: str | Path) -> Library:
    """Load a YAML library logic file.

    Args:
        path (str | Path): Path to YAML library logic file.

    Returns:
        Library: Library data structure.
    """
    logger.debug(f"Loading library file: {path}")
    with open(path) as f:
        data = yaml.load(f, Loader=SafeLoader)
    return Library(data, Path(path).name)


def solution_by_index(lib: Library, local_index: int, uid: int, lib_path: str | Path) -> dict:
    """Find the solution a MatchTable entry names, by its declared SolutionIndex.

    MatchTable.yaml stores each solution's ``SolutionIndex``, which need not be
    its position in the file's solution list.

    Args:
        lib: The logic file the table entry names.
        local_index: The ``SolutionIndex`` the table maps ``uid`` to.
        uid: The decoded SolutionUID of the entry.
        lib_path: The logic file's path, for messages.

    Returns:
        The solution dict, not a copy.

    Raises:
        ValueError: If no solution declares the index, or the one that does
            stores another SolutionUID.
    """
    for solution in lib.solutions:
        if int(solution["SolutionIndex"]) != int(local_index):
            continue
        stored = solution.get("SolutionUID")
        if stored is not None and decode_solution_uid(stored) != uid:
            raise ValueError(
                f"'{lib_path}': SolutionIndex {local_index} stores SolutionUID {stored}, "
                f"but MatchTable.yaml maps UID {uid} to it; regenerate MatchTable.yaml"
            )
        return solution
    raise ValueError(
        f"'{lib_path}' has no solution with SolutionIndex {local_index}; "
        "regenerate MatchTable.yaml"
    )


def load_collection(lib_dir: str | Path) -> LibraryCollection:
    """Load all YAML library logic files in a directory.

    Args:
        lib_dir (str | Path): Path to the directory containing YAML library logic files.

    Returns:
        LibraryCollection: LibraryCollection with all loaded libraries.

    Raises:
        FileNotFoundError: If the directory does not exist.
    """
    lib_dir = Path(lib_dir)
    if not lib_dir.is_dir():
        raise FileNotFoundError(f"Folder '{lib_dir}' does not exist")

    paths = sorted(lib_dir.glob("*.yaml"))
    logger.debug(f"Loading library collection from {lib_dir} (n_files={len(paths)})")
    libs = parallel_for(load_library, paths)
    return LibraryCollection(libs)


def _library_supports_epilogues(lib: Library) -> bool:
    """Return False for f64 and complex libraries; epilogues are not supported."""
    _NO_EPILOGUE_TYPES = ("f64_r", "f32_c", "f64_c")
    data_type = lib.problem.get("DataType")
    return INDEX_TYPE_MAP.get(data_type) not in _NO_EPILOGUE_TYPES


def merge_solutions(
    input_dir: str | Path,
    epilogues: bool = True,
    pattern: str = "**/3_LibraryLogic/*.yaml",
    trim_size: bool = True,
) -> LibraryCollection:
    """Merge optimized solutions from multiple build directories into single libraries.

    Processes all 3_LibraryLogic/*.yaml files in build_* subdirectories,
    merging solutions by library type and deduplicating based on performance.
    Input files are not edited. After same-name solutions are merged, the
    merged libraries get unique SolutionUIDs: a unique non-zero UID is kept,
    and a missing, zero, malformed, or repeated one is replaced.

    Args:
        input_dir (str | Path): Directory containing build_* subdirectories with optimized solutions.
        epilogues (bool, optional): Whether to add epilogue support to merged libraries.
            Defaults to True. DGEMM (f64) libraries are always skipped.
        pattern (str, optional): Search pattern for libraries in the given input dir.
            Defaults to Tensile format.
        trim_size (bool, optional): Whether to use [M, N, B, K] format or to keep leading dimensions.
            Defaults to True.

    Returns:
        LibraryCollection: LibraryCollection with all merged solutions.

    Raises:
        ValueError: If no valid YAML library logic files found or if there is a library type mismatch.
        NotImplementedError: If there is a default solution mismatch for a library.
        ImportError: If ``tensilelite`` is not installed.
        RuntimeError: If a unique SolutionUID cannot be drawn.

    Note:
        For duplicate problem sizes, keeps the solution with highest performance.
        Updates solution indices and trims unused solutions from final libraries.
    """
    logger.info(f"Merging solutions in '{input_dir}' into a single library")

    input_dir = Path(input_dir)

    lib_paths = sorted(input_dir.glob(pattern))
    if not lib_paths:
        raise ValueError(f"No valid YAML libraries found in '{input_dir}'")
    logger.debug(f"Merging solutions, discovered {len(lib_paths)} library files")

    # update dependant parameters if StaggerU == 0
    def _sanitize_solution(sol):
        if "ProblemType" in sol:
            del sol["ProblemType"] # remove ProblemType from solution
        if sol.get("StaggerU") == 0:
            sol["StaggerUMapping"] = 0
            sol["StaggerUStride"] = 0
            sol["_staggerStrideShift"] = 0

    libs: dict[str, Library] = {}
    for lib in sorted(parallel_for(load_library, lib_paths), key=lambda k: k.name):
        if lib.name not in libs:
            for size in lib.sizes or []:
                if trim_size:
                    size[0] = size[0][:4]
            libs[lib.name] = lib
            continue

        if libs[lib.name].type != lib.type:
            raise ValueError(f"Library type mismatch for library '{lib.name}': "
                             f"'{libs[lib.name].type}' != '{lib.type}'.")

        if libs[lib.name].default_solution != lib.default_solution:
            raise NotImplementedError(f"Default solution mismatch for library '{lib.name}'. "
                                      f"Use TensileMergeLibrary instead.")

        base_sols = libs[lib.name].solutions
        base_sizes = libs[lib.name].sizes
        for i, sol in enumerate(lib.solutions):
            sizes = [sz for sz in lib.sizes or [] if sz[1][0] == i]
            sol = copy.deepcopy(sol)
            _sanitize_solution(sol)
            sol["SolutionIndex"] = len(base_sols)
            base_sols.append(sol)
            for size in sizes:
                size = copy.deepcopy(size)
                if trim_size:
                    size[0] = size[0][:4]
                size[1][0] = sol["SolutionIndex"]
                base_sizes.append(size)

    if len(libs) == 0:
        raise ValueError(f"No valid YAML libraries found in '{input_dir}'")

    merged = LibraryCollection()
    for _, lib in libs.items():  # If this is ever slow, we can use parallel_for
        lib.trim()  # Remove duplicate sizes/solutions
        if epilogues and _library_supports_epilogues(lib):
            lib.add_epilogues()
        merged.append(lib)
        logger.info(f"Processed {len(lib.solutions)} solutions and {len(lib.sizes or [])} sizes for '{lib.name}'")

    replaced = claim_unique_solution_uids(merged)
    logger.debug(f"Replaced {replaced} missing or colliding SolutionUID values while merging")
    return merged


def _merge_extracted_libraries(
    hipblaslt_path: str | Path,
    original: Library,
    incremental: Library,
) -> Library:
    """Merge two extracted same-name libraries with TensileMergeLibrary.

    Args:
        hipblaslt_path (str | Path): Path to the hipBLASLt checkout.
        original (Library): Accumulated extracted library.
        incremental (Library): Next extracted library with the same filename.

    Returns:
        Library: Merged library loaded from TensileMergeLibrary output.

    Raises:
        FileNotFoundError: If TensileMergeLibrary does not produce the expected file.
    """
    with tempfile.TemporaryDirectory(prefix="geko-extract-merge-") as tmp:
        tmp_path = Path(tmp)
        original_dir = tmp_path / "original"
        incremental_dir = tmp_path / "incremental"
        output_dir = tmp_path / "output"
        original.dump(original_dir)
        incremental.dump(incremental_dir)
        merge(
            hipblaslt_path,
            original_dir,
            incremental_dir,
            output_dir,
            eff=False,
            force=True,
        )

        merged_path = output_dir / original.name
        if not merged_path.is_file():
            raise FileNotFoundError(
                f"TensileMergeLibrary did not produce expected library '{merged_path}'"
            )
        return load_library(merged_path)


def _reindex_and_append(base: Library, incoming: Library) -> None:
    """Append an extracted library, continuing solution indexes.

    ``incoming`` has solution indexes that restart at 0. Each solution is
    copied onto ``base`` at the next free index, and the exact-logic rows
    that selected it are copied with that new index.

    Args:
        base (Library): Library that already holds extracted solutions.
        incoming (Library): Library to append. Must use the same filename
            as ``base``.

    Returns:
        None: ``base.solutions`` and ``base.sizes`` are extended in place.

    Raises:
        None.
    """
    for solution in incoming.solutions:
        solution = copy.deepcopy(solution)
        old_index = solution["SolutionIndex"]
        solution["SolutionIndex"] = len(base.solutions)
        base.solutions.append(solution)
        for size in incoming.sizes:
            if size[1][0] != old_index:
                continue
            size = copy.deepcopy(size)
            size[1][0] = solution["SolutionIndex"]
            base.sizes.append(size)


def extract_solutions(
    df: pd.DataFrame,
    match_table_path: str | Path,
    hipblaslt_path: str | Path | None = None,
) -> LibraryCollection:
    """Extract solutions by stable solution UID from a DataFrame.

    Processes all GEMMs and their corresponding winning solutions,
    merging solutions by library type.

    Args:
        df (DataFrame): DataFrame containing GEMM and winning solution UID pairs.
        match_table_path (str | Path): Path to the generated UID-keyed MatchTable.
        hipblaslt_path (str | Path | None, optional): Path to the hipBLASLt
            checkout. When provided, libraries with the same filename but
            different default solutions are merged with TensileMergeLibrary.
            Defaults to None.

    Returns:
        LibraryCollection: LibraryCollection with all extracted solutions.

    Raises:
        FileNotFoundError: If MatchTable does not exist.
        KeyError: If a solution UID is absent from MatchTable.
        ValueError: If no valid YAML library logic files found, or the input
            data or MatchTable is invalid.
        NotImplementedError: If default solutions differ and hipblaslt_path
            was not provided.

    Note:
        All new libraries are exported as 'Equality'.
    """
    logger.info(f"Extracting solutions into a single library")
    require_solution_uid_column(df, "solutionUid", "tuning results")

    # Decoded into a list, not back into the frame: a frame with float columns
    # would turn a UID into a float in iterrows, which rounds a UID above 2^53.
    df = df.sort_values(["m", "n", "batch_count", "k"]).reset_index(drop=True)
    uids = decode_solution_uid_column(df["solutionUid"], "tuning results")

    uid_index = load_solution_uid_index(match_table_path)

    lib_paths = set()
    for idx in uids:
        lib_paths.add(uid_index[idx][0])
    logger.debug(f"Extracting from {len(lib_paths)} source libraries")

    lib_paths = sorted(lib_paths)
    libs: dict[str, Library] = {}
    for lib, lib_path in zip(parallel_for(load_library, lib_paths), lib_paths):
        mapping = {}
        mapped_uids = {}
        for (_, row), solution_uid in zip(df.iterrows(), uids):
            if uid_index[solution_uid][0] != lib_path:
                continue
            kidx = uid_index[solution_uid][1]
            if kidx not in mapping:
                mapping[kidx] = []
                mapped_uids[kidx] = solution_uid
            mapping[kidx].append(
                [int(row["m"]), int(row["n"]), int(row["batch_count"]), int(row["k"])]
            )

        lib.order = [2, 3, 0, 1]
        lib.metric = "DeviceEfficiency"
        lib.type = "Equality"
        new_sols = []
        new_sizes = []

        for kidx, sizes in mapping.items():
            sol = copy.deepcopy(solution_by_index(lib, kidx, mapped_uids[kidx], lib_path))
            sol["SolutionIndex"] = len(new_sols)
            sizes = [[size, [sol["SolutionIndex"], 0.0]] for size in sizes]
            new_sols.append(sol)
            new_sizes.extend(sizes)
        logger.debug(
            f"Extracted library '{lib.name}': n_solutions={len(new_sols)} "
            f"n_sizes={len(new_sizes)}"
        )

        lib.solutions = new_sols
        lib.sizes = new_sizes

        if lib.name not in libs:  # First library for the given GEMM type
            libs[lib.name] = lib
        elif libs[lib.name].default_solution != lib.default_solution:
            if hipblaslt_path is None:
                raise NotImplementedError(
                    f"Default solution mismatch for library '{lib.name}'. "
                    f"Pass hipblaslt_path to use TensileMergeLibrary."
                )
            logger.info(
                f"Default solution mismatch for library '{lib.name}'; "
                "falling back to TensileMergeLibrary"
            )
            libs[lib.name] = _merge_extracted_libraries(
                hipblaslt_path, libs[lib.name], lib
            )
        else:
            _reindex_and_append(libs[lib.name], lib)

    return LibraryCollection(list(libs.values()))


def merge(
    hipblaslt_path: str | Path,
    orig_dir: str | Path,
    inc_dir: str | Path,
    output_dir: str | Path,
    eff: bool = False,
    force: bool = True,
) -> None:
    """Merge incremental library into original using TensileMergeLibrary.

    Args:
        hipblaslt_path (str | Path): Path to hipBLASLt installation.
        orig_dir (str | Path): Directory containing original TensileLite library.
        inc_dir (str | Path): Directory containing incremental/tuned library.
        output_dir (str | Path): Output directory for merged library.
        eff (bool, optional): Whether to set efficiency calculations.
            Defaults to False for no_eff.
        force (bool, optional): Whether to force merge of duplicated sizes.
            Defaults to True.

    Raises:
        FileNotFoundError: If hipBLASLt path does not exist
    """
    hipblaslt_path = Path(hipblaslt_path)
    if not hipblaslt_path.is_dir():
        raise FileNotFoundError(f"hipBLASLt path not found: '{hipblaslt_path}'")

    logger.info(f"Calling TensileMergeLibrary on '{inc_dir}'")
    cmd = [str(hipblaslt_path / "tensilelite/tensilelite/bin/TensileMergeLibrary")]
    if not eff:
        cmd += ["--no_eff"]
    cmd += ["--force_merge", str(force), orig_dir, inc_dir, output_dir]
    run_silent_command(cmd)


def create(hipblaslt_path: str | Path, library_dir: str | Path, output_dir: str | Path, version: str = "5") -> None:
    """Create a TensileLite library from YAML library logic files using TensileCreateLibrary.

    TensileCreateLibrary runs in ``output_dir``, so the ``MatchTable.yaml`` it
    writes there maps the SolutionUIDs of this build, including UIDs it drew
    for logic that records none, and builds in other directories leave it alone.

    Args:
        hipblaslt_path (str | Path): Path to hipBLASLt installation.
        library_dir (str | Path): Directory containing YAML library logic files.
        output_dir (str | Path): Output directory for created library.
        version (str, optional): Code object version to use. Defaults to "5".

    Returns:
        None.

    Raises:
        ValueError: If no valid YAML library logic files found.
        FileNotFoundError: If hipBLASLt path does not exist.
    """
    # Resolved here, because TensileCreateLibrary runs in output_dir.
    hipblaslt_path = Path(hipblaslt_path).resolve()
    if not hipblaslt_path.is_dir():
        raise FileNotFoundError(f"hipBLASLt path not found: '{hipblaslt_path}'")

    library_dir = Path(library_dir)
    lib_paths = list(library_dir.glob("**/*.yaml"))
    if len(lib_paths) == 0:
        raise ValueError(f"No valid libraries found in '{library_dir}'")

    arch = load_library(lib_paths[0]).schedule
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Calling TensileCreateLibrary on '{library_dir}'")
    run_silent_command(
        [
            str(hipblaslt_path / "tensilelite/tensilelite/bin/TensileCreateLibrary"),
            "--code-object-version",
            version,
            "--library-format",
            "msgpack",
            "--architecture",
            arch,
            library_dir.resolve(),
            output_dir,
            "HIP",
        ],
        cwd=output_dir,
    )

def normalize(library_path: str | Path, output_path: str | Path, hipblaslt_path: ( str | Path) | None = None) -> None:
    """Normalize a TensileLite library using TensileNormalizeLibrary.

    Args:
        library_path (str | Path): Path to the input library.
        output_path (str | Path): Path to the output normalized library.
        hipblaslt_path (str | Path, optional): Path to hipBLASLt installation. 
            If set, will append the path to sys.path to find tensilelite.

    Raises:
        FileNotFoundError: If library path does not exist.
    """
    library_path = Path(library_path)
    if not library_path.is_file():
        raise FileNotFoundError(f"Library path not found: '{library_path}'")

    if hipblaslt_path is not None:
        hipblaslt_path = Path(hipblaslt_path)
        if not hipblaslt_path.is_dir():
            raise FileNotFoundError(f"hipBLASLt path not found: '{hipblaslt_path}'")
        import sys
        sys.path.append(str(hipblaslt_path / "tensilelite"))

    try:
        from tensilelite import LibraryIO
        from tensilelite.CustomYamlLoader import load_yaml_stream
        from tensilelite.merge_library import convertToDict, normalizeDictLibraryLayout
    except ImportError as e:
        raise ImportError(f"Failed to import tensilelite. Install it or pass the correct path to hipBLASLt. Error: {e}. ")
    
    data = load_yaml_stream(library_path, SafeLoader)
    if not isinstance(data, list):
        raise ValueError(f"Library file '{library_path}' is not in list format.")

    converted = convertToDict(copy.deepcopy(data), str(library_path))
    normalizeDictLibraryLayout(converted)

    LibraryIO.writeYAML(
        str(output_path),
        converted,
        explicit_start=False,
        explicit_end=False,
        sort_keys=False,
    )
    logger.info(f"Library {library_path.name} normalized and saved to {output_path}")


def from_dataframe(
    df: pd.DataFrame,
    lib_dir: str | Path,
    type_override: str = None,
) -> LibraryCollection:
    """Create filtered libraries from a DataFrame of selected solutions.

    Fresh SolutionUIDs come from the installed ``tensilelite`` package.

    Args:
        df (pd.DataFrame): DataFrame with solution selection results, must include 'lib' column.
        lib_dir (str | Path): Directory containing source library files.
        output_dir (str | Path): Output directory for filtered libraries.
        type_override (str, optional): Library type to override (e.g., "Equality").
            Defaults to None.

    Raises:
        ValueError: If DataFrame missing necessary columns or solution count mismatch.
        ImportError: If ``tensilelite`` is not installed.

    Returns:
        LibraryCollection: LibraryCollection with all solutions / sizes in the DataFrame.

    Note:
        Groups solutions by GEMM type and creates separate library files
        with only the selected solutions and their corresponding sizes.
        Every solution receives a new ``SolutionUID``. ``TensileMergeLibrary``
        keeps the base UID when ``SolutionNameMin`` already exists.
    """
    if "lib" not in df.columns:
        raise ValueError(f"Each GEMM must contain the lib (file) it belongs to")

    df = ensure_scale_columns(df.rename({"m": "M", "n": "N", "k": "K"}, axis=1))
    if not all(c in df.columns for c in GEMM_LOG_FIELDS):
        raise ValueError(f"Input DataFrame has missing fields")

    lib_dir = Path(lib_dir)
    n_sols = len(df)

    libs = LibraryCollection()
    for _, group in df.groupby("lib"):  # Each library
        lib = None
        sols = []
        sizes = []
        tuned_sols = {}
        for _, row in group.iterrows():  # Each size
            lib_path = lib_dir / row["lib"]  # We need the lib.name to load the lib

            if lib is None:
                lib = load_library(lib_path)

            size_ = [row["M"], row["N"], row["batch_count"], row["K"]]
            size = [size for size in lib.sizes if size[0] == size_]
            if len(size) == 0:
                raise ValueError(f"{size_} not found in '{lib_path}'")

            size = copy.deepcopy(size[0])
            src_kidx = size[1][0]
            if src_kidx in tuned_sols:
                kidx = tuned_sols[src_kidx]
            else:
                sol = copy.deepcopy(lib.solutions[src_kidx])
                kidx = len(sols)
                sol["SolutionIndex"] = kidx
                sols.append(sol)
                tuned_sols[src_kidx] = kidx
            size[1][0] = kidx
            sizes.append(size)

        lib.solutions = sols
        lib.sizes = sizes

        if type_override:
            lib.type = type_override

        libs.append(lib)

        logger.info(f"Processed {len(sols)} solutions and {len(sizes)} sizes for '{lib.name}'")

    processed = sum(len(lib.sizes) for lib in libs)
    if processed != n_sols:
        raise ValueError(f"Number of processed solutions mismatch: {n_sols} vs {processed}")

    assign_fresh_solution_uids(libs.libs)
    return libs


def from_full_dataframe(
    df: pd.DataFrame,
    lib_dir: str | Path,
    match_table_path: str | Path,
    type_override: str = None,
) -> LibraryCollection:
    """Create full libraries from a DataFrame of solutions.

    Fresh SolutionUIDs come from the installed ``tensilelite`` package.

    Args:
        df (pd.DataFrame): DataFrame with solution selection results, must include 'lib' column.
        lib_dir (str | Path): Directory containing source library files.
        match_table_path (str | Path): Path to the generated UID-keyed MatchTable.
        type_override (str, optional): Library type to override (e.g., "Equality").
            Defaults to None.

    Raises:
        FileNotFoundError: If MatchTable does not exist.
        ValueError: If DataFrame missing necessary columns, solution count
            mismatch, or MatchTable is invalid.
        ImportError: If ``tensilelite`` is not installed.

    Returns:
        LibraryCollection with all solutions and sizes in the DataFrame.

    Note:
        Groups solutions by GEMM type and creates separate library files
        with the best of tuned, reference solutions and their corresponding sizes.
        Every solution receives a new ``SolutionUID``, including a solution
        copied from another library such as Origami. A GEMM the reference won
        without a SolutionUID keeps its tuned solution, with a warning.
    """
    if "lib" not in df.columns:
        raise ValueError(f"Each GEMM must contain the lib (file) it belongs to")

    require_solution_uid_column(df, "solutionUid_reference", "tuning results")

    df = ensure_scale_columns(df.rename({"m": "M", "n": "N", "k": "K"}, axis=1))
    if not all(c in df.columns for c in GEMM_LOG_FIELDS):
        raise ValueError(f"Input DataFrame has missing fields")

    uid_index = load_solution_uid_index(match_table_path)

    lib_dir = Path(lib_dir)
    n_sols = len(df)

    ref_libs = {}
    libs = LibraryCollection()
    for _, group in df.groupby("lib"):  # Each library
        lib = None
        sols = []
        sizes = []
        tuned_sols = {}
        ref_sols = {}
        for _, row in group.iterrows():  # Each size
            lib_path = lib_dir / row["lib"]  # We need the lib.name to load the lib

            if lib is None:
                lib = load_library(lib_path)

            size_ = [row["M"], row["N"], row["batch_count"], row["K"]]
            kidx = len(sols)
            winner = row["winner"]
            if winner == "reference" and pd.isna(row["solutionUid_reference"]):
                # The reference measurement names no solution to copy.
                logger.warning(
                    f"Reference won {size_} in '{row['lib']}' but has no SolutionUID; "
                    "keeping the tuned solution"
                )
                winner = "tuned"
            if winner == "tuned":
                size = [size for size in lib.sizes if size[0] == size_]
                if len(size) == 0:
                    raise ValueError(f"{size_} not found in '{lib_path}'")

                size = copy.deepcopy(size[0])
                src_kidx = size[1][0]
                if src_kidx in tuned_sols:
                    kidx = tuned_sols[src_kidx]
                else:
                    kidx = len(sols)
                    tuned_sols[src_kidx] = kidx
                    sol = copy.deepcopy(lib.solutions[src_kidx])
                    sol["SolutionIndex"] = kidx
                    sols.append(sol)
            elif winner == "reference":
                ref_uid = decode_solution_uid(row["solutionUid_reference"])
                if ref_uid not in uid_index:
                    raise ValueError(f"Reference solution UID {ref_uid} not found in MatchTable")

                size = [copy.copy(size_), [0, 0.0]]
                if ref_uid not in ref_sols:  # New solution, add to the list
                    kidx = len(sols)
                    ref_sols[ref_uid] = kidx

                    ref_lib_path, ref_sol_idx = uid_index[ref_uid]
                    if ref_lib_path not in ref_libs:
                        ref_libs[ref_lib_path] = load_library(ref_lib_path)
                    ref_lib = ref_libs[ref_lib_path]

                    sol = copy.deepcopy(
                        solution_by_index(ref_lib, ref_sol_idx, ref_uid, ref_lib_path)
                    )
                    sol["SolutionIndex"] = kidx

                    sols.append(sol)
                else:  # Existing solution, retrieve its index
                    kidx = ref_sols[ref_uid]
            else:
                raise ValueError(f"Unknown winner type '{winner}' for size {size_}")

            size[1][0] = kidx
            sizes.append(size)

        lib.solutions = sols
        lib.sizes = sizes

        if type_override:
            lib.type = type_override

        libs.append(lib)
        logger.info(f"Processed {len(sols)} solutions and {len(sizes)} sizes for '{lib.name}'")

    processed = sum(len(lib.sizes) for lib in libs)
    if processed != n_sols:
        raise ValueError(f"Number of processed solutions mismatch: {n_sols} vs {processed}")

    assign_fresh_solution_uids(libs.libs)
    return libs
    

def prune_library(
    hipblaslt_path: str | Path,
    base_lib: Library,
    workdir: str | Path = ".",
    cluster: bool = True,
    devices: Sequence[int] | None = None,
    tol: float = 0.02,
    scale_tol: bool = True,
    other_keys: Sequence[str] = None,
):
    """Prune a library to its minimum required solutions, without losing performance 
       (remove similar solutions to reduce the library sizes).

    Clusters the solutions by MacroTile and DepthU, then performs a dense benchmark of solution-size
    for each cluster (all sizes with the same MacroTile and DepthU against all other solutions with the 
    same MacroTile and DepthU in the cluster). Trims the solutions while guaranteeing that no
    size loses performance higher than 'tol' parameter.

    Args:
        hipblaslt_path (str | Path): Path to hipBLASLt installation.
        base_lib (Library): Input Library logic. The library type should be equality or gridbased, 
            with solutions and sizes.
        workdir (str | Path, optional): Working directory for intermediate files and configs.
            Defaults to '.'.
        cluster (bool, optional): Whether to cluster the solutions by MacroTile and DepthU. 
            If false, each size will be benchmarked against all other solutions in the library.
            Potentially slower, but more accurate.
            Defaults to True.
        devices (Sequence[int]): List of GPU device IDs to use. 
            Defaults to None, which is interpreted as all 8 devices if not specified.
        tol (float, optional): Performance error threshold to consider a solution 'optimal' for a size.
            Defaults to 0.02 (2%).
        scale_tol (bool, optional): Whether to scale ``tol`` using the cluster's
            average FLOPs (inverse-saturating behavior). Defaults to True.
        other_keys (Sequence[str], optional): Additional parameters to cluster on (if cluster is True).
            Defaults to None.

    Returns:
        Library: Trimmed Library data structure.

    Raises:
        FileNotFoundError: If hipBLASLt path or log file doesn't exist.
        TypeError: If base_lib is not of type 'Library'.
        ValueError: If base_lib does not have any sizes.
        ImportError: If ``tensilelite`` is not installed. Checked before any benchmark.

    Note:
        - If clustering is not enabled, only one GPU will be used.
        - Every cluster library is rebuilt and benchmarked again; nothing from
          an earlier run is reused.
        - A solution of ``base_lib`` without a SolutionUID gets one, with a warning.
        - Benchmarks use the adaptive "fast" timing profile with cache flushing.
    """
    hipblaslt_path = Path(hipblaslt_path)
    if not hipblaslt_path.is_dir():
        raise FileNotFoundError(f"hipBLASLt path not found: '{hipblaslt_path}'")

    if devices is None:
        devices = list(range(8))  # Default to all 8 devices if not specified
    devices = parse_devices(devices)
    workdir = Path(workdir)

    if not isinstance(base_lib, Library):
        raise TypeError(f"Must be of type 'Library'")

    if base_lib.sizes is None:
        raise ValueError(f"Only libraries with size-solution mappings are supported (equality or gridbased library logic)")

    require_solution_id_gen()
    # A cluster build would draw a UID for a solution that has none, and the
    # pruned library could not name that solution again.
    base_lib = copy.deepcopy(base_lib)
    fill_missing_solution_uids([base_lib], f"'{base_lib.name}'")

    logger.info(f"Working on library '{base_lib.name}'")

    if cluster:
        MTDU = _bank.cluster_solutions(base_lib, other_keys=other_keys)
    else:
        logger.warning(f"Clustering is disabled, benchmarking all solutions against each other. This may be very slow for large libraries.")
        MTDU = {"all": {"solutions": base_lib.solutions, "sizes": base_lib.sizes}}

    logger.info(f"Found {len(MTDU)} clusters")
    logger.info(f"Running with tolerance of {100 * (tol):.2f}%")

    workdir = workdir / Path(base_lib.name).stem
    workdir.mkdir(parents=True, exist_ok=True)

    keys = sorted(list(MTDU.keys()))
    use_single_device_per_worker = len(keys) > 1

    if use_single_device_per_worker:
        logger.info("Multiple clusters detected: each worker will benchmark on its assigned single device")
    else:
        logger.info("Single cluster detected: benchmarking will use all selected devices")

    results_lock = Lock()
    result_counts: dict[str, tuple[int, int]] = {}
    failed_errors: dict[str, Exception] = {}

    def _cluster_name(key: str | Tuple) -> str:
        return f"MT{'x'.join(str(kv) for kv in key)}" if isinstance(key, Tuple) else "all"

    class PruneWorker(Worker[str | Tuple]):
        """Worker that prunes a single solution cluster on one device."""

        def setup(self) -> None:
            self.key = self.item
            self.name = _cluster_name(self.key)
            self.lib = copy.deepcopy(base_lib)
            self.sols = MTDU[self.key]["solutions"]
            self.sizes = MTDU[self.key]["sizes"]
            self.n_before = len(self.sols)

            self.lib.solutions = self.sols
            self.lib.sizes = self.sizes

            self.cluster_dir = workdir / self.name
            self.lib_dir = self.cluster_dir / "lib"
            self.custom_lib_dir = self.cluster_dir / "build"
            self.lib.dump(self.lib_dir)

        def run(self) -> bool:
            if self.n_before < 2:
                with results_lock:
                    result_counts[self.name] = (self.n_before, self.n_before)
                return True

            try:
                # The build and the latency log of an earlier run may come from
                # other cluster logic, so neither is reused.
                shutil.rmtree(self.custom_lib_dir, ignore_errors=True)
                create(hipblaslt_path, self.lib_dir, self.custom_lib_dir)

                new_sols, new_sizes = _bank.min_assigment(
                    hipblaslt_path,
                    self.lib,
                    self.cluster_dir,
                    self.custom_lib_dir,
                    devices=[self.device] if use_single_device_per_worker else devices,
                    tol=tol,
                    scale_tol=scale_tol,
                )

                self.lib.solutions = new_sols
                self.lib.sizes = new_sizes
                self.lib.dump(self.lib_dir)
                with results_lock:
                    result_counts[self.name] = (self.n_before, len(new_sols))
                return True
            except Exception as e:
                with results_lock:
                    failed_errors[self.name] = e
                return False

        def teardown(self) -> None:
            pass

    prev_level = logger.level
    mute_for_progress = logger.getEffectiveLevel() > logging.DEBUG
    if mute_for_progress:
        logger.setLevel(logging.WARNING)

    runner = Runner(
        items=keys,
        worker_impl=PruneWorker,
        devices=devices,
        n_slots=1,
    )

    try:
        completed_keys = runner(workdir)
    finally:
        if mute_for_progress:
            logger.setLevel(prev_level)

    if len(completed_keys) != len(keys):
        failed_names = [_cluster_name(key) for key in keys if key not in set(completed_keys)]
        if len(failed_names) == 1 and failed_names[0] in failed_errors:
            raise failed_errors[failed_names[0]]
        if len(failed_errors) > 0:
            details = "; ".join(f"{name}: {err}" for name, err in failed_errors.items())
            raise RuntimeError(f"Cluster pruning failed for {failed_names}: {details}")
        raise RuntimeError(f"Cluster pruning failed for {failed_names}")

    n_before_all = n_after_all = 0
    for key in keys:
        cn = _cluster_name(key)
        n_before, n_after = result_counts[cn]
        n_before_all += n_before
        n_after_all += n_after
        logger.info(f"'{cn}': removed {n_before - n_after} solutions out of {n_before}")
    logger.info(f"Final lib: removed {n_before_all - n_after_all} solutions out of {n_before_all}")

    merged = merge_solutions(workdir, epilogues=False, pattern="*/lib/*.yaml")
    if len(merged) != 1:
        raise RuntimeError(f"Found {len(merged)} libraries after merging, check the results in {workdir}")

    return merged[0]
