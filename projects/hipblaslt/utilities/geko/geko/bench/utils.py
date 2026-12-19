# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from __future__ import annotations

"""Utility functions for benchmark output parsing and processing.

Provides functions to parse hipBLASLt benchmark output files into structured
DataFrames, handling both individual files and batch processing of directories.

Functions:
    parse_benchmark_output: Parse individual benchmark output file.
    parse_benchmark_output_dir: Parse all benchmark files in a directory.
    as_dashboard_format: Convert DataFrame to Executive Dashboard format.
"""

import pandas as pd
import io
import re
import shutil

from pathlib import Path
from geko.constants import GEMM_FIELDS, PERF_FIELDS
import logging

logger = logging.getLogger("GEKO")

_SCALE_DEFAULTS = {"scaleA": 0, "scaleB": 0}


def ensure_scale_columns(df):
    """Add scaleA/scaleB columns defaulting to 0 (no scaling) if missing. Mutates df in place."""
    for col, default in _SCALE_DEFAULTS.items():
        if col not in df.columns:
            df[col] = default
    return df

# Quote parenthesized complex values like (1,0) so embedded commas do not
# split CSV fields.
_COMPLEX_CSV_RE = re.compile(r'\(([^()]*,[^()]*)\)')

def is_built_custom_library(custom_lib_dir: str | Path) -> bool:
    """Return True when custom_lib_dir contains compiled TensileLite library artifacts."""
    custom_lib_dir = Path(custom_lib_dir)
    patterns = (
        "library/**/TensileLibrary_lazy_gfx*.dat",
        "library/**/TensileLibrary_lazy_gfx*.dat.zlib",
    )
    return any(any(custom_lib_dir.glob(pattern)) for pattern in patterns)

def parse_benchmark_output(file: str | Path) -> pd.DataFrame:
    """
    Parse hipBLASLt benchmark output file into a pandas DataFrame.

    Args:
        file (str | Path): Path to the hipBLASLt benchmark output file.

    Returns:
        pandas.DataFrame: DataFrame containing parsed benchmark results.

    Raises:
        FileNotFoundError: If the input file doesn't exist.
        ValueError: If the input file content is not valid.
    """

    with open(file) as f:
        blocks = f.read().split("]:")[1:]

    if len(blocks) == 0:
        raise ValueError("The benchmark output file does not have the correct format")

    try:
        header = blocks[0].split("\n")[0]
        data = [header] + [b.split("\n")[1].strip() for b in blocks]
        data = [_COMPLEX_CSV_RE.sub(r'"(\1)"', line) for line in data]
        df = pd.read_csv(io.StringIO("\n".join(data)))
        
        kernel_col = []
        solution_col = []
        # One entry per block: the bench prints no UID line for UID 0.
        solution_uid_col = []
        for b in blocks:
            uid = None
            for line in b.split("\n"):
                if "--kernel name" in line:
                    kernel_col.append(line.split("--kernel name:")[1].strip())
                if "--Solution name" in line:
                    solution_col.append(line.split("--Solution name:")[1].strip())
                if "--Solution UID" in line:
                    uid = line.split("--Solution UID:")[1].strip()
            solution_uid_col.append(uid)
        if kernel_col:
            df["kernel"] = kernel_col
        if solution_col:
            df["solution"] = solution_col
        # A GEMM that ran a solution with no UID keeps an empty cell; callers
        # that identify or replay solutions check with require_solution_uids.
        if any(uid is not None for uid in solution_uid_col):
            df["solutionUid"] = solution_uid_col

        ensure_scale_columns(df)
        required_cols = list(GEMM_FIELDS) + list(PERF_FIELDS)
        if not all(c in df.columns for c in required_cols) or df[required_cols].isnull().values.any():
            raise ValueError(f"The benchmark output is not complete")

    except (pd.errors.EmptyDataError, IndexError) as e:
        raise ValueError("The benchmark output file may be corrupted")

    return df


def require_solution_uids(df: pd.DataFrame, source: str | Path) -> None:
    """Fail by name when a GEMM of a parsed bench output has no SolutionUID.

    ``parse_benchmark_output`` leaves out the ``solutionUid`` column when no
    GEMM has a UID, and leaves the cell empty for a GEMM without one, so a
    reader that identifies or replays solutions calls this first.

    Args:
        df: Output of ``parse_benchmark_output``.
        source: Bench output the frame was parsed from, for the message.

    Returns:
        None.

    Raises:
        ValueError: If ``df`` has no ``solutionUid`` column or a row without a UID.
    """
    if "solutionUid" not in df.columns:
        raise ValueError(
            f"{source}: none of the {len(df)} GEMMs ran a solution with a SolutionUID. "
            "Solutions without a UID, such as rocRoller and JIT kernels, cannot be "
            "tuned by UID."
        )
    missing = [i for i, uid in enumerate(df["solutionUid"]) if pd.isna(uid)]
    if missing:
        gemms = "; ".join(
            ", ".join(f"{c}={df[c].iloc[i]}" for c in ("m", "n", "k") if c in df.columns)
            or f"row {i}"
            for i in missing
        )
        raise ValueError(
            f"{source}: {len(missing)} of {len(df)} GEMMs ran a solution with no "
            f"SolutionUID ({gemms}). Solutions without a UID, such as rocRoller and JIT "
            "kernels, cannot be tuned by UID."
        )


def parse_benchmark_output_dir(benchmark_dir: str | Path, suffix: str = "") -> pd.DataFrame:
    """Parse all benchmark output files in a directory into a single DataFrame.

    Args:
        benchmark_dir (str | Path): Directory containing benchmark output files.
        suffix (str, optional): Filename pattern to filter files.
            Defaults to "".

    Returns:
        pd.DataFrame: Combined DataFrame with all benchmark results.

    Raises:
        ValueError: If no valid latency log files found in directory.
    """
    benchmark_dir = Path(benchmark_dir)
    results = []
    for f in benchmark_dir.glob(f"*{suffix}"):
        if f.suffix == ".yaml":
            continue
        results.append(parse_benchmark_output(f))

    if len(results) == 0:
        raise ValueError(f"No latency logs found in '{benchmark_dir}'")

    return pd.concat(results, ignore_index=True).reset_index(drop=True)


def as_dashboard_format(df: pd.DataFrame) -> pd.DataFrame:
    """Converts input DataFrame to a format that can be loaded by the
       Executive Dashboard.

    Args:
        df (DataFrame): Input DataFrame to convert.

    Returns:
        pd.DataFrame: Converted DataFrame.

    """
    df = df[[c for c in df.columns if "reference" not in c]].copy()
    df.drop(["lib", "ratio", "error_tuned"], axis=1, errors="ignore", inplace=True)
    df.rename(
        columns={k: k.removesuffix("_tuned") for k in df.columns if k.endswith("_tuned")},
        inplace=True,
    )
    df.rename(columns={"kernel": "solution_name", "solutionUid": "solution_uid"}, inplace=True)
    return df

NO_SOLUTION_UID = "NoSolutionUID"


def update_lib_source(df: pd.DataFrame, match_table_path: str | Path) -> pd.DataFrame:
    """Insert the source logic directory for each solution UID.

    A GEMM whose measurement has no UID gets ``NO_SOLUTION_UID``.

    Args: 
        df: Input DataFrame to update.
        match_table_path: Path to the generated UID-keyed MatchTable.
    
    Returns:
        Updated DataFrame.

    Raises:
        KeyError: If a solution UID is absent from MatchTable.
        ValueError: If MatchTable is invalid, or ``df`` has no ``solutionUid`` column.
    """
    # Imported here because geko.library imports geko.bench at package load time.
    from geko.library.solution_uid import decode_solution_uid, load_solution_uid_index

    if "solutionUid" not in df.columns:
        raise ValueError("benchmark results: missing the 'solutionUid' column")
    try:
        uid_index = load_solution_uid_index(match_table_path)
        df["lib_source"] = [
            NO_SOLUTION_UID if pd.isna(uid) else Path(uid_index[decode_solution_uid(uid)][0]).parts[-2]
            for uid in df["solutionUid"]
        ]
    except FileNotFoundError:
        logger.warning("MatchTable.yaml file not found.")
        df["lib_source"] = "NotFound"

    return df


def solution_uids_in_match_table(df: pd.DataFrame, match_table_path: str | Path) -> bool:
    """Tell whether a parsed bench output names the solutions of a library.

    A cached output from before SolutionUIDs were logged has no ``solutionUid``
    column, and one benchmarked against another library can name UIDs that
    the table does not hold. A GEMM without a UID is not checked.

    Args:
        df: Output of ``parse_benchmark_output``.
        match_table_path: The UID-keyed MatchTable of the benchmarked library.

    Returns:
        False when ``df`` has no ``solutionUid`` column or a UID of ``df`` is
        absent from the table. True otherwise, including when the table does
        not exist, since then there is nothing to check against.

    Raises:
        ValueError: If the MatchTable is invalid or ``df`` holds a malformed UID.
    """
    # Imported here because geko.library imports geko.bench at package load time.
    from geko.library.solution_uid import decode_solution_uid, load_solution_uid_index

    if "solutionUid" not in df.columns:
        return False
    try:
        uid_index = load_solution_uid_index(match_table_path)
    except FileNotFoundError:
        return True
    return all(
        decode_solution_uid(uid) in uid_index for uid in df["solutionUid"] if not pd.isna(uid)
    )


def invalidate_output(output_file: str | Path) -> None:
    """Delete a cached bench output and its per-device chunk outputs.

    A follow-up benchmark then runs again instead of reusing them.

    Args:
        output_file: The cached output.

    Returns:
        None.

    Raises:
        None.
    """
    output_file = Path(output_file)
    output_file.unlink(missing_ok=True)
    shutil.rmtree(output_file.parent / f"{output_file.stem}_chunks", ignore_errors=True)
