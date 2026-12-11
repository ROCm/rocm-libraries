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

from pathlib import Path
from geko.constants import GEMM_FIELDS, PERF_FIELDS, SWIZZLE_FIELDS
import logging

logger = logging.getLogger("GEKO")

_IDENTITY_COLUMN_DEFAULTS = {"scaleA": 0, "scaleB": 0, "swizzle_a": 0, "swizzle_b": 0}


def ensure_scale_columns(df):
    """Add the scaleA/scaleB (no scaling) and swizzle_a/swizzle_b (not swizzled) columns, defaulting to 0.

    The swizzle columns are also normalized to int 0/1, so that bench yaml rows
    (True / 1) and bench output (0 / 1) agree when merged or grouped.
    Mutates df in place.
    """
    for col, default in _IDENTITY_COLUMN_DEFAULTS.items():
        if col not in df.columns:
            df[col] = default
    for col in SWIZZLE_FIELDS:
        df[col] = df[col].fillna(0).astype(bool).astype(int)
    return df


def drop_unset_swizzle_columns(df):
    """Drop the swizzle columns that are all 0, so unswizzled data keeps its pre-swizzle layout."""
    unset = [c for c in SWIZZLE_FIELDS if c in df.columns and not df[c].any()]
    return df.drop(columns=unset)

# Quote parenthesized complex values like (1,0) so embedded commas do not
# split CSV fields.
_COMPLEX_CSV_RE = re.compile(r'\(([^()]*,[^()]*)\)')

import yaml
try:
    SafeLoader = yaml.CSafeLoader
except (ModuleNotFoundError, AttributeError):
    SafeLoader = yaml.SafeLoader


def is_built_custom_library(custom_lib_dir: str | Path) -> bool:
    """Return True when custom_lib_dir contains compiled TensileLite library artifacts."""
    custom_lib_dir = Path(custom_lib_dir)
    patterns = (
        "library/**/TensileLibrary_lazy_gfx*.dat",
        "library/**/TensileLibrary_lazy_gfx*.dat.zlib",
    )
    return any(any(custom_lib_dir.glob(pattern)) for pattern in patterns)

# Printed by hipblaslt-bench, which still exits 0, for every size without a solution.
_NO_SOLUTION_MESSAGE = "NO solution found"

# DataFrame attribute holding how many sizes of the parsed output had no solution.
NO_SOLUTION_ATTR = "no_solution_count"


def _empty_benchmark_frame(no_solution_count: int) -> pd.DataFrame:
    """Return a zero-row frame with the identity, performance and kernel columns of a parsed output."""
    columns = list(GEMM_FIELDS) + list(PERF_FIELDS) + ["kernel", "solution", "solutionIdx"]
    df = pd.DataFrame({c: pd.Series(dtype=object) for c in columns})
    df.attrs[NO_SOLUTION_ATTR] = no_solution_count
    return df


def parse_benchmark_output(file: str | Path) -> pd.DataFrame:
    """
    Parse hipBLASLt benchmark output file into a pandas DataFrame.

    Sizes for which hipblaslt-bench reported "NO solution found" have no result
    block, so they are absent from the DataFrame. An output where that holds for
    every size yields a DataFrame with no rows. The number of such sizes is in
    ``df.attrs["no_solution_count"]``.

    Args:
        file (str | Path): Path to the hipBLASLt benchmark output file.

    Returns:
        pandas.DataFrame: DataFrame containing parsed benchmark results.

    Raises:
        FileNotFoundError: If the input file doesn't exist.
        ValueError: If the input file content is not valid.
    """

    with open(file) as f:
        text = f.read()
    blocks = text.split("]:")[1:]

    no_solution_count = text.count(_NO_SOLUTION_MESSAGE)
    if len(blocks) == 0 and no_solution_count > 0:
        return _empty_benchmark_frame(no_solution_count)

    if len(blocks) == 0:
        raise ValueError("The benchmark output file does not have the correct format")

    try:
        header = blocks[0].split("\n")[0]
        data = [header] + [b.split("\n")[1].strip() for b in blocks]
        data = [_COMPLEX_CSV_RE.sub(r'"(\1)"', line) for line in data]
        df = pd.read_csv(io.StringIO("\n".join(data)))
        
        kernel_col = []
        solution_col = []
        solution_idx_col = []
        for b in blocks:
            for line in b.split("\n"):
                if "--kernel name" in line:
                    kernel_col.append(line.split("--kernel name:")[1].strip())
                if "--Solution name" in line:
                    solution_col.append(line.split("--Solution name:")[1].strip())
                if "--Solution index" in line:
                    solution_idx_col.append(line.split("--Solution index:")[1].strip())
        if kernel_col:
            df["kernel"] = kernel_col
        if solution_col:
            df["solution"] = solution_col
        if solution_idx_col:
            df["solutionIdx"] = solution_idx_col

        df.attrs[NO_SOLUTION_ATTR] = no_solution_count
        ensure_scale_columns(df)
        required_cols = list(GEMM_FIELDS) + list(PERF_FIELDS)
        if not all(c in df.columns for c in required_cols) or df[required_cols].isnull().values.any():
            raise ValueError(f"The benchmark output is not complete")

    except (pd.errors.EmptyDataError, IndexError) as e:
        raise ValueError("The benchmark output file may be corrupted")

    return df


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
    df.rename(columns={"kernel": "solution_name", "solutionIdx": "solution_index"}, inplace=True)
    return df

def update_lib_source(df: pd.DataFrame, match_table_path: str | Path) -> pd.DataFrame:
    """Inserting a lib_source column to DataFrame showing the source of the libraries
    
    Args: 
        df (DataFrame): Input DataFrame to insert new column.
        match_table_path (str | Path): Path to MatchTable.yaml to extract the solutions.
    
    Returns:
        pd.DataFrame: Updated DataFrame

    Raises:
        FileNotFoundError: If MatchTable.yaml files not found in the path.
    """
    try:
        with open(match_table_path) as f:
            match_table = yaml.load(f, Loader=SafeLoader)
            df["lib_source"] = [Path(match_table[int(idx)][0]).parts[-2] for idx in df['solutionIdx']]
    except FileNotFoundError:
            logger.warning("MatchTable.yaml file not found.")
            df["lib_source"] = "NotFound"

    return df
