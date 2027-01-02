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
from geko.constants import GEMM_FIELDS, PERF_FIELDS, canonical_arch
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

def resolve_match_table_path(
    hipblaslt_path: str | Path,
    *,
    arch: str | None = None,
) -> Path:
    """Resolve MatchTable*.yaml under a hipBLASLt build's device-library dir.

    Solo builds write plain ``MatchTable.yaml``. Multi-group builds write
    ``MatchTable.yaml`` for the base group and ``MatchTable_<stepping>.yaml``
    for stepping groups such as ``gfx1250-strict``. When suffixed tables exist,
    prefer ``MatchTable_<arch>.yaml`` matching ``arch`` (or the detected host
    GPU architecture when ``arch`` is omitted), falling back to ``MatchTable.yaml``.
    """
    device_lib_dir = Path(hipblaslt_path) / "build/release/device-library"
    default_path = device_lib_dir / "MatchTable.yaml"
    if not device_lib_dir.is_dir() or not any(device_lib_dir.glob("MatchTable_*.yaml")):
        return default_path

    target_arch = arch.strip() if arch and arch.strip() else None
    if target_arch is None:
        try:
            from tensilelite.GpuArch import detect_gpu_arch

            target_arch = detect_gpu_arch()
        except ImportError:
            target_arch = None

    if target_arch:
        bare = canonical_arch(target_arch.split("[")[0].split(":")[0].strip())
        base = bare.split("_")[0].strip().lower()
        candidate = device_lib_dir / f"MatchTable_{base}.yaml"
        if candidate.is_file():
            return candidate
    return default_path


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
