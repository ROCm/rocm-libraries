# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Load and normalize input YAML configuration.

Defaults, validation, ARCH-derived hardware, backend / search-space resolution,
and kernel-cap rules live here so every entry point shares the same behavior.
"""

from __future__ import annotations

__all__ = [
    "load_prepared_config_from_yaml",
    "validate_input_config",
    "validate_mx_arch_support",
    "validate_swizzle_arch_support",
    "validate_plain_launch",
    "resolve_mx_defaults",
    "apply_input_config_defaults",
    "get_gemm_problem",
    "gemm_configs_from_gemm_log_path",
    "gemm_configs_from_gemm_dataframe",
]

import dataclasses
import re
import sys
import os
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import yaml
import logging
import warnings

from geko.bench.log import parse as parse_gemm_log
from geko.config_generator.constants import (
    CONFIG_DEFAULTS_BY_ARCH,
    ENV_UPDATABLE_KEYS,
    HARDWARE_MAP,
    MAX_ROTATING_BUFFER_MB,
    MAX_NUM_KERNELS_PER_CONFIG,
    REQUIRED_CONFIG_FIELDS,
    VALID_BACKENDS,
    VALID_SEARCH_SPACES,
    mx_format,
    mx_format_from_scale_codes,
)
from geko.config_generator.sizes import get_sizes
from geko.constants import GEMM_TYPE_FIELDS, MX_SCALING_FORMAT_PRESWIZZLED, canonical_arch
from geko.schemas import GemmConfig, GemmType

logger = logging.getLogger("GEKO")

# Arches with the subtile search space, the only one that tunes swizzled operands.
_SUBTILE_ARCHES = ("gfx950", "gfx950_128cu")


def _coerce_env_value(key: str, raw_value: str, current_value: Any) -> Any:
    """Coerce env override strings to the current config value type when possible."""
    text = raw_value.strip().lower()

    if isinstance(current_value, bool):
        if text in {"1", "true"}:
            return True
        if text in {"0", "false"}:
            return False
        logger.warning(
            "Ignoring env override %s=%r: expected boolean token",
            key,
            raw_value,
        )
        return current_value

    if isinstance(current_value, int):
        try:
            return int(raw_value)
        except ValueError:
            logger.warning(
                "Ignoring env override %s=%r: expected integer",
                key,
                raw_value,
            )
            return current_value

    if isinstance(current_value, float):
        try:
            return float(raw_value)
        except ValueError:
            logger.warning(
                "Ignoring env override %s=%r: expected float",
                key,
                raw_value,
            )
            return current_value

    return raw_value


def _apply_env_config_overrides(config: Dict[str, Any]) -> None:
    """Override config values with same-name environment variables."""
    for key in ENV_UPDATABLE_KEYS:
        env_value = os.getenv(key)
        if env_value is None:
            continue

        if key not in config:
            logger.warning(
                "Env override %s=%r ignored: no such config key",
                key,
                env_value,
            )
            continue
        
        old_value = config[key]
        new_value = _coerce_env_value(key, env_value, old_value)
        if new_value != old_value:
            config[key] = new_value
            logger.warning(
                "Config override from env %s: %r -> %r",
                key,
                old_value,
                new_value,
            )


def gemm_configs_from_gemm_dataframe(
    df: pd.DataFrame,
) -> List[GemmConfig]:
    """Group df by GEMM_TYPE_FIELDS + MX format + swizzled operands; sizes use M,N,K or m,n,k.

    Each row's MX format is decoded from its scaleA/scaleB value
    (mx_format_from_scale_code). MX-only data types (F4) auto-enable MX in
    GemmConfig regardless. Swizzled operands are read from the swizzle_a /
    swizzle_b columns (swizzleA / swizzleB in a raw log); absent means not swizzled.

    Args:
        df: Non-empty GEMM table; empty or None yields [].

    Returns:
        One GemmConfig per unique GEMM-type/MX-format combination.
    """
    if df is None or df.empty:
        return []
    size_cols = (
        ["M", "N", "batch_count", "K"] if "M" in df.columns else ["m", "n", "batch_count", "k"]
    )
    df = df.copy()
    df["_mx_block"], df["_mx_scale"], df["_mx_a_2d"] = 0, "", False
    if "scaleA" in df.columns and "scaleB" in df.columns:
        decoded = [
            mx_format_from_scale_codes(code_a, code_b)
            for code_a, code_b in zip(df["scaleA"].fillna(0), df["scaleB"].fillna(0))
        ]
        formats = [fmt or (0, "") for fmt, _ in decoded]
        df["_mx_block"] = [block for block, _ in formats]
        df["_mx_scale"] = [scale for _, scale in formats]
        df["_mx_a_2d"] = [a_2d for _, a_2d in decoded]

    for operand in ("a", "b"):
        column = next((c for c in (f"swizzle_{operand}", f"swizzle{operand.upper()}") if c in df.columns), None)
        df[f"_swizzle_{operand}"] = df[column].fillna(0).astype(bool) if column else False

    group_cols = list(GEMM_TYPE_FIELDS) + [
        "_mx_block",
        "_mx_scale",
        "_mx_a_2d",
        "_swizzle_a",
        "_swizzle_b",
    ]
    gemm_configs: List[GemmConfig] = []
    for group_key, gby in df.groupby(group_cols, sort=False):
        *type_vals, mx_block, mx_scale, a_2d, swizzle_a, swizzle_b = group_key
        sizes = gby[size_cols].values.tolist()
        fields = dict(zip(GEMM_TYPE_FIELDS, type_vals))
        gt = GemmType.from_hipblaslt(
            fields["transA"],
            fields["transB"],
            fields["a_type"],
            fields["b_type"],
            fields["c_type"],
            fields["compute_type"],
            swizzle_a=bool(swizzle_a),
            swizzle_b=bool(swizzle_b),
        )
        gemm_configs.append(
            GemmConfig(
                gt,
                sizes,
                mx_block=int(mx_block) or None,
                mx_scale_type=mx_scale or None,
                mx_a_2d=bool(a_2d),
            )
        )
    return gemm_configs


def resolve_mx_defaults(gemm_configs: List[GemmConfig], arch: str) -> List[GemmConfig]:
    """Give MX GemmConfigs without a block the arch's ``mx_block_size``, then merge equal ones.

    Equal formats then compare and name the same whichever spelling (``MX:
    True``, F4, MX_BLOCK, a log's scale value) produced them, and merging keeps
    two of them from writing the same output files. Arches without MX are left
    for validate_mx_arch_support to report.
    """
    block = HARDWARE_MAP.get(arch, {}).get("mx_block_size")
    merged: List[GemmConfig] = []
    for gc in gemm_configs:
        if gc.mx and gc.mx_block is None and block is not None:
            gc = dataclasses.replace(gc, mx_block=block)
        key = (gc.gemm_type, gc.mx, gc.mx_block, gc.mx_scale_type, gc.mx_a_2d)
        for i, other in enumerate(merged):
            if (
                other.gemm_type,
                other.mx,
                other.mx_block,
                other.mx_scale_type,
                other.mx_a_2d,
            ) == key:
                extra = [s for s in gc.sizes if s not in other.sizes]
                merged[i] = dataclasses.replace(other, sizes=other.sizes + extra)
                break
        else:
            merged.append(gc)
    return merged


def _apply_config_mx(gemm_configs: List[GemmConfig], config: Dict[str, Any]) -> List[GemmConfig]:
    """Apply the input config's MX setting to the F4 / F8 log GEMMs that carry no MX format.

    A log row carries its MX format in scaleA / scaleB. Rows without one take the
    config's MX / MX_BLOCK / MX_SCALE_TYPE; rows with one must agree with it.
    """
    mx_a_2d = bool(config.get("MX_A_2D"))
    if (
        not config["MX"]
        and config["MX_BLOCK"] is None
        and config["MX_SCALE_TYPE"] is None
        and not mx_a_2d
    ):
        return gemm_configs
    out = []
    for gc in gemm_configs:
        if gc.gemm_type.data_type not in ("F4", "F8"):
            out.append(gc)
            continue
        try:
            wanted = GemmConfig(
                gc.gemm_type,
                gc.sizes,
                mx=bool(config["MX"]),
                mx_block=config["MX_BLOCK"],
                mx_scale_type=config["MX_SCALE_TYPE"],
                mx_a_2d=mx_a_2d,
            )
        except ValueError as e:
            raise ValueError(f"GEMM_LOG_PATH row {gc.name}: {e}") from e
        if gc.mx_block is not None and (
            mx_format(gc, config["ARCH"]) != mx_format(wanted, config["ARCH"])
            or gc.mx_a_2d != wanted.mx_a_2d
        ):
            raise ValueError(
                f"GEMM_LOG_PATH has {gc.name} with MX format {mx_format(gc, config['ARCH'])}, "
                f"but the input config asks for {wanted.name} with MX format {mx_format(wanted, config['ARCH'])}"
            )
        out.append(gc if gc.mx_block is not None else wanted)
    return out


def gemm_configs_from_gemm_log_path(log_file: str | Path) -> List[GemmConfig]:
    """parse_gemm_log(as_df=True) then gemm_configs_from_gemm_dataframe (no bench)."""
    df = parse_gemm_log(log_file, as_df=True)
    return gemm_configs_from_gemm_dataframe(df)


def validate_mx_arch_support(gemm_configs: List[GemmConfig], arch: str) -> None:
    """Raise if any GemmConfig requests MX on an arch that doesn't support it.

    Args:
        gemm_configs: GemmConfigs to check (each may have mx True/False).
        arch: Target gfx architecture; looked up in HARDWARE_MAP for mx_scale
            (0 means MX is not supported on that arch).

    Raises:
        ValueError: If any gemm_configs entry has mx=True while
            HARDWARE_MAP[arch]["mx_scale"] == 0, or any entry has mx_a_2d
            on an arch whose mx_scale is not the gfx950 pre-swizzled value.
    """
    mx_scale = HARDWARE_MAP.get(arch, {}).get("mx_scale", 0)
    if mx_scale != MX_SCALING_FORMAT_PRESWIZZLED and any(gc.mx_a_2d for gc in gemm_configs):
        raise ValueError(f"MX_A_2D (32x32 A scale) needs gfx950, not ARCH '{arch}'")
    if mx_scale != 0:
        return
    if any(gc.mx for gc in gemm_configs):
        raise ValueError(
            f"MX (Microscaling) is not supported on ARCH '{arch}'. "
            f"Remove MX: True / the inline 'MX' arg, or target an MX-capable arch."
        )


def _swizzle_arch_error(arch: str) -> ValueError:
    return ValueError(
        f"swizzled operands (SWIZZLE_A / SWIZZLE_B, the inline 'SWIZZLE_A' / 'SWIZZLE_B' args, "
        f"swizzleA / swizzleB in a workload log) are only supported on {' / '.join(_SUBTILE_ARCHES)}, "
        f"got ARCH '{arch}'"
    )


def validate_swizzle_arch_support(gemm_configs: List[GemmConfig], arch: str) -> None:
    """Raise if any GemmConfig has a swizzled operand on an arch other than gfx950.

    Raises:
        ValueError: If a swizzled GemmConfig targets an arch outside gfx950 / gfx950_128cu.
    """
    if arch in _SUBTILE_ARCHES:
        return
    if any(gc.gemm_type.swizzle_a or gc.gemm_type.swizzle_b for gc in gemm_configs):
        raise _swizzle_arch_error(arch)


def get_gemm_problem(config: dict) -> None:
    """Set config['GemmProblems'] to a one-element list from YAML GEMM fields.

    Expects validate_input_config and apply_input_config_defaults to have run.
    Resolves sizes via get_sizes (explicit list or grid). Builds GemmType
    with from_tensile from the YAML dtype strings.

    Legacy keys (DataType, Sizes, …) stay on config for defaults; the
    generator consumes GemmProblems (and per-iteration GemmProblem in
    config_generator.run).

    Args:
        config: Mutable config dict; updated in place.
    """
    gemm_type = GemmType.from_tensile(
        config["TRANSA"],
        config["TRANSB"],
        str(config["DataType"]),
        str(config["DestDataType"]),
        str(config["ComputeDataType"]),
        swizzle_a=config.get("SWIZZLE_A", False),
        swizzle_b=config.get("SWIZZLE_B", False),
    )
    sizes = get_sizes(config)
    gemm_config = GemmConfig(
        gemm_type,
        sizes,
        mx=bool(config.get("MX", False)),
        mx_block=config.get("MX_BLOCK"),
        mx_scale_type=config.get("MX_SCALE_TYPE"),
        mx_a_2d=bool(config.get("MX_A_2D", False)),
    )
    config["GemmProblems"] = resolve_mx_defaults([gemm_config], config["ARCH"])


def _load_config_from_yaml(config_path: str | Path) -> Dict[str, Any]:
    """Load a YAML configuration file.

    Args:
        config_path: Path to the YAML file.

    Returns:
        Parsed configuration dictionary.

    Raises:
        yaml.YAMLError: If the file is not valid YAML.
    """
    with open(config_path) as stream:
        return yaml.full_load(stream)


def _apply_arch_hardware_defaults(config: Dict[str, Any]) -> None:
    """Fill hardware fields from ``HARDWARE_MAP[ARCH]`` when the key is absent.

    User YAML may set CUs, XCC, and/or WGMUnit to override the defaults for
    the chosen ARCH. DTYPE_MIs is intentionally not populated here; the
    allowlist is deferred to MIDesign, which derives it from ARCH together
    with the active GemmType.

    Requires ARCH to be set. Mutates config in place.
    """
    hw = HARDWARE_MAP[config["ARCH"]]
    config.setdefault("CUs", hw["CUs"])
    config.setdefault("XCC", hw["XCC"])
    config.setdefault("WGMUnit", config["XCC"])


def validate_input_config(config: Dict[str, Any]) -> None:
    """Ensure required keys are present and ARCH is supported.

    Call on a dict loaded from YAML before apply_input_config_defaults.
    Optional fields may be missing; defaults are applied later.

    When SIZE_OPTION is 2, GEMM_LOG_PATH is required and Tensile dtype /
    layout keys from REQUIRED_CONFIG_FIELDS are not. Otherwise all
    REQUIRED_CONFIG_FIELDS must be present.

    ARCH must already be set (YAML or arch= to load_prepared_config_from_yaml).
    A retired ARCH spelling is rewritten in place to its replacement, with a
    deprecation warning.

    Raises:
        ValueError: If required fields or ARCH are invalid.
    """
    try:
        so_int = int(config["SIZE_OPTION"]) if config.get("SIZE_OPTION") is not None else None
    except (TypeError, ValueError):
        so_int = None

    if so_int == 2:
        if not config.get("GEMM_LOG_PATH"):
            raise ValueError("SIZE_OPTION 2 requires GEMM_LOG_PATH")
    else:
        missing = [k for k in REQUIRED_CONFIG_FIELDS if k not in config]
        if missing:
            raise ValueError(f"Missing required config fields: {missing}")

    config["ARCH"] = canonical_arch(config["ARCH"])
    if config["ARCH"] not in HARDWARE_MAP:
        raise ValueError(
            f"Unknown ARCH '{config['ARCH']}'. "
            f"Valid options: {list(HARDWARE_MAP.keys())}"
        )


def _is_gfx950_mx(config: Dict[str, Any]) -> bool:
    """Whether the config tunes an MX GEMM on a gfx950-family arch.

    GemmProblems are not set yet when a list YAML is first defaulted, so the MX keys decide then.
    """
    if HARDWARE_MAP[config["ARCH"]]["mx_scale"] != MX_SCALING_FORMAT_PRESWIZZLED:
        return False
    problems = config.get("GemmProblems")
    if problems:
        return any(gp.mx for gp in problems)
    return bool(
        config.get("MX")
        or config.get("MX_BLOCK")
        or config.get("MX_A_2D")
        or str(config.get("DataType")) == "F4"
    )


def _resolve_search_space(config: Dict[str, Any]) -> str:
    """Resolve search_space from explicit value or backend defaults."""
    backend = config.get("backend", "ductile").lower()
    if backend not in VALID_BACKENDS:
        raise ValueError(
            f"Invalid backend '{backend}'; must be one of {VALID_BACKENDS}"
        )

    ss = config.get("search_space")
    if ss is None:
        ss = "generic" if backend == "ductile" else "heuristic"
        # TensileLite builds gfx950 MX kernels only with UseSubtileImpl, which only this space emits.
        if _is_gfx950_mx(config):
            ss = "subtile"
    else:
        ss = ss.lower()
        if ss not in VALID_SEARCH_SPACES:
            raise ValueError(
                f"Invalid search_space '{ss}'; must be one of {VALID_SEARCH_SPACES}"
            )
        if backend == "tensile" and ss == "generic":
            warnings.warn(
                "Using generic search space with Tensile backend: exhaustive search "
                "will most likely fail due to the large number of kernels defined.",
                stacklevel=3,
            )
        if ss == "subtile":
            arch = config.get("ARCH", "")
            if arch not in _SUBTILE_ARCHES:
                raise ValueError(
                    f"search_space 'subtile' is only supported for gfx950 / gfx950_128cu, got '{arch}'"
                )

    config["search_space"] = ss
    return ss


def _config_swizzle_flags(config: Dict[str, Any]) -> List[bool]:
    """Whether each GEMM of the config has a swizzled operand, before GemmProblems may exist."""
    if config.get("GemmProblems"):
        return [gc.gemm_type.swizzle_a or gc.gemm_type.swizzle_b for gc in config["GemmProblems"]]
    # Other arches reject swizzled operands later; no need to read the log for that.
    if config.get("SIZE_OPTION") == 2 and config.get("GEMM_LOG_PATH") and config["ARCH"] in _SUBTILE_ARCHES:
        problems = gemm_configs_from_gemm_log_path(config["GEMM_LOG_PATH"])
        return [gc.gemm_type.swizzle_a or gc.gemm_type.swizzle_b for gc in problems]
    return [bool(config.get("SWIZZLE_A") or config.get("SWIZZLE_B"))]


def _resolve_swizzle_search_space(config: Dict[str, Any]) -> None:
    """Validate swizzled operands and make the subtile search space, their only one, the default.

    Raises:
        ValueError: If the ARCH is not gfx950, the search space is set to
            something else than subtile, or swizzled and unswizzled GEMMs are
            mixed without an explicit search space.
    """
    flags = _config_swizzle_flags(config)
    if not any(flags):
        return
    if config["ARCH"] not in _SUBTILE_ARCHES:
        raise _swizzle_arch_error(config["ARCH"])
    ss = config.get("search_space")
    if ss is None:
        if not all(flags):
            raise ValueError(
                "swizzled and unswizzled GEMMs need different search spaces; tune them separately "
                "or pass search_space 'subtile' (--search-space subtile) for all of them"
            )
        config["search_space"] = "subtile"
    elif ss.lower() != "subtile":
        raise ValueError(f"swizzled operands require search_space 'subtile', got '{ss}'")


def _validate_swizzle_keys(config: Dict[str, Any]) -> None:
    """Reject SWIZZLE_A / SWIZZLE_B values that are not booleans."""
    for key in ("SWIZZLE_A", "SWIZZLE_B"):
        if not isinstance(config[key], bool):
            raise ValueError(f"{key} must be true or false, got {config[key]!r}")


_DATA_INIT_KEY = re.compile(r"DataInitType\w+|DataInitSeed")


def _validate_gsu_and_data_init(config: Dict[str, Any]) -> None:
    """Reject a non-boolean GSU_PER_MI, FINAL_RETIME, DIRECT_STORE_EPILOGUE, PLAIN_LAUNCH,
    DIRECT_TO_VGPR_A or MX_A_2D.

    Also reject DATA_INIT entries that are not data-init settings.

    Raises:
        ValueError: If either key holds a value the generator cannot emit.
    """
    bool_keys = (
        "GSU_PER_MI",
        "FINAL_RETIME",
        "DIRECT_STORE_EPILOGUE",
        "PLAIN_LAUNCH",
        "DIRECT_TO_VGPR_A",
        "MX_A_2D",
    )
    for key in bool_keys:
        if not isinstance(config[key], bool):
            raise ValueError(f"{key} must be true or false, got {config[key]!r}")
    data_init = config["DATA_INIT"]
    if data_init is None:
        return
    if not isinstance(data_init, dict):
        raise ValueError(f"DATA_INIT must map DataInit* names to integers, got {data_init!r}")
    for key, value in data_init.items():
        is_int = isinstance(value, int) and not isinstance(value, bool)
        if not _DATA_INIT_KEY.fullmatch(str(key)) or not is_int:
            raise ValueError(
                f"DATA_INIT entry {key}: {value!r} is not a DataInitType* or DataInitSeed integer"
            )


def validate_plain_launch(config: Dict[str, Any]) -> None:
    """Reject a PLAIN_LAUNCH config that TensileLite's PlainLaunch can never satisfy.

    Needs the prepared config with GemmProblems. PlainLaunch derives BatchSizeEqual=1,
    so a size with a batch above 1 cannot use it.

    Raises:
        ValueError: If PLAIN_LAUNCH is set without EPILOGUES false and DIRECT_STORE_EPILOGUE
            true, or a size has a batch other than 1.
    """
    if not config.get("PLAIN_LAUNCH"):
        return
    if config["EPILOGUES"]:
        raise ValueError("PLAIN_LAUNCH requires EPILOGUES to be false")
    if not config["DIRECT_STORE_EPILOGUE"]:
        raise ValueError("PLAIN_LAUNCH requires DIRECT_STORE_EPILOGUE to be true")
    for gemm_config in config["GemmProblems"]:
        batched = [size for size in gemm_config.sizes if size[2] != 1]
        if batched:
            raise ValueError(
                f"PLAIN_LAUNCH requires batch 1 for every size, got {batched[0]} in {gemm_config.name}"
            )


def _validate_rotating_buffer(config: Dict[str, Any]) -> None:
    """Reject a ROTATING_BUFFER that is not an integer number of MB the client can handle.

    Raises:
        ValueError: If the value is not None or an integer in [0, MAX_ROTATING_BUFFER_MB].
    """
    value = config["ROTATING_BUFFER"]
    if value is None:
        return
    is_int = isinstance(value, int) and not isinstance(value, bool)
    if not is_int or not 0 <= value <= MAX_ROTATING_BUFFER_MB:
        raise ValueError(
            f"ROTATING_BUFFER must be an integer number of MB in [0, {MAX_ROTATING_BUFFER_MB}], "
            f"got {value!r}"
        )


def apply_input_config_defaults(config: Dict[str, Any]) -> None:
    """Apply per-ARCH defaults, hardware fields, search-space resolution, and kernel-cap rules.

    Mutates config in place, including rewriting a retired ARCH spelling. Call
    validate_input_config first for YAML-loaded dicts.
    """
    config["ARCH"] = canonical_arch(config["ARCH"])
    for key, default in CONFIG_DEFAULTS_BY_ARCH[config["ARCH"]].items():
        config.setdefault(key, default)
    _validate_gsu_and_data_init(config)
    _validate_rotating_buffer(config)
    _validate_swizzle_keys(config)
    _resolve_swizzle_search_space(config)

    _apply_arch_hardware_defaults(config)

    if not config["MACROTILE_OPT"]:
        config["MT_DU"] = None

    backend = config.get("backend", "ductile").lower()
    if config["MACROTILE_OPT"] and backend != "ductile":
        if config.get("SIZE_OPTION", 0) != 0:
            raise NotImplementedError(
                "MACROTILE_OPT without the Ductile backend is only supported "
                "for SIZE_OPTION=0 (explicit Sizes list); got "
                f"SIZE_OPTION={config.get('SIZE_OPTION')}."
            )
    ss = _resolve_search_space(config)

    if ss == "heuristic":
        _complex = ("C", "Z")
        dt = str(config.get("DataType", ""))
        if dt in _complex:
            raise NotImplementedError(
                f"Heuristic search space is not yet supported for complex data type "
                f"'{dt}'. Use search_space='generic' instead."
            )
        for gp in config.get("GemmProblems", []):
            gdt = gp.gemm_type.data_type
            if gdt in _complex:
                raise NotImplementedError(
                    f"Heuristic search space is not yet supported for complex data type "
                    f"'{gdt}'. Use search_space='generic' instead."
                )

    if ss == "subtile":
        # Every subtile candidate is persistent; StreamK mode keeps the MI designer off
        # per-MI GlobalSplitU.
        config["StreamK"] = True
        config["CMS"] = False
        config["CMS_PRIORITY"] = False

    if ss == "generic":
        config["MAX_NUM_KERNELS_PER_CONFIG"] = sys.maxsize
    else:
        config.setdefault("MAX_NUM_KERNELS_PER_CONFIG", MAX_NUM_KERNELS_PER_CONFIG)
    
    _apply_env_config_overrides(config)

def load_prepared_config_from_yaml(
    config_path: str | Path | None = None,
    *,
    arch: str | None = None,
    gemm_log_path: str | Path | None = None,
) -> Dict[str, Any]:
    """Load YAML (optional), validate, apply defaults, and populate GemmProblems.

    If config_path is None, starts from an empty dict; pass arch and
    gemm_log_path for workload-only mode (sets ARCH, GEMM_LOG_PATH,
    SIZE_OPTION 2).

    After validate_input_config and apply_input_config_defaults,
    get_gemm_problem (SIZE_OPTION 0/1) or gemm_configs_from_gemm_log_path
    (SIZE_OPTION 2) fills GemmProblems.

    Returns:
        Config dict ready for config_generator entry points.
    """
    if config_path is not None:
        config = _load_config_from_yaml(config_path)
    else:
        config = {}

    if arch is not None:
        config["ARCH"] = arch
    if gemm_log_path is not None:
        config["GEMM_LOG_PATH"] = str(Path(gemm_log_path))
        config["SIZE_OPTION"] = 2

    if not config.get("ARCH"):
        raise ValueError("No ARCH defined; set ARCH in YAML or pass arch=.")

    validate_input_config(config)
    apply_input_config_defaults(config)

    _so = config.get("SIZE_OPTION", -1)
    if _so == 2:
        gemm_problems = gemm_configs_from_gemm_log_path(config["GEMM_LOG_PATH"])
        if not gemm_problems:
            raise ValueError(
                f"No GEMM entries found in GEMM_LOG_PATH {config['GEMM_LOG_PATH']!r}"
            )
        gemm_problems = _apply_config_mx(gemm_problems, config)
        config["GemmProblems"] = resolve_mx_defaults(gemm_problems, config["ARCH"])
    else:
        get_gemm_problem(config)

    validate_mx_arch_support(config["GemmProblems"], config["ARCH"])
    validate_swizzle_arch_support(config["GemmProblems"], config["ARCH"])
    validate_plain_launch(config)

    return config
