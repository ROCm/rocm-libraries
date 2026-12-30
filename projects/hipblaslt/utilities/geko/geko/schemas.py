# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from __future__ import annotations

"""
Structured data schemas for GEMM optimization workflows.

This module defines typed representations used across the project,
including GEMM operation specifications and related configuration
entities.

This moduleprovides runtime data structures with validation and type safety.

Contents:
    - GemmType: Dataclass representing the logical GEMM operation type
        (transposes, data types, compute type).
    - GemmConfig: Bundles a GEMM type (GemmType) with the concrete set of
        problem sizes.
    - RunState: Persistent run metadata stored in workdir/run_state.json.
"""

import json

from dataclasses import dataclass, asdict, fields
from pathlib import Path
from typing import ClassVar, List, Tuple

from .constants import (
    DTYPE,
    GEMM_LOG_FIELDS,
    MX_SCALING_FORMAT_BLK32X32,
    SWIZZLE_FIELDS,
    SWIZZLE_FREE_MULTIPLE,
    SWIZZLE_K_MULTIPLE,
)
from .utils import get_utc_timestamp, compute_file_sha256

TRANSPOSE_TYPES = ("N", "T", "C")


def _compute_type_for_workload_log(compute_type: str) -> str:
    """Normalize compute_type to hipBLASLt workload-log form (e.g. c_f32_r)."""
    ct = compute_type.lstrip("c_")
    if ct.startswith("c_"):
        return ct
    if "32" in ct or "64" in ct:
        return "c_" + ct
    return ct


@dataclass(frozen=True)
class GemmType:
    """Specification of a GEMM operation type with field validation.

    Represents the invariant aspects of a GEMM problem: transposition
    options together with the hipBLASLt logical dtype keys and/or the
    Tensile dtype triple.  Either set may be supplied directly, but for
    consistency between the two views prefer the from_hipblaslt /
    from_tensile constructors, which fill in the other set automatically.

    Attributes:
        transA (str | bool): Transpose mode for A ("N" / "T";
            booleans are accepted and normalized to strings).
        transB (str | bool): Transpose mode for B ("N" / "T").
        a_type (str | None): hipBLASLt dtype key for matrix A
            (e.g. "f16_r"); validated against constants.DTYPE.
        b_type (str | None): hipBLASLt dtype key for matrix B.
        c_type (str | None): hipBLASLt dtype key for matrix C/D.
        compute_type (str | None): hipBLASLt accumulation compute type
            (stored without the leading c_).
        data_type (str): Tensile DataType letter or pair (e.g. "H"
            or "H8"); the canonical name fragment used in YAML.
        dest_data_type (str): Tensile DestDataType letter.
        compute_data_type (str): Tensile ComputeDataType letter.
        swizzle_a (bool): A is pre-shuffled (TensileLite SwizzleTensorA);
            requires transA "T".
        swizzle_b (bool): B is pre-shuffled (TensileLite SwizzleTensorB);
            requires transB "N".

    Note:
        a_type/b_type/c_type/compute_type must be all provided together or
        all left as None. The Tensile triple
        (data_type/dest_data_type/compute_data_type) must always be set to
        non-empty strings.
    """

    _TENSILE_LETTER_TO_HIPBLASLT: ClassVar[dict[str, str]] = {v: k for k, v in DTYPE.items()}

    transA: str | bool
    transB: str | bool
    a_type: str | None = None
    b_type: str | None = None
    c_type: str | None = None
    compute_type: str | None = None
    data_type: str = ""
    dest_data_type: str = ""
    compute_data_type: str = ""
    swizzle_a: bool = False
    swizzle_b: bool = False

    @staticmethod
    def format_gemm_name(
        data_type: str,
        dest_data_type: str,
        compute_data_type: str,
        transA: str,
        transB: str,
    ) -> str:
        """Tensile-style basename fragment DataDestCompute_transAtransB."""
        return f"{data_type}{dest_data_type}{compute_data_type}_{transA}{transB}"

    @property
    def swizzle_tag(self) -> str:
        """Name suffix of the pre-shuffled operands, matching TensileLite's ``_STA`` / ``_STB``."""
        return ("_STA" if self.swizzle_a else "") + ("_STB" if self.swizzle_b else "")

    @property
    def gemm_name(self) -> str:
        """Same as format_gemm_name for this instance's fields, plus the swizzle tag."""
        return (
            self.format_gemm_name(
                self.data_type,
                self.dest_data_type,
                self.compute_data_type,
                str(self.transA),
                str(self.transB),
            )
            + self.swizzle_tag
        )

    @staticmethod
    def _hipblaslt_to_tensile(
        a_type: str,
        b_type: str,
        c_type: str,
        compute_type: str,
    ) -> Tuple[str, str, str]:
        """Map hipBLASLt dtype keys to Tensile (data_type, dest_data_type, compute_data_type)."""
        Da, Db, Dc, Dcomp = (
            DTYPE[a_type],
            DTYPE[b_type],
            DTYPE[c_type],
            DTYPE[compute_type],
        )
        data_type = Da
        if a_type != b_type:
            data_type = f"{Da}{Db}"
        dest_data_type = Dc
        compute_data_type = Dcomp

        # Complex data types use real accumulation in hipBLASLt but Tensile
        # tags compute_data_type as C/Z.
        if Da in ("C", "Z") and Dcomp in ("S", "D"):
            compute_data_type = Da

        if Dcomp == "X":
            if (Da != Db != "S") or Dc != "S":
                raise NotImplementedError(
                    f"TF32 not implemented for a_type={a_type}, b_type={b_type}, c_type={c_type}"
                )
            data_type = "X"
            dest_data_type = "S"
            compute_data_type = "S"

        return data_type, dest_data_type, compute_data_type

    @classmethod
    def from_hipblaslt(
        cls,
        transA: str | bool,
        transB: str | bool,
        a_type: str,
        b_type: str,
        c_type: str,
        compute_type: str,
        swizzle_a: bool = False,
        swizzle_b: bool = False,
    ) -> "GemmType":
        """Construct from hipBLASLt dtype keys (also fills the Tensile triple)."""
        ct = compute_type.lstrip("c_")
        dt, dd, cd = cls._hipblaslt_to_tensile(a_type, b_type, c_type, ct)
        return cls(
            transA,
            transB,
            a_type=a_type,
            b_type=b_type,
            c_type=c_type,
            compute_type=ct,
            data_type=dt,
            dest_data_type=dd,
            compute_data_type=cd,
            swizzle_a=swizzle_a,
            swizzle_b=swizzle_b,
        )

    @classmethod
    def from_tensile(
        cls,
        transA: str | bool,
        transB: str | bool,
        data_type: str,
        dest_data_type: str,
        compute_data_type: str,
        swizzle_a: bool = False,
        swizzle_b: bool = False,
    ) -> "GemmType":
        """Construct from Tensile triple strings (also derives hipBLASLt logical keys)."""
        dt = str(data_type).strip()
        dd = str(dest_data_type).strip()
        cd = str(compute_data_type).strip()
        a_t, b_t, c_t, comp = cls._tensile_triple_to_hipblaslt(dt, dd, cd)
        return cls(
            transA,
            transB,
            a_type=a_t,
            b_type=b_t,
            c_type=c_t,
            compute_type=comp,
            data_type=dt,
            dest_data_type=dd,
            compute_data_type=cd,
            swizzle_a=swizzle_a,
            swizzle_b=swizzle_b,
        )

    @staticmethod
    def _tensile_triple_to_hipblaslt(
        data_type: str,
        dest_data_type: str,
        compute_data_type: str,
    ) -> Tuple[str, str, str, str]:
        """Map a Tensile triple to hipBLASLt (a_type, b_type, c_type, compute_type).

        compute_type has no c_ prefix. Raises ValueError if the triple is unknown
        or inconsistent with the round-trip through _hipblaslt_to_tensile.
        """
        dt = str(data_type).strip()
        dd = str(dest_data_type).strip()
        cd = str(compute_data_type).strip()
        m = GemmType._TENSILE_LETTER_TO_HIPBLASLT

        if dt == "X" and dd == "S" and cd == "S":
            return "f32_r", "f32_r", "f32_r", "xf32_r"

        if dt in m:
            a_type = b_type = m[dt]
        else:
            # Collect every split point that yields an ordered pair of known
            # type keys; more than one candidate means the split is
            # ambiguous and must not be silently resolved.
            candidates = [
                (m[dt[:i]], m[dt[i:]])
                for i in range(1, len(dt))
                if dt[:i] in m and dt[i:] in m
            ]
            if not candidates:
                raise ValueError(
                    f"Cannot resolve Tensile DataType {dt!r}: not a known type "
                    f"or a valid ordered pair of types."
                )
            if len(candidates) > 1:
                raise ValueError(
                    f"Ambiguous Tensile DataType {dt!r}: multiple valid ordered-pair "
                    f"splits found ({candidates}). Cannot resolve unambiguously."
                )
            a_type, b_type = candidates[0]

        try:
            c_type = m[dd]
        except KeyError as e:
            raise ValueError(f"Unknown Tensile DestDataType letter {dd!r}") from e

        _COMPLEX_COMPUTE_TO_REAL = {"C": "f32_r", "Z": "f64_r"}
        if cd in _COMPLEX_COMPUTE_TO_REAL:
            compute_type = _COMPLEX_COMPUTE_TO_REAL[cd]
        else:
            try:
                compute_type = m[cd]
            except KeyError as e:
                raise ValueError(f"Unknown Tensile ComputeDataType letter {cd!r}") from e

        check_dt, check_dd, check_cd = GemmType._hipblaslt_to_tensile(
            a_type, b_type, c_type, compute_type
        )
        if (check_dt, check_dd, check_cd) != (dt, dd, cd):
            raise ValueError(
                f"Tensile triple {dt!r}/{dd!r}/{cd!r} is inconsistent with derived hipBLASLt types"
            )

        return a_type, b_type, c_type, compute_type

    def __post_init__(self):
        # Bool to T/N
        if isinstance(self.transA, bool):
            object.__setattr__(self, "transA", "T" if self.transA else "N")

        if isinstance(self.transB, bool):
            object.__setattr__(self, "transB", "T" if self.transB else "N")

        # Validate transpose values
        if self.transA not in TRANSPOSE_TYPES:
            raise ValueError(f"Invalid transA '{self.transA}', must be one of {TRANSPOSE_TYPES}")

        if self.transB not in TRANSPOSE_TYPES:
            raise ValueError(f"Invalid transB '{self.transB}', must be one of {TRANSPOSE_TYPES}")

        # hipBLASLt logical types are optional, but must be all-set or all-None
        logical = (self.a_type, self.b_type, self.c_type, self.compute_type)
        if any(x is not None for x in logical) and not all(x is not None for x in logical):
            raise ValueError(
                "a_type, b_type, c_type, and compute_type must be all set or all None"
            )

        # Validate hipBLASLt data types exist in DTYPE mapping (when present)
        if all(x is not None for x in logical):
            object.__setattr__(self, "compute_type", self.compute_type.lstrip("c_"))  # type: ignore[union-attr]
            for field_name in ("a_type", "b_type", "c_type", "compute_type"):
                value = getattr(self, field_name)
                if value not in DTYPE:
                    raise ValueError(
                        f"Invalid {field_name} '{value}'. Must be one of: {list(DTYPE.keys())}"
                    )

        # Tensile triple must always be present
        if not (self.data_type and self.dest_data_type and self.compute_data_type):
            raise ValueError(
                "data_type, dest_data_type, and compute_data_type must be non-empty strings"
            )

        _COMPLEX_DTYPES = ("C", "Z")
        if self.transA == "C" and self.data_type not in _COMPLEX_DTYPES:
            raise ValueError(
                f"transA='C' (conjugate-transpose) is only valid for complex data types "
                f"({_COMPLEX_DTYPES}), got data_type='{self.data_type}'"
            )
        if self.transB == "C" and self.data_type not in _COMPLEX_DTYPES:
            raise ValueError(
                f"transB='C' (conjugate-transpose) is only valid for complex data types "
                f"({_COMPLEX_DTYPES}), got data_type='{self.data_type}'"
            )

        object.__setattr__(self, "swizzle_a", bool(self.swizzle_a))
        object.__setattr__(self, "swizzle_b", bool(self.swizzle_b))
        # TensileLite pre-shuffles A along K only for TN and B only for its N layout.
        if self.swizzle_a and self.transA != "T":
            raise ValueError(f"swizzle_a requires transA 'T', got '{self.transA}'")
        if self.swizzle_b and self.transB != "N":
            raise ValueError(f"swizzle_b requires transB 'N', got '{self.transB}'")

    def workload_log_type_fields(self) -> dict:
        """Workload-log transpose and dtype fields only (no M, N, K, batch_count).

        Requires hipBLASLt logical types set on this instance. d_type mirrors c_type.
        The swizzle keys are present only for a swizzled operand, so rows of
        unswizzled GEMMs are unchanged.
        """
        fields = {
            "transA": str(self.transA).upper(),
            "transB": str(self.transB).upper(),
            "a_type": self.a_type,
            "b_type": self.b_type,
            "c_type": self.c_type,
            "d_type": self.c_type,
            "compute_type": _compute_type_for_workload_log(self.compute_type),
        }
        if self.swizzle_a:
            fields["swizzle_a"] = 1
        if self.swizzle_b:
            fields["swizzle_b"] = 1
        return fields


_MX_ONLY_DATA_TYPES = frozenset({"F4"})
_MX_COMPATIBLE_DATA_TYPES = frozenset({"F4", "F8"})
_MX_BLOCKS = (16, 32)
_MX_SCALE_TYPES = ("E8", "F8", "E5M3")


@dataclass(frozen=True)
class GemmConfig:
    """Full GEMM optimization configuration.

    Bundles a GEMM logical type (GemmType) with the concrete set of
    problem sizes and an optional MX (Microscaling) format.

    Attributes:
        gemm_type (GemmType): Logical GEMM description
            (transpose flags, data types).
        sizes (List[List[int]]): List of GEMM sizes, each formatted as
            [M, N, batch_count, K]. With a swizzled operand, K must be a
            multiple of 128 and M (swizzle_a) / N (swizzle_b) of 16.
        mx (bool): Whether Microscaling mode is enabled. Auto-set to True
            for MX-only data types (F4) and by a non-zero mx_block. Only
            compatible with FP4 and FP8 data types (F4, F8).
        mx_block (int | None): MX block size, 16 or 32; None takes the
            arch's default (``mx_block_size``). 0 asks for no MX.
        mx_scale_type (str | None): MX scale DataType, "F8" or "E5M3";
            None (or "E8") is E8.
        mx_a_2d (bool): A has one E8 scale per 32x32 block (hipBLASLt scale
            mode 1020) while B keeps 1x32 scales. Only F8 TN with block 32 and
            E8 scales; turns mx on.
    """

    gemm_type: GemmType
    sizes: List[List[int]]
    mx: bool = False
    mx_block: int | None = None
    mx_scale_type: str | None = None
    mx_a_2d: bool = False

    def __post_init__(self):
        # Validate that sizes is a list of lists of length 4
        if not isinstance(self.sizes, list) or not self.sizes:
            raise ValueError("sizes must be a non-empty list")

        for s in self.sizes:
            if not isinstance(s, list) or len(s) != 4 or not all(isinstance(x, int) and x > 0 for x in s):
                raise ValueError(f"Each size must be a list of four positive integers [M, N, batch_count, K], got: {s}")

        dt = self.gemm_type.data_type
        if self.mx_a_2d:
            self._validate_mx_a_2d()
        if self.mx_block is not None:
            block = int(self.mx_block)
            if block == 0:
                if dt in _MX_ONLY_DATA_TYPES:
                    raise ValueError(f"'{dt}' is always MX block scaled; MX_BLOCK 0 cannot turn it off")
                if self.mx:
                    raise ValueError("MX: True conflicts with MX_BLOCK 0")
                block = None
            elif block not in _MX_BLOCKS:
                raise ValueError(f"MX_BLOCK must be one of {_MX_BLOCKS} (or 0 for no MX), got {self.mx_block}")
            else:
                object.__setattr__(self, "mx", True)
            object.__setattr__(self, "mx_block", block)
        if dt in _MX_ONLY_DATA_TYPES:
            object.__setattr__(self, "mx", True)
        elif self.mx and dt not in _MX_COMPATIBLE_DATA_TYPES:
            raise ValueError(
                f"MX mode is not compatible with data type '{dt}'. "
                f"MX is only supported for {sorted(_MX_COMPATIBLE_DATA_TYPES)}."
            )
        if self.mx_scale_type is not None:
            scale_type = str(self.mx_scale_type).upper()
            if scale_type not in _MX_SCALE_TYPES:
                raise ValueError(f"MX_SCALE_TYPE must be one of {_MX_SCALE_TYPES}, got {self.mx_scale_type!r}")
            if not self.mx:
                raise ValueError(f"MX_SCALE_TYPE {self.mx_scale_type!r} needs MX: set MX_BLOCK or MX: True")
            object.__setattr__(self, "mx_scale_type", None if scale_type == "E8" else scale_type)
        self._validate_swizzle()

    def _validate_swizzle(self) -> None:
        """Pre-shuffled operands are MXFP8 only and need K and the swizzled free size padded."""
        gt = self.gemm_type
        if not (gt.swizzle_a or gt.swizzle_b):
            return
        if not self.mx or gt.data_type != "F8":
            raise ValueError("swizzled operands are only supported for MXFP8 (F8 with MX)")
        free_dims = []
        if gt.swizzle_a:
            free_dims.append((0, "M"))
        if gt.swizzle_b:
            free_dims.append((1, "N"))
        for size in self.sizes:
            bad = [name for idx, name in free_dims if size[idx] % SWIZZLE_FREE_MULTIPLE]
            if size[3] % SWIZZLE_K_MULTIPLE:
                bad.append("K")
            if bad:
                raise ValueError(
                    f"size {size} [M, N, batch, K] violates the swizzled-operand rule on {bad}: "
                    f"K % {SWIZZLE_K_MULTIPLE} == 0, and M % {SWIZZLE_FREE_MULTIPLE} == 0 "
                    f"(swizzle_a) / N % {SWIZZLE_FREE_MULTIPLE} == 0 (swizzle_b)"
                )

    def _validate_mx_a_2d(self) -> None:
        """Check the 32x32 A scale's constraints and turn mx on."""
        gt = self.gemm_type
        if gt.data_type != "F8":
            raise ValueError(f"MX_A_2D needs data type F8, got '{gt.data_type}'")
        if (gt.transA, gt.transB) != ("T", "N"):
            raise ValueError(f"MX_A_2D needs TRANSA T and TRANSB N, got {gt.transA}{gt.transB}")
        if self.mx_block not in (None, 32):
            raise ValueError(f"MX_A_2D needs MX_BLOCK 32, got {self.mx_block}")
        if self.mx_scale_type is not None and str(self.mx_scale_type).upper() != "E8":
            raise ValueError(f"MX_A_2D needs E8 scales, got MX_SCALE_TYPE {self.mx_scale_type!r}")
        object.__setattr__(self, "mx", True)

    @property
    def name(self) -> str:
        """``gemm_type.gemm_name``, tagged with the MX format where the data type does not imply it.

        F4 with E8 scales on 32-element blocks (MXFP4) and non-MX GEMMs keep the
        plain name. Other MX formats become e.g. ``F8BS_MXE8B32_TN`` (MXFP8) or
        ``F4BS_MXF8B16_TN`` (NVFP4), so they do not share output files with the
        plain GEMM of the same types.
        """
        gt = self.gemm_type
        if not self.mx or (
            gt.data_type in _MX_ONLY_DATA_TYPES and self.mx_block in (None, 32) and self.mx_scale_type is None
        ):
            return gt.gemm_name
        types = f"{gt.data_type}{gt.dest_data_type}{gt.compute_data_type}"
        if self.mx_a_2d:
            # The block may still be unset before resolve_mx_defaults; 2D is always 32.
            return f"{types}_MXAE8B32x32_MXBE8B32_{gt.transA}{gt.transB}{gt.swizzle_tag}"
        tag = f"MX{self.mx_scale_type or 'E8'}" + (f"B{self.mx_block}" if self.mx_block else "")
        return f"{types}_{tag}_{gt.transA}{gt.transB}{gt.swizzle_tag}"

    def workload_log_rows(self, mx_scale: int = 3) -> List[dict]:
        """One hipBLASLt-shaped row per size (keys match constants.GEMM_LOG_FIELDS).

        Args:
            mx_scale: hipblaslt scaleA/scaleB value of this GEMM's MX format
                (config_generator.constants.mx_scale_code), the B / 1D code.
                Only used when self.mx is True; non-MX always uses 0 (no scaling).
                A of a 2D config always gets 1020.
        """
        base = self.gemm_type.workload_log_type_fields()
        expected = (set(GEMM_LOG_FIELDS) - set(SWIZZLE_FIELDS)) | (set(SWIZZLE_FIELDS) & set(base))
        scale_val = mx_scale if self.mx else 0
        scale_a = MX_SCALING_FORMAT_BLK32X32 if self.mx and self.mx_a_2d else scale_val
        rows: List[dict] = []
        for m, n, b, kk in self.sizes:
            row = {
                **base,
                "batch_count": int(b),
                "M": int(m),
                "N": int(n),
                "K": int(kk),
                "scaleA": scale_a,
                "scaleB": scale_val,
            }
            if set(row) != expected or len(row) != len(expected):
                raise ValueError("row keys must match GEMM_LOG_FIELDS exactly")
            rows.append(row)
        return rows


@dataclass
class RunState:
    """
    Persistent run metadata stored in workdir/run_state.json.

    Tracks:
    - which input file the run is associated with.
    - SHA-256 hash of the input file.
    - creation timestamp.
    - last modification timestamp.
    - whether configuration and optimization steps are complete.
    - whether the tuning configs include epilogues (EPILOGUES key); older state
      files without it load as True.
    - whether the gfx950 subtile final re-timing pass runs (retime); states written
      before it load as False.
    """

    input_sha256: str
    input_path: str
    created_at: str
    last_modified: str
    configured: bool = False
    optimized: bool = False
    epilogues: bool = True
    retime: bool = False

    @classmethod
    def create(cls, input_path: str | Path) -> "RunState":
        """Create a new RunState from an input file."""
        input_path = str(input_path)
        sha = compute_file_sha256(input_path)
        timestamp = get_utc_timestamp()
        return cls(
            input_sha256=sha,
            input_path=input_path,
            created_at=timestamp,
            last_modified=timestamp,
        )

    def dump(self, path: str | Path) -> None:
        """Serialize RunState to a JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        object.__setattr__(self, "last_modified", get_utc_timestamp())

        with path.open("w") as f:
            json.dump(
                asdict(self),
                f,
                indent=4,
                sort_keys=False,
            )

    @classmethod
    def load(cls, path: str | Path) -> "RunState":
        """Load RunState from a JSON file."""
        with Path(path).open("r") as f:
            data = json.load(f)
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})

    def verify(self, current_input: str | Path) -> None:
        """Validate that the current input matches the one used to create this run.

        Args:
            current_input (str | Path): Input path being checked against the
                value recorded in this RunState.

        Raises:
            ValueError: If current_input does not match the stored
                input_path, or if the file's SHA-256 does not match
                the stored input_sha256.
        """
        current_input = str(current_input)

        if current_input != self.input_path:
            raise ValueError(f"Workdir belongs to input '{self.input_path}', " f"but got '{current_input}'")

        current_sha = compute_file_sha256(current_input)
        if current_sha != self.input_sha256:
            raise ValueError(f"Input file {current_input!r} contents changed (hash mismatch)")
