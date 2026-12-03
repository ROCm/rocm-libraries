# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The GEMM-family request (:class:`GemmRequest`) and its validation, shared by
every GEMM dispatcher case; re-exported by :mod:`.common`."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from ...core.arch import ArchTarget
from ...instances.common.gemm_mn_operand import GEMM_LAYOUTS
from ..core import OperatorRequest, normalize_selector

__all__ = [
    "GEMM_DIM_VOCABULARY",
    "RDNA_WMMA_GEMM_ARCHES",
    "GemmRequest",
    "basic_gemm_request_errors",
    "normalize_dtype",
    "rcr_request_errors",
]


@dataclass(frozen=True)
class GemmRequest(OperatorRequest):
    """Normalized GEMM request shared by GEMM-family dispatchers.

    Phase 1 uses this for FP16 RCR UniversalGemm. Later GEMM-family cases can
    either extend this type or define more specialized request types beside
    their case module.
    """

    M: int
    N: int
    K: int
    arch: str
    op: str = "gemm"
    dtype: str = "fp16"
    layout: str = "RCR"
    trans_a: bool = False
    trans_b: bool = True
    algorithm: str = "auto"
    spec_id: str = "auto"

    def __post_init__(self) -> None:
        # one canonical dtype spelling ("half" / "F16" -> "fp16", "bfloat16" ->
        # "bf16"), so every planner that tests ``req.dtype`` sees the family's
        # own name; a non-string is left for the request checks to refuse
        if isinstance(self.dtype, str):
            object.__setattr__(self, "dtype", normalize_dtype(self.dtype))

    def normalized(self) -> dict:
        d = asdict(self)
        d["dtype"] = normalize_dtype(self.dtype)
        d["layout"] = self.layout.upper()
        d["algorithm"] = normalize_selector(self.algorithm)
        d["spec_id"] = normalize_selector(self.spec_id)
        return d

    def dims(self) -> dict[str, int]:
        return {"M": int(self.M), "N": int(self.N), "K": int(self.K)}


GEMM_DIM_VOCABULARY = ("M", "N", "K")

# The RDNA targets the fp16 and bf16 WMMA candidates declare. Listing
# gfx11-generic covers every gfx11 processor whose arch_specs.json row points at
# it (listed_arch_for), so no member is listed again. gfx1201 is named on its
# own rather than through gfx12-generic, so the candidates claim that gfx12
# processor only and not every processor the generic covers. (The library's
# attention RDNA_WMMA_ARCHES also names members, because each member there
# carries its own tuning entry.)
RDNA_WMMA_GEMM_ARCHES = ("gfx11-generic", "gfx1201")


def normalize_dtype(dtype: str) -> str:
    """The canonical spelling of a GEMM element dtype (case-insensitive):
    ``f16`` / ``half`` -> ``fp16``, ``bfloat16`` -> ``bf16``; others lowered."""
    d = dtype.lower()
    if d in ("f16", "half"):
        return "fp16"
    if d == "bfloat16":
        return "bf16"
    return d


def basic_gemm_request_errors(req: OperatorRequest) -> list[str]:
    """Common shape/op checks shared by GEMM-family dispatchers."""
    if not isinstance(req, GemmRequest):
        return [f"expected GemmRequest, got {type(req).__name__}"]
    errors: list[str] = []
    if req.op != "gemm":
        errors.append(f"unsupported op {req.op!r}")
    for field in ("M", "N", "K"):
        if int(getattr(req, field)) <= 0:
            errors.append(f"{field} must be positive")
    try:
        ArchTarget.from_gfx(req.arch)
    except KeyError as e:
        errors.append(str(e))
    return errors


def rcr_request_errors(req: OperatorRequest, *, dtype: str) -> list[str]:
    """Shared RCR-layout request validation parametrized by element dtype.

    Used by every RCR UniversalGemm family module (fp16, bf16, ...) so the
    layout/transpose checks and the single-dtype gate live in one place. The
    family passes the canonical dtype it implements (e.g. ``"fp16"``, ``"bf16"``).
    """
    errors = basic_gemm_request_errors(req)
    if errors:
        return errors
    assert isinstance(req, GemmRequest)
    if normalize_dtype(req.dtype) != dtype:
        errors.append(
            f"unsupported dtype {req.dtype!r}; this family supports {dtype} only"
        )
    lay = req.layout.upper()
    if lay not in GEMM_LAYOUTS:
        errors.append(f"unsupported layout {req.layout!r}; one of {GEMM_LAYOUTS}")
    elif (bool(req.trans_a), bool(req.trans_b)) != (lay[0] == "C", lay[1] == "C"):
        # RCR: A row-major, B logically transposed; RRR (NN): B row-major
        # [K, N]; CRR (TN): A stored [K, M] too; CCR (TT): A [K, M], B [N, K]
        errors.append(
            f"layout {lay} expects trans_a={lay[0] == 'C'}, trans_b={lay[1] == 'C'}"
        )
    return errors
