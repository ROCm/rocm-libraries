# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Common helpers for GEMM-family dispatcher cases."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any

from ...core.arch import ArchTarget
from ...helpers.manifest import gemm_args_signature
from ...helpers.split_k import select_split_k
from ...instances.common.gemm_universal import UniversalGemmSpec
from ..core import OperatorRequest, normalize_selector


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
    # Row strides of A and B in elements. 0 is packed (the stride is K); any
    # other value needs a candidate whose kernel takes row strides.
    lda: int = 0
    ldb: int = 0

    def row_strides(self) -> tuple[int, int]:
        """The A and B row strides in elements, with 0 resolved to K."""
        return int(self.lda) or int(self.K), int(self.ldb) or int(self.K)

    def packed(self) -> bool:
        """Whether A and B are both packed (row stride K)."""
        return self.row_strides() == (int(self.K), int(self.K))

    def normalized(self) -> dict:
        d = asdict(self)
        d["dtype"] = normalize_dtype(self.dtype)
        d["layout"] = self.layout.upper()
        d["algorithm"] = normalize_selector(self.algorithm)
        d["spec_id"] = normalize_selector(self.spec_id)
        # A packed request is the same request however its stride is spelled,
        # and keeps the identity it had before requests carried strides.
        if self.packed():
            del d["lda"], d["ldb"]
        return d

    def dims(self) -> dict[str, int]:
        return {
            "M": int(self.M),
            "N": int(self.N),
            "K": int(self.K),
            "output_elements": int(self.M) * int(self.N),
        }


GEMM_DIM_VOCABULARY = ("M", "N", "K", "output_elements")

# The RDNA targets the fp16 and bf16 WMMA candidates declare. Listing
# gfx11-generic covers every gfx11 processor whose arch_specs.json row points at
# it (listed_arch_for), so no member is listed again. gfx1201 is named on its
# own rather than through gfx12-generic, so the candidates claim that gfx12
# processor only and not every processor the generic covers. (The library's
# attention RDNA_WMMA_ARCHES also names members, because each member there
# carries its own tuning entry.)
RDNA_WMMA_GEMM_ARCHES = ("gfx11-generic", "gfx1201")


def normalize_dtype(dtype: str) -> str:
    d = dtype.lower()
    if d in ("f16", "half"):
        return "fp16"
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
    for field, stride in zip(("lda", "ldb"), req.row_strides()):
        if stride < int(req.K):
            errors.append(f"{field} must be 0 (packed) or at least K")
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
    if req.layout.upper() != "RCR":
        errors.append(f"unsupported layout {req.layout!r}; RCR only")
    if req.trans_a or not req.trans_b:
        errors.append("RCR expects A row-major and B logically transposed")
    return errors


def apply_split_k(req: GemmRequest, spec: UniversalGemmSpec) -> UniversalGemmSpec:
    """Return ``spec`` with a split-K degree chosen for ``req`` on its arch.

    Split-K is engaged only for skinny / tall-N decode shapes whose base grid
    leaves the CU-rich CDNA device idle, and only on the MFMA (CDNA) family the
    kernel's atomic-add epilogue supports. For any shape that already fills the
    device -- and on RDNA, where the split-K epilogue is not wired -- the chosen
    degree is ``1`` and this returns the spec **unchanged** (so the default /
    square-GEMM path stays byte-identical). The ``ROCKE_GEMM_SPLIT_K`` env flag
    overrides the heuristic (see :mod:`rocke.helpers.split_k`).
    """
    target = ArchTarget.from_gfx(req.arch)
    if target.family != "cdna":
        return spec
    t = spec.tile
    decision = select_split_k(
        M=req.M,
        N=req.N,
        K=req.K,
        tile_m=t.tile_m,
        tile_n=t.tile_n,
        tile_k=t.tile_k,
    )
    if decision.split_k <= 1:
        return spec
    return replace(spec, trait=replace(spec.trait, split_k=decision.split_k))


def rcr_args_signature(spec: UniversalGemmSpec) -> list[dict[str, Any]]:
    """Launch signature of an RCR UniversalGemm kernel built from ``spec``.

    The output pointer is the one ``spec.output`` declares: the result ``C``,
    or the ``Cf32`` workspace a split-K selection adds into.
    """
    output = spec.output
    return gemm_args_signature(
        dtype=spec.data.dtype_a, c_dtype=output.dtype, c_name=output.param_name
    )
