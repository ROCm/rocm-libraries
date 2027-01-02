# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Every solution for a problem, not just the recommended ones, and finding one by its UID."""

from __future__ import annotations

from . import _core

__all__ = ["all_algos_for", "find_algo_by_uid", "format_uid", "parse_uid"]

_BASE62 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"


def format_uid(uid: int) -> str:
    """A SolutionUID as hipBLASLt writes it: "0u" and unpadded base62 digits (200 is "0u3E")."""
    if isinstance(uid, bool) or not isinstance(uid, int):
        raise TypeError(f"format_uid: a UID is an int, not {type(uid).__name__}")
    if not 0 <= uid < 2**64:
        raise ValueError(f"format_uid: {uid} isn't a 64-bit unsigned UID")
    digits = ""
    while True:
        uid, r = divmod(uid, 62)
        digits = _BASE62[r] + digits
        if not uid:
            return "0u" + digits


def parse_uid(text: str) -> int:
    """The SolutionUID that "0u..." text names, as format_uid() writes it ("0U" is accepted)."""
    if not isinstance(text, str):
        raise TypeError(f"parse_uid: expected str, not {type(text).__name__}")
    if text[:2] not in ("0u", "0U") or len(text) < 3:
        raise ValueError(
            f"parse_uid: {text!r} isn't a UID; it should look like 0uR2wCMAxx2r"
        )
    body = text[2:]
    if len(body) > 1 and body[0] == "0":
        raise ValueError(f"parse_uid: {text!r} has a leading zero digit")
    value = 0
    for ch in body:
        if ch not in _BASE62:
            raise ValueError(
                f"parse_uid: {text!r} has {ch!r}, which isn't a base62 digit"
            )
        value = value * 62 + _BASE62.index(ch)
    if value >= 2**64:
        raise ValueError(f"parse_uid: {text!r} is more than 64 bits")
    return value


def all_algos_for(
    handle: _core.Handle,
    desc: _core.MatmulDesc,
    a: _core.MatrixLayout,
    b: _core.MatrixLayout,
    c: _core.MatrixLayout,
    d: _core.MatrixLayout,
    gemm_type: _core.GemmType = _core.GemmType.GEMM,
) -> list[_core.HeuristicResult]:
    """Every solution for the problem type these descriptors describe (transposes, data types and
    compute type; not the sizes). Check one with ext.matmul_is_algo_supported() before running
    it. matmul() and the check take single GEMMs, so GROUPED_GEMM solutions are for listing only.
    """
    attr = _core.MatrixLayoutAttr.TYPE
    return _core.ext.get_all_algos(
        handle,
        gemm_type,
        desc.get_attribute(_core.MatmulDescAttr.TRANSA),
        desc.get_attribute(_core.MatmulDescAttr.TRANSB),
        a.get_attribute(attr),
        b.get_attribute(attr),
        c.get_attribute(attr),
        d.get_attribute(attr),
        desc.compute_type,
    )


def find_algo_by_uid(
    handle: _core.Handle,
    uid: int | str,
    desc: _core.MatmulDesc,
    a: _core.MatrixLayout,
    b: _core.MatrixLayout,
    c: _core.MatrixLayout,
    d: _core.MatrixLayout,
) -> _core.HeuristicResult:
    """The shipped solution with this SolutionUID (an int, or "0u..." text), checked against this
    problem and ready for matmul().

    Raises ValueError for UID 0 (no solution has it), and LookupError if no solution for this
    problem type has the UID, if more than one does, or if the one that does doesn't support this
    problem. Kernels registered at runtime have no UID, so they can't be found this way.
    """
    if isinstance(uid, str):
        uid = parse_uid(uid)
    elif isinstance(uid, bool) or not isinstance(uid, int):
        raise TypeError(
            f"find_algo_by_uid: a UID is an int or 0u text, not {type(uid).__name__}"
        )
    name = format_uid(uid)  # refuses a value outside 64 bits, before anything is listed
    if uid == 0:
        raise ValueError(
            "find_algo_by_uid: UID 0 means a solution has no UID, so it can't name one"
        )
    matches = [
        r for r in all_algos_for(handle, desc, a, b, c, d) if r.algo.solution_uid == uid
    ]
    if not matches:
        raise LookupError(
            f"find_algo_by_uid: no solution for this problem type has UID {name}"
        )
    if len(matches) > 1:
        indices = ", ".join(str(r.algo.solution_index) for r in matches)
        raise LookupError(
            f"find_algo_by_uid: UID {name} matches more than one solution (indices {indices})"
        )
    result = matches[0]
    if (
        _core.ext.matmul_is_algo_supported(handle, desc, 1, a, b, 0, c, d, result.algo)
        is None
    ):
        raise LookupError(
            f"find_algo_by_uid: the solution with UID {name} doesn't support this problem"
        )
    return result
