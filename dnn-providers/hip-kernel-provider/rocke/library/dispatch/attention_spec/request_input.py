# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Form B: pass a full rocKE attention request directly (JSON or Python object).

Unlike Form A (:mod:`.spec`), rocKE uses a Form B request as given: it fills no
defaults, forces no ``emit_lse`` and derives no FP8 flags. Only unset target
fields (``arch`` left empty, ``num_cus`` left at its default) are filled when
requested, and every field filled that way is listed in ``filled``.

Both Form A and Form B feed one code path through :class:`.tailor.Tailored`
into :mod:`.explain`, :mod:`.run`, :mod:`.cli` and
:mod:`benchmarks.common.attention_spec_bench`.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .spec import (
    SCHEMA_VERSION,
    AttentionSpec,
    Inputs,
    SpecError,
    canonicalize_arch,
    check_json_value,
    read_spec_source,
)
from .target import detected_arch

__all__ = [
    "BwdRequestEntry",
    "FwdRequestEntry",
    "RequestDoc",
    "RequestRuntime",
    "from_request",
    "is_request_document",
    "load_request",
    "request_document",
    "request_identity",
    "resolve_request_target",
]

_TOP_ALLOWED = frozenset(
    {"schema_version", "request", "id", "label", "labels", "inputs"}
)
_SPEC_PROBLEM_FIELDS = frozenset(
    {f.name for f in dataclasses.fields(AttentionSpec)} - _TOP_ALLOWED
)
_RUNTIME_LAYOUTS = ("bshd", "bhsd", "ragged", "paged", "paged_varlen")
_BWD_TYPES = ("AttnBwdRequest", "AttnBwdUnifiedRequest")
_FWD_REQUIRED = (
    "batch",
    "nhead_q",
    "nhead_k",
    "seqlen_q",
    "seqlen_k",
    "hdim_q",
    "hdim_v",
)
_BWD_GENERAL_REQUIRED = ("b", "h_q", "h_k", "h_v", "s_q", "s_kv", "d_qk", "d_v")
_BWD_UNIFIED_REQUIRED = (
    "num_seqs",
    "h_q",
    "h_kv",
    "d_qk",
    "d_v",
    "total_q",
    "max_seqlen_q",
    "max_seqlen_kv",
    "page",
    "num_blocks",
    "max_blocks_per_seq",
)
_BWD_TENSOR_NAMES = frozenset({"q", "k", "v", "o", "do", "dq", "dk", "dv"})


def _is_int(value: Any) -> bool:
    return type(value) is int


def _is_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(float(value))


def _check_keys(
    obj: Any,
    path: str,
    allowed: frozenset[str],
    *,
    required: Sequence[str] = (),
) -> Mapping[str, Any]:
    if not isinstance(obj, Mapping):
        raise SpecError(path, f"must be an object, got {type(obj).__name__}")
    unknown = sorted(set(obj) - allowed)
    if unknown:
        bad = unknown[0]
        p = f"{path}.{bad}" if path else bad
        raise SpecError(p, "unknown field")
    for req in required:
        if req not in obj or obj[req] is None:
            p = f"{path}.{req}" if path else req
            raise SpecError(p, "required")
    return obj


def _pos_int_list(value: Any, path: str) -> tuple[int, ...]:
    if not isinstance(value, (list, tuple)) or not value:
        raise SpecError(path, "must be a non-empty list of positive integers")
    out: list[int] = []
    for idx, elem in enumerate(value):
        if not _is_int(elem) or elem < 1:
            raise SpecError(f"{path}[{idx}]", f"must be an integer >= 1, got {elem!r}")
        out.append(elem)
    return tuple(out)


def _check_int(value: Any, path: str, minimum: int | None = None) -> int:
    if not _is_int(value):
        raise SpecError(path, f"must be an integer, got {value!r}")
    if minimum is not None and value < minimum:
        raise SpecError(path, f"must be >= {minimum}, got {value}")
    return value


def _check_bool(value: Any, path: str) -> bool:
    if type(value) is not bool:
        raise SpecError(path, f"must be a boolean, got {value!r}")
    return value


def _check_str(value: Any, path: str) -> str:
    if not isinstance(value, str):
        raise SpecError(path, f"must be a string, got {value!r}")
    return value


def _check_pos_number(value: Any, path: str) -> float:
    if not _is_number(value) or float(value) <= 0.0:
        raise SpecError(path, f"must be a finite number > 0, got {value!r}")
    return float(value)


def _check_nonneg_number(value: Any, path: str) -> float:
    if not _is_number(value) or float(value) < 0.0:
        raise SpecError(path, f"must be a finite number >= 0, got {value!r}")
    return float(value)


def _parse_int_tuple(
    value: Any, path: str, *, length: int | None = None
) -> tuple[int, ...]:
    if not isinstance(value, (list, tuple)):
        raise SpecError(path, f"must be a list of integers, got {type(value).__name__}")
    if length is not None and len(value) != length:
        raise SpecError(path, f"must have {length} integers, got {len(value)}")
    out: list[int] = []
    for idx, elem in enumerate(value):
        if not _is_int(elem):
            raise SpecError(f"{path}[{idx}]", f"must be an integer, got {elem!r}")
        out.append(elem)
    return tuple(out)


def _parse_strides_map(
    value: Any, path: str, *, q_rank: int = 4, kv_rank: int = 4
) -> dict[str, tuple[int, ...]]:
    if not isinstance(value, Mapping):
        raise SpecError(path, f"must be an object, got {type(value).__name__}")
    out: dict[str, tuple[int, ...]] = {}
    for k, v in value.items():
        if not isinstance(k, str) or k not in _BWD_TENSOR_NAMES:
            raise SpecError(f"{path}.{k}", f"unknown tensor name {k!r}")
        rank = q_rank if k in ("q", "o", "do", "dq") else kv_rank
        out[k] = _parse_int_tuple(v, f"{path}.{k}", length=rank)
    return out


# ------------------------------------------------------------------ dataclasses


@dataclass(frozen=True)
class RequestRuntime:
    """Run-time metadata a request dataclass alone does not carry.

    ``seq_lens_q`` / ``seq_lens_kv`` give per-sequence lengths for ragged,
    paged, THD or unified requests. ``layout`` records the logical packing for
    band-arch forward requests whose ``AttentionRequest.layout`` is ``"auto"``.
    """

    seq_lens_q: tuple[int, ...] | None = None
    seq_lens_kv: tuple[int, ...] | None = None
    layout: str | None = None

    def __post_init__(self) -> None:
        if self.layout is not None and self.layout not in _RUNTIME_LAYOUTS:
            raise SpecError(
                "runtime.layout",
                f"must be one of {_RUNTIME_LAYOUTS}, got {self.layout!r}",
            )
        if self.seq_lens_q is not None:
            object.__setattr__(
                self, "seq_lens_q", _pos_int_list(self.seq_lens_q, "runtime.seq_lens_q")
            )
        if self.seq_lens_kv is not None:
            object.__setattr__(
                self,
                "seq_lens_kv",
                _pos_int_list(self.seq_lens_kv, "runtime.seq_lens_kv"),
            )

    @classmethod
    def from_json(cls, obj: Any, path: str) -> RequestRuntime:
        m = _check_keys(obj, path, frozenset({"seq_lens_q", "seq_lens_kv", "layout"}))
        sq = m.get("seq_lens_q")
        skv = m.get("seq_lens_kv")
        layout = m.get("layout")
        if sq is not None:
            sq = _pos_int_list(sq, f"{path}.seq_lens_q")
        if skv is not None:
            skv = _pos_int_list(skv, f"{path}.seq_lens_kv")
        if layout is not None:
            _check_str(layout, f"{path}.layout")
            if layout not in _RUNTIME_LAYOUTS:
                raise SpecError(
                    f"{path}.layout",
                    f"must be one of {_RUNTIME_LAYOUTS}, got {layout!r}",
                )
        return cls(seq_lens_q=sq, seq_lens_kv=skv, layout=layout)

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.layout is not None:
            out["layout"] = self.layout
        if self.seq_lens_q is not None:
            out["seq_lens_q"] = list(self.seq_lens_q)
        if self.seq_lens_kv is not None:
            out["seq_lens_kv"] = list(self.seq_lens_kv)
        return out

    @property
    def has_lengths(self) -> bool:
        return self.seq_lens_q is not None or self.seq_lens_kv is not None


@dataclass(frozen=True)
class FwdRequestEntry:
    """Validated forward Form B entry."""

    request: Any  # AttentionRequest
    scale: float
    runtime: RequestRuntime | None = None
    filled: tuple[str, ...] = ()

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "type": "AttentionRequest",
            "scale": float(self.scale),
            "fields": _fwd_fields_to_json(self.request),
        }
        if self.runtime is not None and self.runtime.to_json():
            out["runtime"] = self.runtime.to_json()
        return out

    def normalized(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "type": "AttentionRequest",
            "scale": float(self.scale),
            "fields": _plain_json(self.request.normalized()),
        }
        if self.runtime is not None and self.runtime.to_json():
            out["runtime"] = self.runtime.to_json()
        return out


@dataclass(frozen=True)
class BwdRequestEntry:
    """Validated backward Form B entry."""

    request: Any  # AttentionBwdRequest
    runtime: RequestRuntime | None = None
    filled: tuple[str, ...] = ()

    @property
    def type_name(self) -> str:
        return type(self.request.problem).__name__

    def to_json(self) -> dict[str, Any]:
        req = self.request
        out: dict[str, Any] = {"type": self.type_name}
        if req.arch:
            out["arch"] = req.arch
        if req.algorithm != "auto":
            out["algorithm"] = req.algorithm
        if req.spec_id != "auto":
            out["spec_id"] = req.spec_id
        if self.runtime is not None and self.runtime.to_json():
            out["runtime"] = self.runtime.to_json()
        out["fields"] = _bwd_fields_to_json(req.problem)
        return out

    def normalized(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "type": self.type_name,
            "request": _plain_json(self.request.normalized()),
        }
        if self.runtime is not None and self.runtime.to_json():
            out["runtime"] = self.runtime.to_json()
        return out


@dataclass(frozen=True)
class RequestDoc:
    """One Form B document: full forward and/or backward rocKE requests."""

    fwd: FwdRequestEntry | None = None
    bwd: BwdRequestEntry | None = None
    schema_version: int = SCHEMA_VERSION
    id: str | None = None
    label: str | None = None
    labels: Mapping[str, Any] | None = None
    inputs: Inputs | None = None

    def __post_init__(self) -> None:
        _check_int(self.schema_version, "schema_version")
        if self.schema_version != SCHEMA_VERSION:
            raise SpecError(
                "schema_version",
                f"must be {SCHEMA_VERSION}, got {self.schema_version!r}",
            )
        if self.fwd is None and self.bwd is None:
            raise SpecError(
                "request", "must include a 'fwd' entry, a 'bwd' entry, or both"
            )
        for name in ("id", "label"):
            val = getattr(self, name)
            if val is not None:
                if not isinstance(val, str) or not val:
                    raise SpecError(name, f"must be a non-empty string, got {val!r}")
        if self.labels is not None:
            if not isinstance(self.labels, Mapping):
                raise SpecError("labels", f"must be an object, got {self.labels!r}")
            object.__setattr__(self, "labels", check_json_value(self.labels, "labels"))
        if self.inputs is not None and not isinstance(self.inputs, Inputs):
            raise SpecError("inputs", f"must be Inputs, got {self.inputs!r}")
        if self.inputs is not None and self.inputs.bias_key_lengths is not None:
            raise SpecError(
                "inputs.bias_key_lengths",
                "Form B inputs supports data-generation hints (seed, std) only",
            )
        if self.fwd is not None and self.bwd is not None:
            _check_fwd_bwd_agreement(self.fwd, self.bwd)

    @property
    def directions(self) -> tuple[str, ...]:
        return tuple(d for d in ("fwd", "bwd") if getattr(self, d) is not None)

    @property
    def filled(self) -> tuple[str, ...]:
        seen: list[str] = []
        for entry in (self.fwd, self.bwd):
            if entry is None:
                continue
            for item in entry.filled:
                if item not in seen:
                    seen.append(item)
        return tuple(seen)

    def to_json(self) -> dict[str, Any]:
        req: dict[str, Any] = {}
        if self.fwd is not None:
            req["fwd"] = self.fwd.to_json()
        if self.bwd is not None:
            req["bwd"] = self.bwd.to_json()
        out: dict[str, Any] = {"schema_version": self.schema_version}
        if self.id is not None:
            out["id"] = self.id
        if self.label is not None:
            out["label"] = self.label
        if self.labels is not None:
            out["labels"] = copy.deepcopy(dict(self.labels))
        if self.inputs is not None:
            out["inputs"] = self.inputs.to_json()
        out["request"] = req
        return out

    def normalized(self, direction: str | None = None) -> dict[str, Any]:
        """Canonical JSON form (tagged ``form: "request"``) for identity hashing."""
        if direction is not None:
            if direction not in ("fwd", "bwd"):
                raise SpecError(
                    "direction", f"must be 'fwd' or 'bwd', got {direction!r}"
                )
            if getattr(self, direction) is None:
                raise SpecError(
                    direction, "this request document does not run that direction"
                )
            dirs = (direction,)
        else:
            dirs = self.directions
        req = {d: getattr(self, d).normalized() for d in dirs}
        return {
            "form": "request",
            "schema_version": self.schema_version,
            "request": req,
        }


# ------------------------------------------------------------------ serialization


def _plain_json(value: Any) -> Any:
    return json.loads(json.dumps(value, default=str))


def _dataclass_defaults(cls) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for f in dataclasses.fields(cls):
        if f.default is not dataclasses.MISSING:
            out[f.name] = f.default
        elif f.default_factory is not dataclasses.MISSING:
            out[f.name] = f.default_factory()
    return out


def _fwd_fields_to_json(req) -> dict[str, Any]:
    from dispatch.attention import AttentionMaskType, AttentionRequest

    defaults = _dataclass_defaults(AttentionRequest)
    required = set(_FWD_REQUIRED)
    out: dict[str, Any] = {}
    for f in dataclasses.fields(AttentionRequest):
        val = getattr(req, f.name)
        if f.name == "arch":
            if val:
                out[f.name] = val
            continue
        if f.name not in required and f.name in defaults and val == defaults[f.name]:
            continue
        if f.name == "mask_type":
            out[f.name] = AttentionMaskType(val).name
        elif f.name == "tuning_knobs":
            out[f.name] = dict(val)
        else:
            out[f.name] = val
    return out


def _bwd_fields_to_json(problem) -> dict[str, Any]:
    cls = type(problem)
    defaults = _dataclass_defaults(cls)
    required = set(
        _BWD_GENERAL_REQUIRED
        if cls.__name__ == "AttnBwdRequest"
        else _BWD_UNIFIED_REQUIRED
    )
    out: dict[str, Any] = {}
    for f in dataclasses.fields(cls):
        val = getattr(problem, f.name)
        if f.name not in required and f.name in defaults and val == defaults[f.name]:
            continue
        if isinstance(val, Mapping):
            out[f.name] = {k: list(v) for k, v in sorted(val.items())}
        elif isinstance(val, tuple):
            out[f.name] = list(val)
        else:
            out[f.name] = val
    return out


# ------------------------------------------------------------------ validation


def _fwd_error_path(msg: str) -> str:
    """Attach the specific ``request.fwd.fields.<name>`` path when recognizable."""
    from dispatch.attention import AttentionRequest

    field_names = {f.name for f in dataclasses.fields(AttentionRequest)}
    if "nhead_k" in msg and "divisible" in msg:
        return "request.fwd.fields.nhead_k"
    first = msg.split()[0].rstrip(":=,") if msg.split() else ""
    if first in field_names:
        return f"request.fwd.fields.{first}"
    for name in (
        "mask_type",
        "kv_layout",
        "tensor_layout",
        "layout",
        "arch",
        "hdim_v",
        "hdim_q",
        "window_left",
        "window_right",
        "window_bottom_right",
        "sliding_window",
        "right_bound",
        "diagonal_alignment",
        "dense_q",
        "seqused_q",
        "attn_bias_dtype",
    ):
        if name in msg:
            return f"request.fwd.fields.{name}"
    return "request.fwd.fields"


def _fwd_needs_runtime_lengths(req, runtime: RequestRuntime | None) -> bool:
    if req.layout in ("ragged", "paged"):
        return True
    if runtime is not None and runtime.layout in ("ragged", "paged", "paged_varlen"):
        return True
    return False


def _validate_fwd_runtime(req, runtime: RequestRuntime | None) -> None:
    path = "request.fwd.runtime"
    needs = _fwd_needs_runtime_lengths(req, runtime)
    if needs:
        if runtime is None or runtime.seq_lens_q is None or runtime.seq_lens_kv is None:
            raise SpecError(
                path,
                "seq_lens_q and seq_lens_kv are required for ragged or paged forward requests",
            )
    else:
        if runtime is not None and runtime.has_lengths:
            raise SpecError(
                path,
                "seq_lens_q / seq_lens_kv are only allowed for ragged or paged forward requests",
            )
        return
    if len(runtime.seq_lens_q) != req.batch:
        raise SpecError(
            f"{path}.seq_lens_q",
            f"must have batch ({req.batch}) entries, got {len(runtime.seq_lens_q)}",
        )
    if len(runtime.seq_lens_kv) != req.batch:
        raise SpecError(
            f"{path}.seq_lens_kv",
            f"must have batch ({req.batch}) entries, got {len(runtime.seq_lens_kv)}",
        )
    if max(runtime.seq_lens_q) != req.seqlen_q:
        raise SpecError(
            f"{path}.seq_lens_q",
            f"max ({max(runtime.seq_lens_q)}) must equal seqlen_q ({req.seqlen_q})",
        )
    if max(runtime.seq_lens_kv) != req.seqlen_k:
        raise SpecError(
            f"{path}.seq_lens_kv",
            f"max ({max(runtime.seq_lens_kv)}) must equal seqlen_k ({req.seqlen_k})",
        )


def _validate_bwd_runtime(problem, runtime: RequestRuntime | None) -> None:
    from kernels.common.attention_bwd_unified_plan import AttnBwdUnifiedRequest

    path = "request.bwd.runtime"
    if runtime is not None and runtime.layout is not None:
        raise SpecError(
            f"{path}.layout", "runtime.layout applies to forward requests only"
        )
    if isinstance(problem, AttnBwdUnifiedRequest):
        if runtime is None or runtime.seq_lens_q is None or runtime.seq_lens_kv is None:
            raise SpecError(
                path,
                "seq_lens_q and seq_lens_kv are required for AttnBwdUnifiedRequest",
            )
        if len(runtime.seq_lens_q) != problem.num_seqs:
            raise SpecError(
                f"{path}.seq_lens_q",
                f"must have num_seqs ({problem.num_seqs}) entries, got {len(runtime.seq_lens_q)}",
            )
        if len(runtime.seq_lens_kv) != problem.num_seqs:
            raise SpecError(
                f"{path}.seq_lens_kv",
                f"must have num_seqs ({problem.num_seqs}) entries, got {len(runtime.seq_lens_kv)}",
            )
        if max(runtime.seq_lens_q) != problem.max_seqlen_q:
            raise SpecError(
                f"{path}.seq_lens_q",
                f"max ({max(runtime.seq_lens_q)}) must equal max_seqlen_q ({problem.max_seqlen_q})",
            )
        if max(runtime.seq_lens_kv) != problem.max_seqlen_kv:
            raise SpecError(
                f"{path}.seq_lens_kv",
                f"max ({max(runtime.seq_lens_kv)}) must equal max_seqlen_kv ({problem.max_seqlen_kv})",
            )
        if sum(runtime.seq_lens_q) != problem.total_q:
            raise SpecError(
                f"{path}.seq_lens_q",
                f"sum ({sum(runtime.seq_lens_q)}) must equal total_q ({problem.total_q})",
            )
        return

    # General AttnBwdRequest
    if problem.layout == "thd":
        if runtime is None or runtime.seq_lens_q is None or runtime.seq_lens_kv is None:
            raise SpecError(
                path, "seq_lens_q and seq_lens_kv are required for layout='thd'"
            )
        if len(runtime.seq_lens_q) != problem.b:
            raise SpecError(
                f"{path}.seq_lens_q",
                f"must have b ({problem.b}) entries, got {len(runtime.seq_lens_q)}",
            )
        if len(runtime.seq_lens_kv) != problem.b:
            raise SpecError(
                f"{path}.seq_lens_kv",
                f"must have b ({problem.b}) entries, got {len(runtime.seq_lens_kv)}",
            )
        if max(runtime.seq_lens_q) != problem.s_q:
            raise SpecError(
                f"{path}.seq_lens_q",
                f"max ({max(runtime.seq_lens_q)}) must equal s_q ({problem.s_q})",
            )
        if max(runtime.seq_lens_kv) != problem.s_kv:
            raise SpecError(
                f"{path}.seq_lens_kv",
                f"max ({max(runtime.seq_lens_kv)}) must equal s_kv ({problem.s_kv})",
            )
        if (
            problem.max_total_q is not None
            and sum(runtime.seq_lens_q) > problem.max_total_q
        ):
            raise SpecError(
                f"{path}.seq_lens_q",
                f"sum ({sum(runtime.seq_lens_q)}) exceeds max_total_q ({problem.max_total_q})",
            )
        if (
            problem.max_total_kv is not None
            and sum(runtime.seq_lens_kv) > problem.max_total_kv
        ):
            raise SpecError(
                f"{path}.seq_lens_kv",
                f"sum ({sum(runtime.seq_lens_kv)}) exceeds max_total_kv ({problem.max_total_kv})",
            )
    else:
        if runtime is not None and runtime.has_lengths:
            raise SpecError(
                path, "seq_lens_q / seq_lens_kv are only allowed for layout='thd'"
            )


def _validate_fwd_request(req) -> None:
    from dispatch.attention.common import request_errors

    # When arch is left empty for later device / CLI fill, check all other
    # structural invariants against a placeholder arch and defer arch lookup.
    probe = dataclasses.replace(req, arch="gfx950") if not req.arch else req
    errors = request_errors(probe, allow_unequal_head_dims=True)
    if errors:
        raise SpecError(_fwd_error_path(errors[0]), errors[0])


def _validate_bwd_structural(problem, arch: str, algorithm: str) -> None:
    from dispatch.attention_bwd.registry import ALGORITHMS
    from kernels.common.attention_bwd_plan import attn_bwd_support
    from kernels.common.attention_bwd_unified_plan import (
        PAGE_GRANULE,
        AttnBwdUnifiedRequest,
        attn_bwd_unified_support,
    )

    if algorithm != "auto" and algorithm not in ALGORITHMS:
        raise SpecError(
            "request.bwd.algorithm",
            f"must be 'auto' or one of {ALGORITHMS}, got {algorithm!r}",
        )
    if isinstance(problem, AttnBwdUnifiedRequest):
        for name in _BWD_UNIFIED_REQUIRED:
            if getattr(problem, name) <= 0:
                raise SpecError(
                    f"request.bwd.fields.{name}",
                    f"must be positive, got {getattr(problem, name)}",
                )
        if problem.h_q % problem.h_kv != 0:
            raise SpecError(
                "request.bwd.fields.h_kv",
                f"h_q ({problem.h_q}) must be divisible by h_kv ({problem.h_kv})",
            )
        if problem.scale is not None and (
            not _is_number(problem.scale) or float(problem.scale) <= 0.0
        ):
            raise SpecError(
                "request.bwd.fields.scale", f"must be > 0, got {problem.scale!r}"
            )
        if not _is_number(problem.dropout) or not (0.0 <= float(problem.dropout) < 1.0):
            raise SpecError(
                "request.bwd.fields.dropout",
                f"must be in [0, 1), got {problem.dropout!r}",
            )
        if problem.left_bound < -1:
            raise SpecError(
                "request.bwd.fields.left_bound",
                f"must be >= -1, got {problem.left_bound}",
            )
        if problem.right_bound < -1:
            raise SpecError(
                "request.bwd.fields.right_bound",
                f"must be >= -1, got {problem.right_bound}",
            )
        # The paged geometry does not depend on the arch, so check it here: the
        # support probe below returns only its first decline, and an arch
        # decline ahead of these would hide them.
        if problem.bt_stride is not None and problem.bt_stride <= 0:
            raise SpecError(
                "request.bwd.fields.bt_stride",
                f"must be positive or null, got {problem.bt_stride}",
            )
        if problem.page % PAGE_GRANULE:
            raise SpecError(
                "request.bwd.fields.page",
                f"must be a multiple of {PAGE_GRANULE}, got {problem.page}",
            )
        if problem.max_blocks_per_seq * problem.page < problem.max_seqlen_kv:
            raise SpecError(
                "request.bwd.fields.max_blocks_per_seq",
                f"{problem.max_blocks_per_seq} pages of {problem.page} hold "
                f"{problem.max_blocks_per_seq * problem.page} keys, fewer than "
                f"max_seqlen_kv ({problem.max_seqlen_kv})",
            )
        if problem.num_seqs > 1 and problem.table_stride < problem.max_blocks_per_seq:
            raise SpecError(
                "request.bwd.fields.bt_stride",
                f"row stride {problem.table_stride} is below max_blocks_per_seq "
                f"({problem.max_blocks_per_seq}), so table rows overlap",
            )
        # As the forward and the general backward do, probe a placeholder arch
        # when none is set; resolve_request_target re-validates after the fill.
        v = attn_bwd_unified_support(problem, arch or "gfx950")
        if not v.ok and v.code in (
            "GQA_RATIO",
            "BAND_BOUND",
            "STRIDE_FORMAT",
            "SEQ_LEN_FORMAT",
            "RAGGED_FORMAT",
            "EMPTY",
            "PAGE_SIZE",
            "BLOCK_TABLE_FORMAT",
        ):
            raise SpecError("request.bwd.fields", f"{v.code}: {v.detail}")
        return

    # General AttnBwdRequest
    for name in _BWD_GENERAL_REQUIRED:
        if getattr(problem, name) <= 0:
            raise SpecError(
                f"request.bwd.fields.{name}",
                f"must be positive, got {getattr(problem, name)}",
            )
    if problem.h_q % problem.h_k != 0:
        raise SpecError(
            "request.bwd.fields.h_k",
            f"h_q ({problem.h_q}) must be divisible by h_k ({problem.h_k})",
        )
    if problem.h_q % problem.h_v != 0:
        raise SpecError(
            "request.bwd.fields.h_v",
            f"h_q ({problem.h_q}) must be divisible by h_v ({problem.h_v})",
        )
    if problem.layout not in ("dense", "thd"):
        raise SpecError(
            "request.bwd.fields.layout",
            f"must be 'dense' or 'thd', got {problem.layout!r}",
        )
    if problem.scale is not None and (
        not _is_number(problem.scale) or float(problem.scale) <= 0.0
    ):
        raise SpecError(
            "request.bwd.fields.scale", f"must be > 0, got {problem.scale!r}"
        )
    if not _is_number(problem.dropout) or not (0.0 <= float(problem.dropout) < 1.0):
        raise SpecError(
            "request.bwd.fields.dropout",
            f"must be in [0, 1), got {problem.dropout!r}",
        )
    if problem.left_bound < -1:
        raise SpecError(
            "request.bwd.fields.left_bound",
            f"must be >= -1, got {problem.left_bound}",
        )
    if problem.right_bound < -1:
        raise SpecError(
            "request.bwd.fields.right_bound",
            f"must be >= -1, got {problem.right_bound}",
        )
    if problem.tensor_alignment <= 0:
        raise SpecError(
            "request.bwd.fields.tensor_alignment",
            f"must be positive, got {problem.tensor_alignment}",
        )
    # Use attn_bwd_support on structural codes only (feature/arch declines are
    # reported by explain, not raised as SpecError on load).
    v = attn_bwd_support(problem, arch or "gfx950")
    if not v.ok and v.code in (
        "GQA_RATIO",
        "BAND_BOUND",
        "STRIDE_FORMAT",
        "SEQ_LEN_FORMAT",
        "RAGGED_FORMAT",
        "EMPTY",
    ):
        field = "h_k" if v.code == "GQA_RATIO" else "fields"
        path = (
            f"request.bwd.fields.{field}" if field != "fields" else "request.bwd.fields"
        )
        raise SpecError(path, f"{v.code}: {v.detail}")


def _check_fwd_bwd_agreement(fwd: FwdRequestEntry, bwd: BwdRequestEntry) -> None:
    from dispatch.attention.common import Alignment, AttentionBand
    from dispatch.sdpa.bind_shared import keeps_band_keys
    from kernels.common.attention_bwd_unified_plan import AttnBwdUnifiedRequest
    from rocke.numeric.sdpa_reference import window_to_hipdnn_left

    from .explain import asked_band_for_request

    fq = fwd.request
    if not fq.emit_lse:
        raise SpecError(
            "request.fwd.fields.emit_lse",
            "must be true when request.bwd is also present",
        )
    bp = bwd.request.problem
    if isinstance(bp, AttnBwdUnifiedRequest):
        pairs = (
            ("batch / num_seqs", fq.batch, bp.num_seqs),
            ("nhead_q / h_q", fq.nhead_q, bp.h_q),
            ("nhead_k / h_kv", fq.nhead_k, bp.h_kv),
            ("seqlen_q / max_seqlen_q", fq.seqlen_q, bp.max_seqlen_q),
            ("seqlen_k / max_seqlen_kv", fq.seqlen_k, bp.max_seqlen_kv),
            ("hdim_q / d_qk", fq.hdim_q, bp.d_qk),
            ("hdim_v / d_v", fq.hdim_v, bp.d_v),
            ("dtype", fq.dtype.lower(), bp.dtype.lower()),
        )
    else:
        pairs = (
            ("batch / b", fq.batch, bp.b),
            ("nhead_q / h_q", fq.nhead_q, bp.h_q),
            ("nhead_k / h_k", fq.nhead_k, bp.h_k),
            ("nhead_k / h_v", fq.nhead_k, bp.h_v),
            ("seqlen_q / s_q", fq.seqlen_q, bp.s_q),
            ("seqlen_k / s_kv", fq.seqlen_k, bp.s_kv),
            ("hdim_q / d_qk", fq.hdim_q, bp.d_qk),
            ("hdim_v / d_v", fq.hdim_v, bp.d_v),
            ("dtype", fq.dtype.lower(), bp.dtype.lower()),
        )
    for label, a, b in pairs:
        if a != b:
            raise SpecError(
                "request.bwd.fields",
                f"fwd and bwd disagree on {label}: {a!r} vs {b!r}",
            )
    if fq.arch and bwd.request.arch and fq.arch != bwd.request.arch:
        raise SpecError(
            "request.bwd.arch",
            f"fwd and bwd disagree on arch: {fq.arch!r} vs {bwd.request.arch!r}",
        )
    lengths = []
    for entry in (fwd, bwd):
        runtime = entry.runtime
        lengths.append(
            (
                (
                    runtime.seq_lens_q
                    if runtime is not None and runtime.seq_lens_q is not None
                    else (fq.seqlen_q,) * fq.batch
                ),
                (
                    runtime.seq_lens_kv
                    if runtime is not None and runtime.seq_lens_kv is not None
                    else (fq.seqlen_k,) * fq.batch
                ),
            )
        )
    for index, name in enumerate(("seq_lens_q", "seq_lens_kv")):
        if lengths[0][index] != lengths[1][index]:
            raise SpecError(
                f"request.bwd.runtime.{name}",
                f"fwd and bwd disagree on runtime.{name}",
            )

    if isinstance(bp, AttnBwdUnifiedRequest):
        left, right, bottom_right = bp.left_bound, bp.right_bound, bp.bottom_right
        sinks, softcap, qq_bias = bp.sinks, bp.softcap > 0, bp.qq_bias
        other_features = bp.other_features
    else:
        left, right, bottom_right = bp.resolved_band()
        sinks = "sinks" in bp.other_features
        softcap = "softcap" in bp.other_features
        qq_bias = "qq_bias" in bp.other_features
        other_features = tuple(
            name
            for name in bp.other_features
            if name not in ("sinks", "softcap", "qq_bias")
        )
    bwd_band = AttentionBand(
        None if left < 0 else window_to_hipdnn_left(left),
        None if right < 0 else right,
        Alignment.BOTTOM_RIGHT if bottom_right else Alignment.TOP_LEFT,
    )
    fwd_band = asked_band_for_request(fq)
    # Compare actual per-sequence bands, not maxima or physical packing.
    for sq, skv in set(zip(*lengths[0])):
        if not keeps_band_keys(fwd_band, bwd_band, sq, skv, fixed_lengths=True):
            raise SpecError(
                "request.bwd.fields",
                "fwd and bwd disagree on mask band",
            )

    semantics = (
        ("scale", fwd.scale, bp.resolved_scale()),
        ("scale_is_device_tensor", False, bp.scale_is_device_tensor),
        ("has_bias", fq.use_attn_bias, bp.has_bias),
        ("alibi", fq.use_alibi, bp.alibi),
        ("fp8", fq.use_fp8, bp.fp8),
        ("sinks", fq.use_sinks, sinks),
        ("softcap", fq.use_softcap, softcap),
        ("qq_bias", fq.use_qq_bias, qq_bias),
        ("dropout", 0.0, bp.dropout),
        ("other_features", (), other_features),
    )
    for name, a, b in semantics:
        if a != b:
            raise SpecError(
                f"request.bwd.fields.{name}",
                f"fwd and bwd disagree on {name}: {a!r} vs {b!r}",
            )
    for name in ("k_dtype", "v_dtype", "o_dtype"):
        dtype = getattr(bp, name)
        if dtype is not None and dtype.lower() != fq.dtype.lower():
            raise SpecError(
                f"request.bwd.fields.{name}",
                f"fwd and bwd disagree on {name}: {fq.dtype!r} vs {dtype!r}",
            )


# ------------------------------------------------------------------ parsing


def _parse_fwd_entry(obj: Any) -> FwdRequestEntry:
    from dispatch.attention import AttentionMaskType, AttentionRequest

    path = "request.fwd"
    m = _check_keys(
        obj,
        path,
        frozenset({"type", "scale", "fields", "runtime"}),
        required=("type", "scale", "fields"),
    )
    req_type = _check_str(m["type"], f"{path}.type")
    if req_type != "AttentionRequest":
        raise SpecError(f"{path}.type", f"must be 'AttentionRequest', got {req_type!r}")
    scale = _check_pos_number(m["scale"], f"{path}.scale")
    runtime = (
        RequestRuntime.from_json(m["runtime"], f"{path}.runtime")
        if m.get("runtime") is not None
        else None
    )

    valid_fields = {f.name: f for f in dataclasses.fields(AttentionRequest)}
    raw_fields = _check_keys(
        m["fields"],
        f"{path}.fields",
        frozenset(valid_fields),
        required=_FWD_REQUIRED,
    )
    bool_fields = {
        "use_sinks",
        "window_bottom_right",
        "use_fp8",
        "fp8_fnuz",
        "use_softcap",
        "use_alibi",
        "use_qq_bias",
        "use_attn_bias",
        "emit_lse",
        "runtime_head_dims",
        "dense_q",
        "seqused_q",
    }
    int_fields = {
        "batch",
        "nhead_q",
        "nhead_k",
        "seqlen_q",
        "seqlen_k",
        "hdim_q",
        "hdim_v",
        "sliding_window",
        "right_bound",
        "kv_block_size",
        "num_cus",
        "target_ctas",
    }
    opt_int_fields = {"window_left", "window_right", "diagonal_alignment"}
    str_fields = {
        "arch",
        "tensor_layout",
        "op",
        "dtype",
        "algorithm",
        "spec_id",
        "tuning_id",
        "layout",
        "attn_bias_dtype",
        "kv_layout",
    }

    kwargs: dict[str, Any] = {"arch": ""}
    for key, val in raw_fields.items():
        fpath = f"{path}.fields.{key}"
        if key == "mask_type":
            if not isinstance(val, str) or val not in AttentionMaskType.__members__:
                allowed = tuple(AttentionMaskType.__members__)
                raise SpecError(fpath, f"must be one of {allowed}, got {val!r}")
            kwargs[key] = AttentionMaskType[val]
        elif key == "tuning_knobs":
            if isinstance(val, Mapping):
                kwargs[key] = tuple(sorted(val.items()))
            elif isinstance(val, list):
                pairs = []
                for idx, pair in enumerate(val):
                    if (
                        not isinstance(pair, list)
                        or len(pair) != 2
                        or not isinstance(pair[0], str)
                    ):
                        raise SpecError(f"{fpath}[{idx}]", "must be [name, value]")
                    pairs.append((pair[0], pair[1]))
                kwargs[key] = tuple(pairs)
            else:
                raise SpecError(
                    fpath, f"must be an object or list of pairs, got {val!r}"
                )
        elif key in bool_fields:
            kwargs[key] = _check_bool(val, fpath)
        elif key in int_fields:
            kwargs[key] = _check_int(val, fpath)
        elif key in opt_int_fields:
            kwargs[key] = None if val is None else _check_int(val, fpath)
        elif key == "arch":
            raw_arch = _check_str(val, fpath)
            kwargs[key] = canonicalize_arch(raw_arch, fpath) if raw_arch != "" else ""
        elif key in str_fields:
            kwargs[key] = _check_str(val, fpath)
        else:
            kwargs[key] = val

    try:
        req = AttentionRequest(**kwargs)
    except (TypeError, ValueError) as exc:
        raise SpecError(_fwd_error_path(str(exc)), str(exc)) from None
    _validate_fwd_request(req)
    _validate_fwd_runtime(req, runtime)
    return FwdRequestEntry(request=req, scale=scale, runtime=runtime)


def _parse_bwd_entry(obj: Any) -> BwdRequestEntry:
    from dispatch.attention_bwd.registry import AttentionBwdRequest
    from kernels.common.attention_bwd_plan import (
        _REQ_BOOLS as GEN_BOOLS,
        _REQ_INTS as GEN_INTS,
        _REQ_OPT_INTS as GEN_OPT_INTS,
        AttnBwdRequest,
    )
    from kernels.common.attention_bwd_unified_plan import (
        _REQ_BOOLS as UNI_BOOLS,
        _REQ_INTS as UNI_INTS,
        _REQ_OPT_INTS as UNI_OPT_INTS,
        AttnBwdUnifiedRequest,
    )

    path = "request.bwd"
    m = _check_keys(
        obj,
        path,
        frozenset({"type", "arch", "algorithm", "spec_id", "fields", "runtime"}),
        required=("type", "fields"),
    )
    req_type = _check_str(m["type"], f"{path}.type")
    if req_type not in _BWD_TYPES:
        raise SpecError(
            f"{path}.type", f"must be one of {_BWD_TYPES}, got {req_type!r}"
        )
    arch = ""
    if m.get("arch") is not None:
        raw_arch = _check_str(m["arch"], f"{path}.arch")
        arch = canonicalize_arch(raw_arch, f"{path}.arch") if raw_arch != "" else ""
    algorithm = (
        _check_str(m["algorithm"], f"{path}.algorithm")
        if m.get("algorithm") is not None
        else "auto"
    )
    spec_id = (
        _check_str(m["spec_id"], f"{path}.spec_id")
        if m.get("spec_id") is not None
        else "auto"
    )
    runtime = (
        RequestRuntime.from_json(m["runtime"], f"{path}.runtime")
        if m.get("runtime") is not None
        else None
    )

    if req_type == "AttnBwdRequest":
        cls = AttnBwdRequest
        required = _BWD_GENERAL_REQUIRED
        bools = set(GEN_BOOLS)
        opt_bools = {"block_table_injective"}
        ints = set(GEN_INTS)
        opt_ints = set(GEN_OPT_INTS)
        tuple_int_fields = {
            "lse_dims",
            "lse_strides",
            "seq_len_dims",
            "ragged_offset_dims",
        }
        q_rank, kv_rank = 4, 4
    else:
        cls = AttnBwdUnifiedRequest
        required = _BWD_UNIFIED_REQUIRED
        bools = set(UNI_BOOLS)
        opt_bools = set()
        ints = set(UNI_INTS)
        opt_ints = set(UNI_OPT_INTS)
        tuple_int_fields = {"lse_dims", "lse_strides", "block_table_dims"}
        q_rank, kv_rank = 3, 4

    valid_fields = {f.name: f for f in dataclasses.fields(cls)}
    raw_fields = _check_keys(
        m["fields"],
        f"{path}.fields",
        frozenset(valid_fields),
        required=required,
    )
    kwargs: dict[str, Any] = {}
    for key, val in raw_fields.items():
        fpath = f"{path}.fields.{key}"
        if key in bools:
            kwargs[key] = _check_bool(val, fpath)
        elif key in opt_bools:
            kwargs[key] = None if val is None else _check_bool(val, fpath)
        elif key in ints:
            kwargs[key] = _check_int(val, fpath)
        elif key in opt_ints:
            kwargs[key] = None if val is None else _check_int(val, fpath)
        elif key == "scale":
            kwargs[key] = None if val is None else _check_pos_number(val, fpath)
        elif key in ("dropout", "softcap"):
            kwargs[key] = _check_nonneg_number(val, fpath)
        elif key == "strides":
            kwargs[key] = (
                None
                if val is None
                else _parse_strides_map(val, fpath, q_rank=q_rank, kv_rank=kv_rank)
            )
        elif key == "cache_dims":
            kwargs[key] = (
                None
                if val is None
                else _parse_strides_map(val, fpath, q_rank=4, kv_rank=4)
            )
        elif key in tuple_int_fields:
            kwargs[key] = _parse_int_tuple(val, fpath)
        elif key == "other_features":
            if not isinstance(val, (list, tuple)) or not all(
                isinstance(x, str) for x in val
            ):
                raise SpecError(fpath, "must be a list of strings")
            kwargs[key] = tuple(val)
        elif key.endswith("_dtype") or key in ("dtype", "layout"):
            kwargs[key] = (
                None
                if (val is None and key != "dtype" and key != "layout")
                else _check_str(val, fpath)
            )
        else:
            kwargs[key] = val

    try:
        problem = cls(**kwargs)
    except (TypeError, ValueError) as exc:
        raise SpecError(f"{path}.fields", str(exc)) from None
    _validate_bwd_structural(problem, arch, algorithm)
    _validate_bwd_runtime(problem, runtime)
    bwd_req = AttentionBwdRequest(
        problem=problem, arch=arch, algorithm=algorithm, spec_id=spec_id
    )
    return BwdRequestEntry(request=bwd_req, runtime=runtime)


# ------------------------------------------------------------------ public API


def is_request_document(obj: Any) -> bool:
    """True when decoded JSON object ``obj`` is a Form B request document."""
    return isinstance(obj, Mapping) and "request" in obj


def load_request(source: str | Path | Mapping[str, Any]) -> RequestDoc:
    """Load and validate one Form B request document from a path, JSON string or dict."""
    obj = read_spec_source(source)
    if not isinstance(obj, Mapping):
        raise SpecError("", f"must be an object, got {type(obj).__name__}")
    mixed = sorted(set(obj) & _SPEC_PROBLEM_FIELDS)
    if mixed:
        raise SpecError(
            "request",
            f"cannot be combined with spec fields ({', '.join(mixed)})",
        )
    m = _check_keys(obj, "", _TOP_ALLOWED, required=("schema_version", "request"))
    version = _check_int(m["schema_version"], "schema_version")
    if version != SCHEMA_VERSION:
        raise SpecError("schema_version", f"must be {SCHEMA_VERSION}, got {version!r}")
    req_obj = _check_keys(m["request"], "request", frozenset({"fwd", "bwd"}))
    fwd_raw = req_obj.get("fwd")
    bwd_raw = req_obj.get("bwd")
    if fwd_raw is None and bwd_raw is None:
        raise SpecError("request", "must include a 'fwd' entry, a 'bwd' entry, or both")
    fwd = _parse_fwd_entry(fwd_raw) if fwd_raw is not None else None
    bwd = _parse_bwd_entry(bwd_raw) if bwd_raw is not None else None

    inputs = None
    if m.get("inputs") is not None:
        inputs = Inputs.from_json(m["inputs"])
    return RequestDoc(
        schema_version=version,
        fwd=fwd,
        bwd=bwd,
        id=m.get("id"),
        label=m.get("label"),
        labels=m.get("labels"),
        inputs=inputs,
    )


def from_request(
    fwd: Any = None,
    bwd: Any = None,
    *,
    scale: float | None = None,
    fwd_runtime: RequestRuntime | None = None,
    bwd_runtime: RequestRuntime | None = None,
    id: str | None = None,
    label: str | None = None,
    labels: Mapping[str, Any] | None = None,
    inputs: Inputs | None = None,
) -> RequestDoc:
    """Wrap Python ``AttentionRequest`` / ``AttentionBwdRequest`` objects as a :class:`RequestDoc`."""
    from dispatch.attention import AttentionRequest
    from dispatch.attention_bwd.registry import AttentionBwdRequest

    if fwd is None and bwd is None:
        raise SpecError("request", "must pass fwd, bwd, or both")
    fwd_entry = None
    if fwd is not None:
        if not isinstance(fwd, AttentionRequest):
            raise SpecError(
                "request.fwd",
                f"expected AttentionRequest, got {type(fwd).__name__}",
            )
        if scale is None:
            raise SpecError("request.fwd.scale", "required for forward requests")
        sc = _check_pos_number(scale, "request.fwd.scale")
        _validate_fwd_request(fwd)
        _validate_fwd_runtime(fwd, fwd_runtime)
        fwd_entry = FwdRequestEntry(request=fwd, scale=sc, runtime=fwd_runtime)
    bwd_entry = None
    if bwd is not None:
        if not isinstance(bwd, AttentionBwdRequest):
            raise SpecError(
                "request.bwd",
                f"expected AttentionBwdRequest, got {type(bwd).__name__}",
            )
        _validate_bwd_structural(bwd.problem, bwd.arch, bwd.algorithm)
        _validate_bwd_runtime(bwd.problem, bwd_runtime)
        bwd_entry = BwdRequestEntry(request=bwd, runtime=bwd_runtime)
    return RequestDoc(
        fwd=fwd_entry,
        bwd=bwd_entry,
        id=id,
        label=label,
        labels=labels,
        inputs=inputs,
    )


def request_identity(doc: RequestDoc, direction: str | None = None) -> str:
    """SHA-256 (hex) of the canonical Form B JSON (disjoint from :func:`spec_identity`)."""
    canonical = json.dumps(
        doc.normalized(direction),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


def resolve_request_target(
    doc: RequestDoc,
    *,
    arch: str | None = None,
    num_cus: int | None = None,
) -> RequestDoc:
    """Fill unset ``arch`` / ``num_cus`` target fields on ``doc`` and list them in ``filled``.

    Target fields already specified in ``doc`` are preserved as given; passing a
    conflicting ``arch`` or ``num_cus`` raises :class:`SpecError`.
    """
    arg_arch = canonicalize_arch(arch, "target.arch") if arch is not None else None
    if num_cus is not None and (not _is_int(num_cus) or num_cus < 1):
        raise SpecError("target.num_cus", f"must be an integer >= 1, got {num_cus!r}")

    fwd = doc.fwd
    if fwd is not None:
        req = fwd.request
        filled = list(fwd.filled)
        new_arch = req.arch
        new_cus = req.num_cus
        if not new_arch:
            resolved = arg_arch or detected_arch()
            if resolved is None:
                raise SpecError(
                    "request.fwd.fields.arch",
                    "required without a device (set arch in request or pass arch=)",
                )
            new_arch = resolved
            if "request.fwd.fields.arch" not in filled:
                filled.append("request.fwd.fields.arch")
        elif arg_arch is not None and arg_arch != new_arch:
            raise SpecError(
                "request.fwd.fields.arch",
                f"request pins arch={new_arch!r}, conflicting with arch={arg_arch!r}",
            )
        if new_cus == 0:
            if num_cus is not None:
                new_cus = num_cus
                if "request.fwd.fields.num_cus" not in filled:
                    filled.append("request.fwd.fields.num_cus")
        elif num_cus is not None and num_cus != new_cus:
            raise SpecError(
                "request.fwd.fields.num_cus",
                f"request pins num_cus={new_cus}, conflicting with num_cus={num_cus}",
            )
        if new_arch != req.arch or new_cus != req.num_cus:
            req = dataclasses.replace(req, arch=new_arch, num_cus=new_cus)
            _validate_fwd_request(req)
        fwd = dataclasses.replace(fwd, request=req, filled=tuple(filled))

    bwd = doc.bwd
    if bwd is not None:
        req = bwd.request
        problem = req.problem
        filled = list(bwd.filled)
        new_arch = req.arch
        new_cus = problem.num_cus
        if not new_arch:
            resolved = arg_arch or detected_arch()
            if resolved is None:
                raise SpecError(
                    "request.bwd.arch",
                    "required without a device (set arch in request or pass arch=)",
                )
            new_arch = resolved
            if "request.bwd.arch" not in filled:
                filled.append("request.bwd.arch")
        elif arg_arch is not None and arg_arch != new_arch:
            raise SpecError(
                "request.bwd.arch",
                f"request pins arch={new_arch!r}, conflicting with arch={arg_arch!r}",
            )
        if new_cus is None:
            if num_cus is not None:
                new_cus = num_cus
                if "request.bwd.fields.num_cus" not in filled:
                    filled.append("request.bwd.fields.num_cus")
        elif num_cus is not None and num_cus != new_cus:
            raise SpecError(
                "request.bwd.fields.num_cus",
                f"request pins num_cus={new_cus}, conflicting with num_cus={num_cus}",
            )
        if new_cus != problem.num_cus:
            problem = dataclasses.replace(problem, num_cus=new_cus)
        if new_arch != req.arch or problem is not req.problem:
            req = dataclasses.replace(req, arch=new_arch, problem=problem)
            _validate_bwd_structural(req.problem, req.arch, req.algorithm)
        bwd = dataclasses.replace(bwd, request=req, filled=tuple(filled))

    return dataclasses.replace(doc, fwd=fwd, bwd=bwd)


def _runtime_from_spec(
    spec: AttentionSpec, direction: str, req
) -> RequestRuntime | None:
    if spec.varlen is not None:
        lens_q = tuple(spec.varlen.seq_lens_q)
        lens_kv = tuple(spec.varlen.seq_lens_kv or lens_q)
    else:
        lens_q = (int(spec.seq_len.q),) * int(spec.batch)  # type: ignore[union-attr,arg-type]
        lens_kv = (int(spec.seq_len.kv),) * int(spec.batch)  # type: ignore[union-attr,arg-type]

    if direction == "fwd":
        if spec.kv_cache is not None and spec.varlen is not None:
            layout = "paged_varlen"
            return RequestRuntime(seq_lens_q=lens_q, seq_lens_kv=lens_kv, layout=layout)
        if spec.kv_cache is not None:
            layout = "paged" if req.layout == "auto" else None
            return RequestRuntime(seq_lens_q=lens_q, seq_lens_kv=lens_kv, layout=layout)
        if spec.varlen is not None:
            layout = "ragged" if req.layout == "auto" else None
            return RequestRuntime(seq_lens_q=lens_q, seq_lens_kv=lens_kv, layout=layout)
        if spec.layout == "bhsd" and req.tensor_layout == "auto":
            return RequestRuntime(layout="bhsd")
        return None

    # Backward
    if req.paged or req.problem.layout == "thd":
        return RequestRuntime(seq_lens_q=lens_q, seq_lens_kv=lens_kv)
    return None


def request_document(
    tailored: Mapping[str, Any], *, spec: AttentionSpec | None = None
) -> dict[str, Any]:
    """Build the Form B JSON document corresponding to ``tailored`` (from :func:`.tailor.tailor`).

    ``load_request(request_document(tailor(spec)))`` produces requests equal to
    ``tailor(spec)``. Raises :class:`SpecError` for tailoring declines and for
    ``inputs.bias_key_lengths``, a padding-bias hint Form B cannot carry
    (dropping it would change the generated bias).
    """
    if not tailored:
        raise SpecError("request", "tailored mapping must not be empty")
    for direction, entry in tailored.items():
        if entry.declines:
            raise SpecError(
                f"request.{direction}",
                "cannot export declined features: " + "; ".join(entry.declines),
            )
    first = next(iter(tailored.values()))
    if spec is None:
        spec = first.spec

    fwd_entry = None
    if "fwd" in tailored:
        t = tailored["fwd"]
        rt = (
            _runtime_from_spec(spec, "fwd", t.request)
            if spec is not None
            else t.runtime
        )
        fwd_entry = FwdRequestEntry(request=t.request, scale=t.scale, runtime=rt)
    bwd_entry = None
    if "bwd" in tailored:
        t = tailored["bwd"]
        rt = (
            _runtime_from_spec(spec, "bwd", t.request)
            if spec is not None
            else t.runtime
        )
        bwd_entry = BwdRequestEntry(request=t.request, runtime=rt)

    inputs = None
    if spec is not None:
        inputs = spec.inputs
    elif first.doc is not None:
        inputs = first.doc.inputs
    if inputs is not None and inputs.bias_key_lengths is not None:
        raise SpecError(
            "inputs.bias_key_lengths",
            "cannot export the padding-bias hint: Form B inputs carry seed and "
            "std only, and dropping it would change the generated bias",
        )

    doc = RequestDoc(
        fwd=fwd_entry,
        bwd=bwd_entry,
        id=spec.id if spec is not None else (first.doc.id if first.doc else None),
        label=(
            spec.label if spec is not None else (first.doc.label if first.doc else None)
        ),
        labels=(
            spec.labels
            if spec is not None
            else (first.doc.labels if first.doc else None)
        ),
        inputs=inputs,
    )
    return doc.to_json()
