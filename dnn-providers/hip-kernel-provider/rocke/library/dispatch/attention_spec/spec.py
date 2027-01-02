# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""``AttentionSpec``: the user-facing description of one attention problem.

A user writes a small JSON spec (only the fields that define the problem) and rocKE
tailors the internal request (``AttentionRequest``, ``AttnBwdRequest``, ...) from
it. This module owns the format only: loading, validation, defaults, the canonical
form and the identity hash. It imports only the standard library and the shipped
``rocke`` platform package (for the arch canonicalizer), never ``dispatch``,
``kernels`` or ``torch``, so it can later move into ``rocke`` unchanged (a test
enforces this).

The format is documented in ``README.md`` beside this file and described for
editors by ``schema_v1.json``; this module is the authority. A test checks that the
schema's field names, required fields, enums, constants and defaults match it.

One meaning has one spelling once a spec is constructed:

- ``heads.kv``, ``seq_len.kv``, ``head_dim.v``, ``varlen.seq_lens_kv``,
  ``kv_cache.page_size`` and ``mask.align`` are filled with their defaults;
- a ``sliding_window`` mask that bounds only the right side at 0 is ``causal``, and
  one that bounds nothing is ``none``;
- an off feature is ``None``: ``kv_cache`` with ``paged: false``, ``fp8`` with
  ``kv: false``, ``dropout`` with ``p: 0`` and an empty ``target``.

``scale`` keeps what the user wrote (``None`` when unset), because its default is
derived from ``head_dim``; :attr:`AttentionSpec.softmax_scale` resolves it.

Validation errors are :class:`SpecError` and name the JSON path of the offending
field, e.g. ``mask.left: must be >= 1``.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Mapping

from rocke.core.arch.target import base_arch_from_target_id, parse_target_id

__all__ = [
    "ALIGNMENTS",
    "BIAS_BROADCASTS",
    "BIAS_DTYPES",
    "DEFAULT_ALIGN",
    "DEFAULT_LAYOUT",
    "DEFAULT_PAGE_SIZE",
    "DIRECTIONS",
    "DTYPES",
    "LAYOUTS",
    "MASK_TYPES",
    "SCHEMA_VERSION",
    "SPEC_LIST_SCHEMA",
    "AttentionSpec",
    "Bias",
    "BwdBlock",
    "Dropout",
    "Expert",
    "Fp8",
    "FwdBlock",
    "HeadDim",
    "Heads",
    "Inputs",
    "KvCache",
    "Mask",
    "SeqLen",
    "SpecError",
    "SpecList",
    "Strides",
    "Target",
    "Varlen",
    "canonicalize_arch",
    "check_json_value",
    "decode_spec_json",
    "deep_merge_spec",
    "load_spec",
    "load_spec_list",
    "read_spec_source",
    "spec_identity",
    "under_path",
    "validate_spec_list_envelope",
]

SCHEMA_VERSION = 1
SPEC_LIST_SCHEMA = "rocke_attention_specs/v1"

DTYPES = ("fp16", "bf16")
BIAS_DTYPES = ("fp32", "fp16", "bf16")
LAYOUTS = ("bshd", "bhsd", "packed_qkv")
MASK_TYPES = ("none", "causal", "sliding_window")
ALIGNMENTS = ("top_left", "bottom_right")
BIAS_BROADCASTS = ("full", "per_batch", "per_head", "shared")
DIRECTIONS = ("fwd", "bwd")
STRIDE_OPERANDS = ("q", "k", "v", "o")

DEFAULT_LAYOUT = "bshd"
DEFAULT_ALIGN = "bottom_right"
DEFAULT_PAGE_SIZE = 16

# Keys that are valid only inside a direction block, for a better message when a
# user writes one at the top level.
_DIRECTION_KEYS = {"lse": "fwd", "deterministic": "bwd", "dbias": "bwd"}

# Excluded from normalized() and so from spec_identity(): they never change the
# computation.
_NON_PROBLEM_FIELDS = ("expert", "id", "label", "labels", "inputs")


def canonicalize_arch(value: Any, path: str = "arch") -> str:
    """Validate a gfx target ID with the platform parser and return its base arch."""
    raw = _str(value, path).strip().lower()
    try:
        parse_target_id(raw)
    except ValueError:
        raise SpecError(path, f"must be a gfx arch name, got {value!r}") from None
    return base_arch_from_target_id(raw)


# --------------------------------------------------------------------------- errors


def _join(prefix: str, path: str) -> str:
    if not prefix:
        return path
    if not path:
        return prefix
    if path.startswith("["):
        return prefix + path
    return f"{prefix}.{path}"


class SpecError(ValueError):
    """An invalid spec. ``path`` is the JSON path of the field at fault ("" = whole spec)."""

    def __init__(self, path: str, message: str) -> None:
        self.path = path
        self.message = message
        super().__init__(f"{path}: {message}" if path else message)

    def under(self, prefix: str) -> SpecError:
        """The same error, with ``prefix`` prepended to its path."""
        return SpecError(_join(prefix, self.path), self.message)


class _Under:
    """``with _Under("heads"):`` re-raises a SpecError with its path under ``heads``."""

    def __init__(self, prefix: str) -> None:
        self.prefix = prefix

    def __enter__(self) -> None:
        return None

    def __exit__(self, exc_type, exc, tb) -> bool:
        if isinstance(exc, SpecError):
            raise exc.under(self.prefix) from None
        return False


# ----------------------------------------------------------------- value checkers


def _int(value: object, path: str, minimum: int | None = None) -> int:
    # bool is an int subclass, and a JSON 128.0 is a float: both are malformed here.
    if isinstance(value, bool) or not isinstance(value, int):
        raise SpecError(path, f"must be an integer, got {value!r}")
    if minimum is not None and value < minimum:
        raise SpecError(path, f"must be >= {minimum}, got {value}")
    return value


def _number(value: object, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SpecError(path, f"must be a number, got {value!r}")
    if not math.isfinite(value):
        raise SpecError(path, f"must be finite, got {value!r}")
    return float(value)


def _bool(value: object, path: str) -> bool:
    if not isinstance(value, bool):
        raise SpecError(path, f"must be true or false, got {value!r}")
    return value


def _str(value: object, path: str) -> str:
    if not isinstance(value, str) or not value:
        raise SpecError(path, f"must be a non-empty string, got {value!r}")
    return value


def _choice(value: object, choices: tuple[str, ...], path: str) -> str:
    if value not in choices:
        raise SpecError(path, f"must be one of {list(choices)}, got {value!r}")
    return value  # type: ignore[return-value]


def _int_list(value: object, path: str, minimum: int) -> tuple[int, ...]:
    if not isinstance(value, (list, tuple)) or not value:
        raise SpecError(path, f"must be a non-empty list of integers, got {value!r}")
    return tuple(_int(v, f"{path}[{i}]", minimum) for i, v in enumerate(value))


def _json_value(value: object, path: str) -> Any:
    """A deep copy of ``value``, which must be plain JSON (objects keyed by strings)."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, (int, float)):
        _number(value, path)
        return value
    if isinstance(value, (list, tuple)):
        return [_json_value(v, f"{path}[{i}]") for i, v in enumerate(value)]
    if isinstance(value, Mapping):
        out = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise SpecError(path, f"object keys must be strings, got {k!r}")
            out[k] = _json_value(v, _join(path, k))
        return out
    raise SpecError(path, f"must be plain JSON, got {type(value).__name__}")


def _object(
    value: object,
    path: str,
    allowed: tuple[str, ...],
    required: tuple[str, ...] = (),
) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise SpecError(path, f"must be an object, got {value!r}")
    for key in value:
        if key not in allowed:
            raise SpecError(
                _join(path, str(key)),
                f"unknown field (allowed: {', '.join(allowed)})",
            )
    for key in required:
        if value.get(key) is None:
            raise SpecError(_join(path, key), "required")
    return value


def _field_names(cls: type) -> tuple[str, ...]:
    return tuple(f.name for f in fields(cls))


def _set(obj: object, name: str, value: object) -> None:
    object.__setattr__(obj, name, value)


# ------------------------------------------------------------------- sub-records


@dataclass(frozen=True)
class Heads:
    """Head counts. ``kv`` defaults to ``q`` (MHA); ``q`` must be a multiple of ``kv``."""

    q: int
    kv: int | None = None

    def __post_init__(self) -> None:
        _int(self.q, "q", 1)
        if self.kv is None:
            _set(self, "kv", self.q)
        _int(self.kv, "kv", 1)
        if self.q % self.kv:
            raise SpecError(
                "q", f"must be a multiple of heads.kv ({self.kv}), got {self.q}"
            )

    @classmethod
    def from_json(cls, obj: object) -> Heads:
        return cls(**_object(obj, "", _field_names(cls), required=("q",)))

    def to_json(self) -> dict[str, Any]:
        return {"q": self.q, "kv": self.kv}


@dataclass(frozen=True)
class HeadDim:
    """Head dims. ``v`` defaults to ``qk``. JSON: an int, or ``{"qk": ..., "v": ...}``."""

    qk: int
    v: int | None = None

    def __post_init__(self) -> None:
        _int(self.qk, "qk", 1)
        if self.v is None:
            _set(self, "v", self.qk)
        _int(self.v, "v", 1)

    @classmethod
    def from_json(cls, obj: object) -> HeadDim:
        if isinstance(obj, int) and not isinstance(obj, bool):
            return cls(qk=obj)
        return cls(**_object(obj, "", _field_names(cls), required=("qk",)))

    def to_json(self) -> int | dict[str, int]:
        return self.qk if self.v == self.qk else {"qk": self.qk, "v": self.v}


@dataclass(frozen=True)
class SeqLen:
    """Uniform sequence lengths for every batch entry. ``kv`` defaults to ``q``."""

    q: int
    kv: int | None = None

    def __post_init__(self) -> None:
        _int(self.q, "q", 1)
        if self.kv is None:
            _set(self, "kv", self.q)
        _int(self.kv, "kv", 1)

    @classmethod
    def from_json(cls, obj: object) -> SeqLen:
        return cls(**_object(obj, "", _field_names(cls), required=("q",)))

    def to_json(self) -> dict[str, int]:
        return {"q": self.q, "kv": self.kv}


@dataclass(frozen=True)
class Varlen:
    """Per-sequence lengths; the batch is their count. ``seq_lens_kv`` defaults to ``seq_lens_q``."""

    seq_lens_q: tuple[int, ...]
    seq_lens_kv: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        _set(self, "seq_lens_q", _int_list(self.seq_lens_q, "seq_lens_q", 1))
        if self.seq_lens_kv is None:
            _set(self, "seq_lens_kv", self.seq_lens_q)
        _set(self, "seq_lens_kv", _int_list(self.seq_lens_kv, "seq_lens_kv", 1))
        if len(self.seq_lens_kv) != len(self.seq_lens_q):
            raise SpecError(
                "seq_lens_kv",
                f"must have one entry per sequence ({len(self.seq_lens_q)}), "
                f"got {len(self.seq_lens_kv)}",
            )

    @property
    def batch(self) -> int:
        return len(self.seq_lens_q)

    @property
    def max_q(self) -> int:
        return max(self.seq_lens_q)

    @property
    def max_kv(self) -> int:
        return max(self.seq_lens_kv)

    @property
    def total_q(self) -> int:
        return sum(self.seq_lens_q)

    @property
    def total_kv(self) -> int:
        return sum(self.seq_lens_kv)

    @classmethod
    def from_json(cls, obj: object) -> Varlen:
        return cls(**_object(obj, "", _field_names(cls), required=("seq_lens_q",)))

    def to_json(self) -> dict[str, list[int]]:
        return {
            "seq_lens_q": list(self.seq_lens_q),
            "seq_lens_kv": list(self.seq_lens_kv),
        }


@dataclass(frozen=True)
class Strides:
    """Explicit element strides per operand, each in logical (batch, head, seq, dim) order."""

    q: tuple[int, ...]
    k: tuple[int, ...]
    v: tuple[int, ...]
    o: tuple[int, ...]

    def __post_init__(self) -> None:
        for name in STRIDE_OPERANDS:
            value = getattr(self, name)
            if not isinstance(value, (list, tuple)) or len(value) != 4:
                raise SpecError(name, f"must be 4 strides (b, h, s, d), got {value!r}")
            _set(
                self,
                name,
                tuple(_int(s, f"{name}[{i}]", 0) for i, s in enumerate(value)),
            )

    @classmethod
    def from_json(cls, obj: object) -> Strides:
        return cls(**_object(obj, "", STRIDE_OPERANDS, required=STRIDE_OPERANDS))

    def to_json(self) -> dict[str, list[int]]:
        return {name: list(getattr(self, name)) for name in STRIDE_OPERANDS}


@dataclass(frozen=True)
class Mask:
    """The attention mask, in hipDNN's band vocabulary.

    - ``none``: every query sees every key.
    - ``causal``: a query sees the keys up to its diagonal. ``align`` places the
      diagonal: ``bottom_right`` (default) ends it at the last key, so the last query
      sees every key (the only meaningful choice for decode); ``top_left`` starts
      it at the first key. The two agree when ``seq_len.q == seq_len.kv``.
    - ``sliding_window``: query ``i`` sees the ``left`` keys ending at its diagonal
      (the diagonal included) plus ``right`` keys after it. ``None`` leaves that
      side unbounded. In JSON ``left`` must be written (``null`` = unbounded), and
      an absent ``right`` is 0.

    Prefer the factories :meth:`causal` and :meth:`sliding_window` in Python.
    """

    type: str = "none"
    left: int | None = None
    right: int | None = None
    align: str | None = None

    def __post_init__(self) -> None:
        _choice(self.type, MASK_TYPES, "type")
        if self.type != "sliding_window":
            for name in ("left", "right"):
                if getattr(self, name) is not None:
                    raise SpecError(name, f"only a sliding_window mask takes {name}")
        if self.type == "none":
            if self.align is not None:
                raise SpecError("align", "a 'none' mask has no diagonal to align")
            return
        if self.align is None:
            _set(self, "align", DEFAULT_ALIGN)
        _choice(self.align, ALIGNMENTS, "align")
        if self.type == "causal":
            return
        if self.left is not None:
            _int(self.left, "left", 1)
        if self.right is not None:
            _int(self.right, "right", 0)
        # One meaning, one spelling: an unbounded band is no mask, and a band
        # bounded only at the diagonal is causal.
        if self.left is None and self.right is None:
            _set(self, "type", "none")
            _set(self, "align", None)
        elif self.left is None and self.right == 0:
            _set(self, "type", "causal")
            _set(self, "right", None)

    @classmethod
    def causal(cls, align: str = DEFAULT_ALIGN) -> Mask:
        return cls("causal", align=align)

    @classmethod
    def sliding_window(
        cls, left: int | None, right: int | None = 0, align: str = DEFAULT_ALIGN
    ) -> Mask:
        return cls("sliding_window", left=left, right=right, align=align)

    @classmethod
    def from_json(cls, obj: object) -> Mask:
        if isinstance(obj, str):
            if obj == "sliding_window":
                raise SpecError("", "a sliding_window mask needs an object with 'left'")
            return cls(_choice(obj, MASK_TYPES, ""))
        kwargs = dict(_object(obj, "", _field_names(cls), required=("type",)))
        if kwargs["type"] == "sliding_window":
            # left must be written (null = unbounded), so a window never silently
            # turns into causal; right defaults to 0.
            if "left" not in kwargs:
                raise SpecError(
                    "left", "required for a sliding_window (null = unbounded)"
                )
            kwargs.setdefault("right", 0)
        return cls(**kwargs)

    def to_json(self) -> str | dict[str, Any]:
        if self.type == "none":
            return "none"
        if self.type == "causal":
            return (
                "causal"
                if self.align == DEFAULT_ALIGN
                else {"type": "causal", "align": self.align}
            )
        return {
            "type": self.type,
            "left": self.left,
            "right": self.right,
            "align": self.align,
        }


@dataclass(frozen=True)
class KvCache:
    """Paged K/V. ``page_size`` (default 16) is only meaningful when ``paged``."""

    paged: bool = False
    page_size: int | None = None

    def __post_init__(self) -> None:
        _bool(self.paged, "paged")
        if not self.paged:
            if self.page_size is not None:
                raise SpecError("page_size", "only meaningful when paged is true")
            return
        if self.page_size is None:
            _set(self, "page_size", DEFAULT_PAGE_SIZE)
        _int(self.page_size, "page_size", 1)

    @classmethod
    def from_json(cls, obj: object) -> KvCache:
        return cls(**_object(obj, "", _field_names(cls)))

    def to_json(self) -> dict[str, Any]:
        return {"paged": self.paged, "page_size": self.page_size}


@dataclass(frozen=True)
class Bias:
    """An additive bias on the scores. ``broadcast`` names its shape:

    ``full`` = ``[B, H, Sq, Skv]``, ``per_batch`` = ``[B, 1, Sq, Skv]``,
    ``per_head`` = ``[1, H, Sq, Skv]``, ``shared`` = ``[1, 1, Sq, Skv]``.
    ``dtype`` is ``fp32`` (default) or the spec's own dtype.
    """

    broadcast: str = "full"
    dtype: str = "fp32"

    def __post_init__(self) -> None:
        _choice(self.broadcast, BIAS_BROADCASTS, "broadcast")
        _choice(self.dtype, BIAS_DTYPES, "dtype")

    @classmethod
    def from_json(cls, obj: object) -> Bias:
        return cls(**_object(obj, "", _field_names(cls)))

    def to_json(self) -> dict[str, str]:
        return {"broadcast": self.broadcast, "dtype": self.dtype}


@dataclass(frozen=True)
class Dropout:
    """Attention dropout with probability ``p`` in ``[0, 1)``."""

    p: float

    def __post_init__(self) -> None:
        p = _number(self.p, "p")
        if not 0.0 <= p < 1.0:
            raise SpecError("p", f"must be in [0, 1), got {self.p}")
        _set(self, "p", p)

    @classmethod
    def from_json(cls, obj: object) -> Dropout:
        return cls(**_object(obj, "", _field_names(cls), required=("p",)))

    def to_json(self) -> dict[str, float]:
        return {"p": self.p}


@dataclass(frozen=True)
class Fp8:
    """FP8 storage. ``kv``: K and V are FP8 (FNUZ vs OCP follows the arch)."""

    kv: bool = False

    def __post_init__(self) -> None:
        _bool(self.kv, "kv")

    @classmethod
    def from_json(cls, obj: object) -> Fp8:
        return cls(**_object(obj, "", _field_names(cls)))

    def to_json(self) -> dict[str, bool]:
        return {"kv": self.kv}


@dataclass(frozen=True)
class FwdBlock:
    """Present = run forward. ``lse``: also write the log-sum-exp of each row."""

    lse: bool = False

    def __post_init__(self) -> None:
        _bool(self.lse, "lse")

    @classmethod
    def from_json(cls, obj: object) -> FwdBlock:
        return cls(**_object(obj, "", _field_names(cls)))

    def to_json(self) -> dict[str, bool]:
        return {"lse": True} if self.lse else {}


@dataclass(frozen=True)
class BwdBlock:
    """Present = run backward. ``dbias`` needs a ``bias``."""

    deterministic: bool = False
    dbias: bool = False

    def __post_init__(self) -> None:
        _bool(self.deterministic, "deterministic")
        _bool(self.dbias, "dbias")

    @classmethod
    def from_json(cls, obj: object) -> BwdBlock:
        return cls(**_object(obj, "", _field_names(cls)))

    def to_json(self) -> dict[str, bool]:
        return {name: True for name in _field_names(type(self)) if getattr(self, name)}


@dataclass(frozen=True)
class Target:
    """The device. Needed for GPU-less explain, CPU tests and reproducible benchmarks;
    tailoring detects it when absent. ``arch`` is stored canonical, exactly as
    ``dispatch.attention.common.canonical_arch`` would store it (``GFX950:sramecc+``
    → ``gfx950``, ``gfx1250-strict`` → ``gfx1250``)."""

    arch: str | None = None
    num_cus: int | None = None

    def __post_init__(self) -> None:
        if self.arch is not None:
            _set(self, "arch", canonicalize_arch(self.arch, "arch"))
        if self.num_cus is not None:
            _int(self.num_cus, "num_cus", 1)

    @classmethod
    def from_json(cls, obj: object) -> Target:
        return cls(**_object(obj, "", _field_names(cls)))

    def to_json(self) -> dict[str, Any]:
        return {
            k: v
            for k, v in (("arch", self.arch), ("num_cus", self.num_cus))
            if v is not None
        }


@dataclass(frozen=True)
class Expert:
    """Kernel-selection pins, for benchmarks only. Never part of the spec's identity."""

    algorithm: str | None = None
    spec_id: str | None = None
    tuning_id: str | None = None
    knobs: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        for name in ("algorithm", "spec_id", "tuning_id"):
            if getattr(self, name) is not None:
                _str(getattr(self, name), name)
        if self.knobs is not None:
            if not isinstance(self.knobs, Mapping):
                raise SpecError("knobs", f"must be an object, got {self.knobs!r}")
            _set(self, "knobs", _json_value(self.knobs, "knobs"))

    @classmethod
    def from_json(cls, obj: object) -> Expert:
        return cls(**_object(obj, "", _field_names(cls)))

    def to_json(self) -> dict[str, Any]:
        return {
            name: copy.deepcopy(getattr(self, name))
            for name in _field_names(type(self))
            if getattr(self, name) is not None
        }


# The random inputs whose standard deviation ``inputs.std`` can set.
INPUT_STD_NAMES = ("q", "k", "v", "do", "sinks")


@dataclass(frozen=True)
class Inputs:
    """Data-generation hints for benchmarks. Never part of the spec's identity.

    ``seed`` seeds the random inputs; ``bias_key_lengths`` gives, per batch entry,
    how many keys a padding bias leaves unmasked; ``std`` sets the standard
    deviation of named random inputs (:data:`INPUT_STD_NAMES`), the rest keeping
    their defaults. Data-dependent kernels (a lazy softmax rescale skips work
    while the running maximum barely moves) time differently on other
    distributions.
    """

    seed: int | None = None
    bias_key_lengths: tuple[int, ...] | None = None
    std: Mapping[str, float] | None = None

    def __post_init__(self) -> None:
        if self.seed is not None:
            _int(self.seed, "seed", 0)
        if self.std is not None:
            if not isinstance(self.std, Mapping) or not self.std:
                raise SpecError("std", f"must be a non-empty object, got {self.std!r}")
            std = {}
            for name, value in self.std.items():
                if name not in INPUT_STD_NAMES:
                    raise SpecError(
                        f"std.{name}",
                        f"not a random input ({', '.join(INPUT_STD_NAMES)})",
                    )
                if _number(value, f"std.{name}") <= 0:
                    raise SpecError(f"std.{name}", f"must be > 0, got {value!r}")
                std[name] = float(value)
            _set(self, "std", dict(sorted(std.items())))
        if self.bias_key_lengths is not None:
            _set(
                self,
                "bias_key_lengths",
                _int_list(self.bias_key_lengths, "bias_key_lengths", 0),
            )

    @classmethod
    def from_json(cls, obj: object) -> Inputs:
        return cls(**_object(obj, "", _field_names(cls)))

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.seed is not None:
            out["seed"] = self.seed
        if self.bias_key_lengths is not None:
            out["bias_key_lengths"] = list(self.bias_key_lengths)
        if self.std is not None:
            out["std"] = dict(self.std)
        return out


# ------------------------------------------------------------------- the spec


@dataclass(frozen=True, eq=True)
class AttentionSpec:
    """One attention problem plus the directions to run (see the module docstring).

    Construct from JSON with :func:`load_spec`; direct construction runs the same
    validation. Exactly one shape form is given: ``batch`` + ``seq_len``, or
    ``varlen``.
    """

    dtype: str
    heads: Heads
    head_dim: HeadDim
    schema_version: int = SCHEMA_VERSION
    batch: int | None = None
    seq_len: SeqLen | None = None
    varlen: Varlen | None = None
    layout: str | Strides = DEFAULT_LAYOUT
    scale: float | None = None
    mask: Mask = field(default_factory=Mask)
    kv_cache: KvCache | None = None
    bias: Bias | None = None
    alibi: bool = False
    softcap: float | None = None
    sinks: bool = False
    dropout: Dropout | None = None
    fp8: Fp8 | None = None
    fwd: FwdBlock | None = None
    bwd: BwdBlock | None = None
    target: Target | None = None
    expert: Expert | None = None
    id: str | None = None
    label: str | None = None
    labels: Mapping[str, Any] | None = None
    inputs: Inputs | None = None

    def __post_init__(self) -> None:
        _int(self.schema_version, "schema_version")
        if self.schema_version != SCHEMA_VERSION:
            raise SpecError(
                "schema_version",
                f"must be {SCHEMA_VERSION}, got {self.schema_version!r}",
            )
        _choice(self.dtype, DTYPES, "dtype")
        self._check_records()
        self._check_shape()
        self._check_layout()
        self._check_features()
        if self.fwd is None and self.bwd is None:
            raise SpecError("", "a spec needs a 'fwd' block, a 'bwd' block, or both")
        for name in ("id", "label"):
            if getattr(self, name) is not None:
                _str(getattr(self, name), name)
        if self.labels is not None:
            if not isinstance(self.labels, Mapping):
                raise SpecError("labels", f"must be an object, got {self.labels!r}")
            _set(self, "labels", _json_value(self.labels, "labels"))

    def _check_records(self) -> None:
        for name in ("heads", "head_dim"):
            if getattr(self, name) is None:
                raise SpecError(name, "required")
        if self.mask is None:
            _set(self, "mask", Mask())
        typed = {
            "heads": Heads,
            "head_dim": HeadDim,
            "seq_len": SeqLen,
            "varlen": Varlen,
            "mask": Mask,
            "kv_cache": KvCache,
            "bias": Bias,
            "dropout": Dropout,
            "fp8": Fp8,
            "fwd": FwdBlock,
            "bwd": BwdBlock,
            "target": Target,
            "expert": Expert,
            "inputs": Inputs,
        }
        for name, cls in typed.items():
            value = getattr(self, name)
            if value is not None and not isinstance(value, cls):
                raise SpecError(name, f"must be a {cls.__name__}, got {value!r}")
        # Off features have one spelling: None.
        if self.kv_cache is not None and not self.kv_cache.paged:
            _set(self, "kv_cache", None)
        if self.fp8 is not None and not self.fp8.kv:
            _set(self, "fp8", None)
        if self.dropout is not None and self.dropout.p == 0.0:
            _set(self, "dropout", None)
        if self.target is not None and self.target == Target():
            _set(self, "target", None)

    def _check_shape(self) -> None:
        if self.varlen is not None:
            for name in ("batch", "seq_len"):
                if getattr(self, name) is not None:
                    raise SpecError(name, "cannot be combined with varlen")
        else:
            if self.batch is None:
                raise SpecError("batch", "required (or give varlen)")
            if self.seq_len is None:
                raise SpecError("seq_len", "required (or give varlen)")
            _int(self.batch, "batch", 1)

    def _check_layout(self) -> None:
        if isinstance(self.layout, Strides):
            if self.varlen is not None:
                raise SpecError(
                    "layout", "explicit strides cannot be combined with varlen"
                )
            return
        _choice(self.layout, LAYOUTS, "layout")
        if self.varlen is not None and self.layout != "bshd":
            raise SpecError(
                "layout",
                "varlen tokens are packed token-major ([total, heads, dim]); only 'bshd' applies",
            )
        if self.layout == "packed_qkv":
            if self.heads.kv != self.heads.q:
                raise SpecError("layout", "packed_qkv needs heads.kv == heads.q")
            if self.head_dim.v != self.head_dim.qk:
                raise SpecError("layout", "packed_qkv needs head_dim.v == head_dim.qk")
            if self.seq_len is not None and self.seq_len.kv != self.seq_len.q:
                raise SpecError("layout", "packed_qkv needs seq_len.kv == seq_len.q")
            if self.kv_cache is not None:
                raise SpecError(
                    "layout", "packed_qkv cannot be combined with a paged kv_cache"
                )

    def _check_features(self) -> None:
        if self.scale is not None:
            scale = _number(self.scale, "scale")
            if scale <= 0.0:
                raise SpecError("scale", f"must be > 0, got {self.scale}")
            _set(self, "scale", scale)
        if self.softcap is not None:
            softcap = _number(self.softcap, "softcap")
            if softcap <= 0.0:
                raise SpecError(
                    "softcap", f"must be > 0 (omit it to disable), got {self.softcap}"
                )
            _set(self, "softcap", softcap)
        _bool(self.alibi, "alibi")
        _bool(self.sinks, "sinks")
        if self.bias is not None and self.bias.dtype not in ("fp32", self.dtype):
            raise SpecError(
                "bias.dtype",
                f"must be 'fp32' or the spec dtype ({self.dtype!r}), got {self.bias.dtype!r}",
            )
        if self.bwd is not None and self.bwd.dbias and self.bias is None:
            raise SpecError("bwd.dbias", "needs a bias")
        if self.inputs is not None and self.inputs.bias_key_lengths is not None:
            if self.bias is None:
                raise SpecError("inputs.bias_key_lengths", "needs a bias")
            if len(self.inputs.bias_key_lengths) != self.batch_size:
                raise SpecError(
                    "inputs.bias_key_lengths",
                    f"must have one entry per batch entry ({self.batch_size}), "
                    f"got {len(self.inputs.bias_key_lengths)}",
                )

    # ---- derived facts -------------------------------------------------------

    @property
    def batch_size(self) -> int:
        return self.varlen.batch if self.varlen is not None else self.batch  # type: ignore[return-value]

    @property
    def max_seq_q(self) -> int:
        return self.varlen.max_q if self.varlen is not None else self.seq_len.q  # type: ignore[union-attr]

    @property
    def max_seq_kv(self) -> int:
        return self.varlen.max_kv if self.varlen is not None else self.seq_len.kv  # type: ignore[union-attr,return-value]

    @property
    def fixed_lengths(self) -> bool:
        """Every sequence is exactly ``max_seq_q`` x ``max_seq_kv`` long: no
        varlen lengths and no KV cache (a paged cache's per-sequence context is
        a runtime length). Only then do top-left and bottom-right alignment
        keep the same keys on a square problem."""
        return self.varlen is None and self.kv_cache is None

    @property
    def softmax_scale(self) -> float:
        """``scale`` if given, else 1/sqrt(head_dim.qk)."""
        return (
            self.scale if self.scale is not None else 1.0 / math.sqrt(self.head_dim.qk)
        )

    @property
    def directions(self) -> tuple[str, ...]:
        """The directions this spec runs, in execution order."""
        return tuple(d for d in DIRECTIONS if getattr(self, d) is not None)

    # ---- JSON ----------------------------------------------------------------

    @classmethod
    def from_json(cls, obj: object) -> AttentionSpec:
        """Parse a decoded JSON object. Unknown keys and wrong types raise SpecError."""
        if isinstance(obj, Mapping):
            for key, block in _DIRECTION_KEYS.items():
                if key in obj:
                    raise SpecError(key, f"belongs inside the '{block}' block")
        obj = _object(
            obj,
            "",
            _field_names(cls),
            required=("schema_version", "dtype", "heads", "head_dim"),
        )
        parsers = {
            "heads": Heads.from_json,
            "head_dim": HeadDim.from_json,
            "seq_len": SeqLen.from_json,
            "varlen": Varlen.from_json,
            "mask": Mask.from_json,
            "kv_cache": KvCache.from_json,
            "bias": Bias.from_json,
            "dropout": Dropout.from_json,
            "fp8": Fp8.from_json,
            "fwd": FwdBlock.from_json,
            "bwd": BwdBlock.from_json,
            "target": Target.from_json,
            "expert": Expert.from_json,
            "inputs": Inputs.from_json,
        }
        kwargs: dict[str, Any] = {}
        for key, value in obj.items():
            # A null field is an absent field (that is how a spec list removes a
            # default, e.g. "bwd": null).
            if value is None:
                continue
            if key in parsers:
                with _Under(key):
                    value = parsers[key](value)
            elif key == "layout" and isinstance(value, Mapping):
                with _Under(key):
                    value = _object(value, "", ("strides",), required=("strides",))
                    with _Under("strides"):
                        value = Strides.from_json(value["strides"])
            kwargs[key] = value
        return cls(**kwargs)

    def to_json(self) -> dict[str, Any]:
        """A JSON object that :func:`load_spec` turns back into an equal spec.

        Defaults are written out; off features are omitted.
        """
        out: dict[str, Any] = {
            "schema_version": self.schema_version,
            "dtype": self.dtype,
            "heads": self.heads.to_json(),
            "head_dim": self.head_dim.to_json(),
        }
        if self.varlen is not None:
            out["varlen"] = self.varlen.to_json()
        else:
            out["batch"] = self.batch
            out["seq_len"] = self.seq_len.to_json()  # type: ignore[union-attr]
        out["layout"] = (
            {"strides": self.layout.to_json()}
            if isinstance(self.layout, Strides)
            else self.layout
        )
        if self.scale is not None:
            out["scale"] = self.scale
        out["mask"] = self.mask.to_json()
        for name in ("kv_cache", "bias", "dropout", "fp8"):
            value = getattr(self, name)
            if value is not None:
                out[name] = value.to_json()
        for name in ("alibi", "sinks"):
            if getattr(self, name):
                out[name] = True
        if self.softcap is not None:
            out["softcap"] = self.softcap
        for name in ("fwd", "bwd", "target", "expert"):
            value = getattr(self, name)
            if value is not None:
                out[name] = value.to_json()
        for name in ("id", "label"):
            if getattr(self, name) is not None:
                out[name] = getattr(self, name)
        if self.labels is not None:
            out["labels"] = copy.deepcopy(self.labels)
        if self.inputs is not None:
            out["inputs"] = self.inputs.to_json()
        return out

    def normalized(self, direction: str | None = None) -> dict[str, Any]:
        """The canonical problem: the cache and equality key.

        :meth:`to_json` with ``scale`` resolved and ``expert``, ``id``, ``label``,
        ``labels`` and ``inputs`` dropped. ``target`` stays: routing depends on the
        arch and CU count. When the spec also runs backward, the forward block
        records ``lse: true``, because backward needs it and the forward then writes
        it. With ``direction``, only that direction's block is kept, so a
        direction's identity does not change when the other direction is added to
        or removed from the spec (beyond that forced LSE).
        """
        out = self.to_json()
        for name in _NON_PROBLEM_FIELDS:
            out.pop(name, None)
        out["scale"] = self.softmax_scale
        if self.fwd is not None and self.bwd is not None:
            out["fwd"] = {"lse": True}
        if direction is not None:
            _choice(direction, DIRECTIONS, "direction")
            if getattr(self, direction) is None:
                raise SpecError(direction, "this spec does not run that direction")
            for other in DIRECTIONS:
                if other != direction:
                    out.pop(other, None)
        return out

    def __hash__(self) -> int:
        return hash(json.dumps(self.to_json(), sort_keys=True))


def spec_identity(spec: AttentionSpec, direction: str | None = None) -> str:
    """SHA-256 (hex) of the canonical JSON of ``spec.normalized(direction)``.

    Stable across spellings of the same problem; benchmark history keys on it.
    """
    canonical = json.dumps(
        spec.normalized(direction),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


# ------------------------------------------------------------------- loading


def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            # The decoder does not know where in the document it is, so the error
            # names the key rather than claiming a path.
            raise SpecError("", f"duplicate key {key!r}")
        out[key] = value
    return out


def _reject_constant(name: str) -> None:
    raise SpecError("", f"{name} is not valid JSON")


def decode_spec_json(text: str, origin: str = "<string>") -> Any:
    """``text`` decoded as a spec file is: strict JSON (no NaN / Infinity) with
    no duplicate key; :class:`SpecError` naming ``origin`` otherwise. Returns
    the decoded value, not yet checked to be a spec."""
    return _decode(text, origin)


def _decode(text: str, origin: str) -> Any:
    try:
        return json.loads(
            text, object_pairs_hook=_reject_duplicates, parse_constant=_reject_constant
        )
    except json.JSONDecodeError as exc:
        raise SpecError("", f"{origin}: invalid JSON: {exc}") from None


def _read(source: str | Path | Mapping[str, Any]) -> Any:
    if isinstance(source, Mapping):
        return source
    if isinstance(source, str) and source.lstrip().startswith("{"):
        return _decode(source, "<string>")
    path = Path(source)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise SpecError("", f"cannot read {path}: {exc.strerror or exc}") from None
    return _decode(text, str(path))


def read_spec_source(source: str | Path | Mapping[str, Any]) -> Any:
    """Read and strictly decode a spec or request source (dict, JSON string, or path)."""
    return _read(source)


def check_json_value(value: Any, path: str) -> Any:
    """Validate that ``value`` is plain JSON (finite numbers, string keys)."""
    return _json_value(value, path)


def deep_merge_spec(
    base: Mapping[str, Any], override: Mapping[str, Any]
) -> dict[str, Any]:
    """``override`` deep-merged on top of ``base``."""
    return _deep_merge(base, override)


def under_path(prefix: str) -> _Under:
    """Context manager that prefixes any raised :class:`SpecError` with ``prefix``."""
    return _Under(prefix)


def load_spec(source: str | Path | Mapping[str, Any]) -> AttentionSpec:
    """Load one spec from a file path, a JSON string or a decoded dict."""
    return AttentionSpec.from_json(_read(source))


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """``override`` on top of ``base``: objects merge recursively, anything else replaces."""
    out = copy.deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


@dataclass(frozen=True)
class SpecList:
    """A ``rocke_attention_specs/v1`` file: free-form ``meta`` plus validated specs."""

    specs: tuple[AttentionSpec, ...]
    meta: Mapping[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        """The spec-list file, with every spec written in full (no ``defaults``)."""
        return {
            "schema": SPEC_LIST_SCHEMA,
            "meta": copy.deepcopy(dict(self.meta)),
            "specs": [spec.to_json() for spec in self.specs],
        }


_SPEC_LIST_KEYS = ("schema", "meta", "defaults", "specs")


def validate_spec_list_envelope(
    obj: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], list[Any]]:
    """Validate a ``rocke_attention_specs/v1`` envelope and return ``(meta, defaults, entries)``."""
    m = _object(obj, "", _SPEC_LIST_KEYS)
    if m.get("schema") != SPEC_LIST_SCHEMA:
        raise SpecError(
            "schema", f"must be {SPEC_LIST_SCHEMA!r}, got {m.get('schema')!r}"
        )
    meta = m.get("meta")
    if meta is None:
        meta = {}
    if not isinstance(meta, Mapping):
        raise SpecError("meta", f"must be an object, got {meta!r}")
    meta = _json_value(meta, "meta")
    defaults = m.get("defaults")
    if defaults is None:
        defaults = {}
    if not isinstance(defaults, Mapping):
        raise SpecError("defaults", f"must be an object, got {defaults!r}")
    entries = m.get("specs")
    if not isinstance(entries, list) or not entries:
        raise SpecError("specs", "must be a non-empty list of specs")
    return meta, dict(defaults), entries


def load_spec_list(source: str | Path | Mapping[str, Any]) -> SpecList:
    """Load a ``rocke_attention_specs/v1`` file.

    ``defaults`` is deep-merged under every entry of ``specs`` (an entry's value
    wins; ``null`` removes a default). Errors name the entry: ``specs[3].mask.left``.
    Spec ``id`` values must be unique.
    """
    meta, defaults, entries = validate_spec_list_envelope(_read(source))
    specs = []
    seen_ids: dict[str, int] = {}
    for index, entry in enumerate(entries):
        path = f"specs[{index}]"
        if not isinstance(entry, Mapping):
            raise SpecError(path, f"must be an object, got {entry!r}")
        with _Under(path):
            spec = AttentionSpec.from_json(_deep_merge(defaults, entry))
        if spec.id is not None:
            if spec.id in seen_ids:
                raise SpecError(
                    f"{path}.id",
                    f"duplicates specs[{seen_ids[spec.id]}].id ({spec.id!r})",
                )
            seen_ids[spec.id] = index
        specs.append(spec)
    return SpecList(specs=tuple(specs), meta=meta)
