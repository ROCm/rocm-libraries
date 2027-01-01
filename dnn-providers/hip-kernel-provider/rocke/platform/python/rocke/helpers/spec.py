# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Spec validation, signature building, and kernel-name helpers.

Every kernel instance file defines:

* a frozen :class:`dataclass` ``Spec`` (with one ``kernel_name(self)``
  method that concatenates fields into a unique kernel identifier),
* an ``is_valid_spec(spec)`` predicate that rejects unsupported dtype /
  ``block_size`` / ``vec`` / divisibility combinations,
* a ``<op>_signature(spec)`` function that builds the manifest-style
  list of ``{"name": ..., "type": ...}`` dicts used by
  :class:`rocke.runtime.launcher.KernelLauncher`, and
* a ``<op>_grid(...)`` helper that computes the launch grid (usually
  ``(ceil_div(N, tile_n), ceil_div(M, tile_m), batch)``).

This module holds the shared primitives for those four chunks, the one
refusal of a spec or request flag that is not a ``bool``
(:func:`bool_flag_reason`, :func:`require_bool`, :func:`require_bool_fields`,
:func:`annotated_bool_flag_reasons`, :func:`require_annotated_bool_fields`), and
the refusal of an integer field that holds something else: a field Python
reads takes an integer of any type and is stored as an ``int``
(:func:`is_integral_not_bool`, :func:`integral_reason`,
:func:`optional_integral_reason`, :func:`store_integral_fields_as_int`), and a
field a C binding reads takes exactly an ``int`` (:func:`require_int_fields`).
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import numbers
import operator
from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Sequence, Tuple, get_type_hints


__all__ = [
    "IOSpecRule",
    "SignatureBuilder",
    "WarpTileBlockSizeMixin",
    "align_up",
    "annotated_bool_fields",
    "annotated_bool_flag_reasons",
    "bool_flag_reason",
    "ceil_div",
    "ceil_div_grid",
    "choose_load_vec",
    "derive_block_size",
    "integral_reason",
    "is_integral_not_bool",
    "kernel_name_join",
    "non_default_fields",
    "optional_integral_reason",
    "ptr_type_str",
    "require_annotated_bool_fields",
    "require_bool",
    "require_bool_fields",
    "require_int_fields",
    "salted_kernel_name",
    "sig_param",
    "sig_scalar",
    "store_integral_fields_as_int",
    "validate_io",
]


# ---------------------------------------------------------------------
# IOSpecRule / validate_io
# ---------------------------------------------------------------------


@dataclass(frozen=True)
class IOSpecRule:
    """The predicate inputs every f16/bf16 small-op spec validates.

    Pass this to :func:`validate_io`; the helper returns the same
    ``(ok, reason)`` tuple every ``is_valid_spec`` in the codebase
    already returns, so adopting it is a one-line replacement.
    """

    dtype: str
    block_size: int
    vec: int
    # When set, enforce ``n_per_block % (block_size * vec) == 0``.
    n_per_block: Optional[int] = None
    # When set, cap ``n_per_block / block_size`` (= elems-per-thread).
    max_elems_per_thread: Optional[int] = None

    allowed_dtypes: Tuple[str, ...] = ("f16", "fp16", "bf16")
    allowed_block_sizes: Tuple[int, ...] = (64, 128, 256, 512, 1024)
    allowed_vecs: Tuple[int, ...] = (2, 4, 8)


def validate_io(rule: IOSpecRule) -> Tuple[bool, str]:
    """Return ``(ok, reason)`` for one :class:`IOSpecRule`.

    Tries every predicate in order; returns at the first failure so
    callers get the most actionable single-line reason.
    """
    if rule.dtype not in rule.allowed_dtypes:
        return False, f"unsupported dtype {rule.dtype!r}"
    if rule.block_size not in rule.allowed_block_sizes:
        return False, (
            f"block_size {rule.block_size} not in {set(rule.allowed_block_sizes)}"
        )
    if rule.vec not in rule.allowed_vecs:
        return False, f"vec {rule.vec} not in {set(rule.allowed_vecs)}"
    if rule.n_per_block is not None:
        chunk = rule.block_size * rule.vec
        if rule.n_per_block % chunk:
            return False, (
                f"n_per_block ({rule.n_per_block}) must be divisible by "
                f"block_size*vec ({chunk})"
            )
        if rule.max_elems_per_thread is not None:
            elems = rule.n_per_block // rule.block_size
            if elems > rule.max_elems_per_thread:
                return False, (
                    f"elems_per_thread {elems} > {rule.max_elems_per_thread}; "
                    "pick a larger block_size or a multi-pass kernel"
                )
    return True, "ok"


# ---------------------------------------------------------------------
# bool_flag_reason / require_bool / require_bool_fields / require_annotated_bool_fields
# ---------------------------------------------------------------------


def bool_flag_reason(
    name: str, value: object, *, allow_none: bool = False
) -> str | None:
    """Why ``value`` cannot be the flag ``name``, or ``None`` when it can.

    A flag is a ``bool`` (or ``None`` too, with ``allow_none``). It is checked,
    never coerced: ``bool("false")`` is ``True``, and ``1`` or ``"yes"`` would
    silently change a kernel's identity. The check is ``type(value) is bool``;
    ``bool`` cannot be subclassed, so that is the same as ``isinstance(value,
    bool)``, and ``numpy.bool_``, a separate type, is refused like ``1``. The
    text is the ``{param}={value!r}, expected {constraint}`` part of the error
    template, so an ``(ok, reason)`` gate returns it as its reason and the
    caller that raises supplies ``{what} failed``.
    """
    if type(value) is bool or (allow_none and value is None):
        return None
    expected = "a bool or None" if allow_none else "a bool"
    return f"{name}={value!r}, expected {expected}"


def require_bool(
    name: str, value: object, *, what: str, allow_none: bool = False
) -> None:
    """Raise ``ValueError`` unless ``value`` can be the flag ``name``.

    ``what`` names the spec, request or call that refuses the flag; the message
    is ``"{what} failed - "`` followed by the reason :func:`bool_flag_reason`
    gives. It raises ``ValueError`` because dispatch reads that as "this spec
    cannot run"; a call that takes a flag as an argument refuses it the same
    way.
    """
    reason = bool_flag_reason(name, value, allow_none=allow_none)
    if reason is not None:
        raise ValueError(f"{what} failed - {reason}")


def require_bool_fields(owner: object, *names: str, allow_none: bool = False) -> None:
    """:func:`require_bool` on each named field of ``owner``, in order.

    For a dataclass's ``__post_init__``: the refusal names the owner's class
    (``type(owner).__name__``), so a subclass reports itself.
    """
    for name in names:
        require_bool(
            name, getattr(owner, name), what=type(owner).__name__, allow_none=allow_none
        )


@functools.cache
def annotated_bool_fields(cls: type) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The flags of the dataclass ``cls``, read from its annotations.

    Returns ``(flags, optional_flags)``: the names of the fields annotated
    ``bool``, then of those annotated ``bool | None``, each in field order.
    Inherited fields count, so a subclass's flags include its base's. Read
    from the annotations rather than listed by hand, a flag added to the class
    is refused-if-not-bool with no second edit; cached per class, so a spec
    constructed in a sweep pays for the lookup once.
    """
    hints = get_type_hints(cls)
    names = [spec_field.name for spec_field in dataclasses.fields(cls)]
    flags = tuple(name for name in names if hints[name] is bool)
    optional_flags = tuple(name for name in names if hints[name] == bool | None)
    return flags, optional_flags


def annotated_bool_flag_reasons(owner: object) -> list[str]:
    """Why each flag of the dataclass ``owner`` cannot be what it holds, in
    field order (:func:`bool_flag_reason`); empty when every flag can.

    The flags are :func:`annotated_bool_fields` of ``type(owner)``: a field
    annotated ``bool`` must be a bool, and one annotated ``bool | None`` a bool
    or ``None``. For a caller that collects every reason (a request's error
    list); :func:`require_annotated_bool_fields` raises on the first.
    """
    flags, optional_flags = annotated_bool_fields(type(owner))
    reasons = [bool_flag_reason(name, getattr(owner, name)) for name in flags]
    reasons += [
        bool_flag_reason(name, getattr(owner, name), allow_none=True)
        for name in optional_flags
    ]
    return [reason for reason in reasons if reason is not None]


def require_annotated_bool_fields(owner: object) -> None:
    """Raise ``ValueError`` on the first flag of the dataclass ``owner`` that
    :func:`annotated_bool_flag_reasons` refuses, naming the owner's class.

    For a spec or request ``__post_init__`` whose every flag changes the kernel
    or its identity: a caller that builds the spec directly, bypassing
    dispatch, must not turn ``"false"`` (truthy) into a different valid kernel.
    """
    reasons = annotated_bool_flag_reasons(owner)
    if reasons:
        raise ValueError(f"{type(owner).__name__} failed - {reasons[0]}")


# ---------------------------------------------------------------------
# require_int_fields / is_integral_not_bool / integral_reason /
# optional_integral_reason / store_integral_fields_as_int
# ---------------------------------------------------------------------


def require_int_fields(owner: object, *names: str) -> None:
    """Raise ``TypeError`` ``"<name> must be an int"`` on the first named field
    of ``owner`` that is not exactly an ``int``.

    The exact-int twin of :func:`require_bool_fields`: ``type(value) is int``,
    so a ``bool``, a ``float`` and an ``int`` subclass are refused. A C++
    binding that reads the field into a C ``int`` takes it the same way
    (``PyLong_CheckExact``), and raises the same text, so both engines refuse
    alike. For a dataclass's ``__post_init__``. A field that Python reads as
    any integer (``numpy.int64`` included) goes through
    :func:`store_integral_fields_as_int` instead.
    """
    for name in names:
        if type(getattr(owner, name)) is not int:
            raise TypeError(f"{name} must be an int")


def is_integral_not_bool(value: object) -> bool:
    """Whether ``value`` is an integer a Python-read field can hold: any
    :class:`numbers.Integral` (``int``, ``numpy.int64``, ...) but a ``bool``.

    :func:`integral_reason` and :func:`optional_integral_reason` refuse by it,
    and a validator that needs only the yes or no asks it directly.
    """
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def integral_reason(name: str, value: object) -> str | None:
    """Why ``value`` cannot be the integer field ``name``, or ``None`` when it
    can (:func:`is_integral_not_bool`).

    The value is checked, never coerced: ``int(1.9)`` and ``int("5")`` would
    read as another value, and ``int(float("inf"))`` raises ``OverflowError``,
    which dispatch does not read as "cannot serve". The text is the
    ``{param}={value!r}, expected {constraint}`` part of the error template, as
    :func:`bool_flag_reason` gives for a flag; a caller that raises adds
    ``{what} failed - ``, as :func:`store_integral_fields_as_int` does. For a
    field a dataclass or request validator reads as a Python integer rather
    than a C ``int`` (that one is :func:`require_int_fields`).
    """
    if is_integral_not_bool(value):
        return None
    return f"{name}={value!r}, expected an int"


def optional_integral_reason(name: str, value: object) -> str | None:
    """:func:`integral_reason` for a field that may be unset: ``None`` passes
    too, and the text expects ``None or an int``."""
    if value is None or is_integral_not_bool(value):
        return None
    return f"{name}={value!r}, expected None or an int"


def store_integral_fields_as_int(
    owner: object, *names: str, allow_none: bool = False
) -> None:
    """Refuse a named field of the dataclass ``owner`` that is not an integer,
    and store each one that is an integer of another type as an ``int``.

    The refusal is ``ValueError`` ``"{what} failed - {reason}"`` on the first
    field :func:`integral_reason` refuses (with ``allow_none``,
    :func:`optional_integral_reason`), where ``what`` is the owner's class:
    ``ValueError`` because dispatch reads that as "this spec cannot run", and
    the owner's class because a subclass reports itself. The integer twin of
    :func:`require_bool_fields`, for a dataclass's or a request's
    ``__post_init__``.

    An integer that is not an ``int`` (a ``numpy.int64``, ...) is stored as
    ``int(value)``, which is exact, so every reader after ``__post_init__``
    sees an ``int``: a kernel builder tells a constant from an IR value by
    ``isinstance(bound, int)``, and ``json`` cannot encode a numpy integer (a
    request hash is taken over that JSON). An ``int`` subclass such as an
    ``IntEnum`` member is kept. The store goes through ``object.__setattr__``,
    so a frozen dataclass can call this.
    """
    reason_of = optional_integral_reason if allow_none else integral_reason
    for name in names:
        value = getattr(owner, name)
        reason = reason_of(name, value)
        if reason is not None:
            raise ValueError(f"{type(owner).__name__} failed - {reason}")
        if value is not None and not isinstance(value, int):
            object.__setattr__(owner, name, int(value))


# ---------------------------------------------------------------------
# choose_load_vec
# ---------------------------------------------------------------------


def choose_load_vec(
    tile_m: int,
    tile_n: int,
    tile_k: int,
    block_size: int,
    elem_bytes: int = 2,
) -> int:
    """Pick the widest global-load vector width for a GEMM block tile.

    Returns the largest ``v`` such that ``v`` divides the K tile, the
    per-thread A/B load distribution is coalesced over ``block_size``
    threads, and ``v * elem_bytes <= 16`` (hardware buffer_load limit
    of 4 dwords = 16 bytes).

    ``elem_bytes`` defaults to 2 (fp16/bf16); pass 4 for fp32/i32 to
    cap the vector at 4 elements (= 4 dwords).

    This is the single source of truth for the compile-time picker that
    ``gemm_universal`` / ``conv_implicit_gemm`` / ``moe_gemm_fused`` each
    re-implemented; the returned ``int`` is baked into a ``const_i32`` so an
    identical result means byte-identical IR.
    """
    # 16 bytes == 4 dwords, the hardware maximum for buffer_load_vN.
    max_vec = 16 // elem_bytes
    threads = block_size
    v = max_vec
    while v >= 1:
        if tile_k % v:
            v //= 2
            continue
        a_vecs = (tile_m * tile_k) // v
        b_vecs = (tile_n * tile_k) // v
        if a_vecs < threads or b_vecs < threads or a_vecs % threads or b_vecs % threads:
            v //= 2
            continue
        return v
    raise ValueError(
        f"no usable load_vec for tile_m={tile_m} tile_n={tile_n} "
        f"tile_k={tile_k} block_size={block_size} elem_bytes={elem_bytes}"
    )


# ---------------------------------------------------------------------
# kernel_name_join
# ---------------------------------------------------------------------


def kernel_name_join(
    prefix: str, *parts: str, flags: Optional[dict[str, bool]] = None
) -> str:
    """Assemble a deterministic kernel name from a prefix, ordered
    parts, and a flag map.

    ``parts`` are joined by ``_``; empty strings are dropped.
    ``flags`` maps an attribute name (e.g. ``"smv"`` for save-mean-var)
    to a bool; entries that are True become an ``_<name>`` suffix in
    iteration order.

    Example::

        kernel_name_join("rocke_layernorm2d_fwd",
                         "f16", "N4096", "b256", "v8",
                         flags={"smv": True})
        # -> "rocke_layernorm2d_fwd_f16_N4096_b256_v8_smv"
    """
    body = "_".join(p for p in (prefix, *parts) if p)
    if flags:
        for name, on in flags.items():
            if on:
                body += f"_{name}"
    return body.replace("/", "_")


# ---------------------------------------------------------------------
# Signature builder
# ---------------------------------------------------------------------


def ptr_type_str(dtype: str, addr_space: str = "global") -> str:
    """The manifest-side dtype-string for a pointer arg.

    Accepts the same dtype aliases :mod:`rocke.helpers.io` does
    (``f16`` / ``fp16`` / ``bf16``); the manifest layer canonicalises
    to ``f16`` (no ``fp16`` alias on the wire) so the runtime arg
    packer stays single-source.
    """
    canon = "f16" if dtype in ("f16", "fp16") else dtype
    return f"ptr<{canon}, {addr_space}>"


def sig_param(name: str, dtype: str, addr_space: str = "global") -> dict:
    """One pointer-kind signature entry."""
    return {"name": name, "type": ptr_type_str(dtype, addr_space)}


def sig_scalar(name: str, ty: str) -> dict:
    """One scalar signature entry (``i32`` / ``i64`` / ``f32``)."""
    if ty not in ("i32", "i64", "f32"):
        raise ValueError(f"unsupported scalar arg type {ty!r}")
    return {"name": name, "type": ty}


@dataclass
class SignatureBuilder:
    """Fluent constructor for the manifest signature list.

    Replaces the 8-12 line ``f"ptr<{dtype}, global>"`` boilerplate that
    every ``<op>_signature(spec)`` was hand-rolling. Calls chain::

        SignatureBuilder()
            .ptr("X", spec.dtype)
            .ptr("Gamma", spec.dtype)
            .ptr("Beta", spec.dtype)
            .ptr("Y", spec.dtype)
            .scalar("M", "i32")
            .scalar("N", "i32")
            .scalar("eps", "f32")
            .build()
    """

    _items: List[dict] = field(default_factory=list)

    def ptr(
        self, name: str, dtype: str, addr_space: str = "global"
    ) -> "SignatureBuilder":
        self._items.append(sig_param(name, dtype, addr_space))
        return self

    def scalar(self, name: str, ty: str) -> "SignatureBuilder":
        self._items.append(sig_scalar(name, ty))
        return self

    def extend(self, items: Sequence[dict]) -> "SignatureBuilder":
        """Append a pre-built list (e.g. from another helper)."""
        self._items.extend(items)
        return self

    def build(self) -> List[dict]:
        return list(self._items)


# ---------------------------------------------------------------------
# ceil_div_grid
# ---------------------------------------------------------------------


def ceil_div_grid(*dims: Tuple[int, int]) -> Tuple[int, int, int]:
    """Compute a 3D grid from ``(total, tile)`` pairs.

    ``ceil_div_grid((N, tile_n), (M, tile_m))`` returns
    ``(ceil_div(N, tile_n), ceil_div(M, tile_m), 1)``. Pass three
    pairs to populate the ``z`` axis (typically a batch count, where
    ``tile=1`` so the second element is just the count itself).

    Examples::

        ceil_div_grid((N, tile_n), (M, tile_m))            # GEMM
        ceil_div_grid((N, tile_n), (M, tile_m), (B, 1))    # batched GEMM
        ceil_div_grid((M, 1))                               # one CTA per row
    """
    if not (1 <= len(dims) <= 3):
        raise ValueError(f"ceil_div_grid takes 1-3 pairs (got {len(dims)})")
    out: List[int] = []
    for total, tile in dims:
        if int(tile) <= 0:
            raise ValueError(f"tile must be positive, got {tile}")
        out.append(ceil_div(int(total), int(tile)))
    while len(out) < 3:
        out.append(1)
    return (out[0], out[1], out[2])


# ---------------------------------------------------------------------
# ceil_div / align_up (host integer arithmetic)
# ---------------------------------------------------------------------


def ceil_div(a: int, b: int) -> int:
    """``ceil(a / b)`` of two integers (``b != 0``), exact for any sign.

    Host arithmetic only (tile counts, grids, workspace sizes); it never
    emits IR. Integer-like values (``numpy`` integers, ``bool``) are
    accepted through :func:`operator.index`; anything else raises
    ``TypeError``.
    """
    a, b = operator.index(a), operator.index(b)
    return -(-a // b)


def align_up(n: int, mult: int) -> int:
    """``n`` rounded up to the next multiple of ``mult`` (``mult > 0``)."""
    return ceil_div(n, mult) * operator.index(mult)


# ---------------------------------------------------------------------
# non_default_fields / salted_kernel_name (spec-keyed kernel names)
# ---------------------------------------------------------------------


def non_default_fields(
    spec: object, *, skip: Iterable[str] = ()
) -> Tuple[Tuple[str, object], ...]:
    """``(name, value)`` of every field of the dataclass ``spec`` whose value
    differs from its declared default, in field order.

    Fields without a plain default (the required problem shape, and a
    ``default_factory`` field) and the fields named in ``skip`` are left out.
    """
    skipped = frozenset(skip)
    out = []
    for f in dataclasses.fields(spec):
        if f.name in skipped or f.default is dataclasses.MISSING:
            continue
        value = getattr(spec, f.name)
        if value != f.default:
            out.append((f.name, value))
    return tuple(out)


def salted_kernel_name(base: str, salted: Iterable[Tuple[str, object]]) -> str:
    """``base`` when ``salted`` is empty, else ``base`` plus ``_`` and the first
    10 hex digits of the SHA-1 of ``repr`` of the ``(name, value)`` pairs
    sorted by name.

    One spec class keys one kernel per distinct configuration: the fields
    spelled out in ``base`` stay readable, every other non-default field is
    folded into the salt (see :func:`non_default_fields`).
    """
    items = sorted(salted, key=lambda kv: kv[0])
    if not items:
        return base
    digest = hashlib.sha1(repr(items).encode()).hexdigest()
    return f"{base}_{digest[:10]}"


# ---------------------------------------------------------------------
# derive_block_size / WarpTileBlockSizeMixin
# ---------------------------------------------------------------------


def derive_block_size(tile: object, wave_size: int) -> int:
    """Threads-per-block for a warp-tiled GEMM-family spec.

    The canonical rule (CK's ``gemm_validation_utils.py``: ``BlockSize =
    NumWarps * warp_size``) is::

        block_size = warp_m * warp_n * warp_k * wave_size

    where ``warp_m`` / ``warp_n`` / ``warp_k`` are the warp-grid counts on the
    spec's :class:`TileSpec`. This is the single source of truth shared by
    :class:`~rocke.instances.common.gemm_universal.UniversalGemmSpec` and the
    five wrapper specs (batched / grouped / flatmm / multi-d / multi-abd) that
    previously each re-implemented it in ``__post_init__``.
    """
    return int(tile.warp_m) * int(tile.warp_n) * int(tile.warp_k) * int(wave_size)


class WarpTileBlockSizeMixin:
    """Mixin for frozen GEMM-family specs that lazily derive ``block_size``.

    A spec opting in must expose a ``tile`` (with ``warp_m`` / ``warp_n`` /
    ``warp_k`` ints), a ``wave_size`` int, and a ``block_size`` int field that
    defaults to ``0`` ("derive me"). On a frozen dataclass the assignment goes
    through ``object.__setattr__`` (the only legal write on a frozen instance),
    exactly matching the hand-rolled ``__post_init__`` bodies it replaces — so
    adopting it keeps the produced ``block_size`` (and therefore the kernel
    name and the emitted IR) byte-identical.

    Usage::

        @dataclass(frozen=True)
        class BatchedGemmSpec(WarpTileBlockSizeMixin):
            tile: TileSpec
            wave_size: int = 64
            block_size: int = 0

            def __post_init__(self) -> None:
                self._init_block_size()
    """

    def _init_block_size(self) -> None:
        if getattr(self, "block_size", 0) == 0:
            object.__setattr__(
                self,
                "block_size",
                derive_block_size(self.tile, self.wave_size),
            )
