# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Host helpers of ``rocke.helpers.spec`` (CPU only, no IR):

* ``ceil_div`` / ``align_up``: exact for every sign of the numerator,
  integer-like inputs only;
* ``ceil_div_grid`` keeps its grids;
* ``non_default_fields``: declared defaults only, field order, ``skip``;
* ``salted_kernel_name``: the base alone without salt, otherwise the first
  10 hex digits of the SHA-1 of the name-sorted pairs (a pinned value: a
  kernel name is the code object's symbol and keys the IR goldens);
* ``bool_flag_reason`` / ``require_bool`` / ``require_bool_fields``: only an
  exact ``bool`` passes (or ``None`` too, with ``allow_none``), and a refusal
  is a ``ValueError`` in the error template that names the owner, the flag and
  its value;
* ``annotated_bool_fields`` / ``require_annotated_bool_fields``: the flags are
  the fields annotated ``bool`` and ``bool | None``, inherited ones included,
  and each is checked like ``require_bool_fields``;
* ``is_integral_not_bool`` / ``integral_reason`` / ``optional_integral_reason``
  / ``store_integral_fields_as_int``: any integer but a ``bool`` passes
  (``None`` too where the field may be unset), the reason for anything else
  names the field and its value, a refusal is a ``ValueError`` in the error
  template that names the owner, and a named integer that is not an ``int`` is
  stored as one.
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest

_PLATFORM_PY = str(Path(__file__).resolve().parents[1] / "python")
if _PLATFORM_PY not in sys.path:
    sys.path.insert(0, _PLATFORM_PY)

from rocke.helpers.spec import (  # noqa: E402
    align_up,
    annotated_bool_fields,
    annotated_bool_flag_reasons,
    bool_flag_reason,
    ceil_div,
    ceil_div_grid,
    integral_reason,
    is_integral_not_bool,
    non_default_fields,
    optional_integral_reason,
    require_annotated_bool_fields,
    require_bool,
    require_bool_fields,
    require_int_fields,
    salted_kernel_name,
    store_integral_fields_as_int,
)
from rocke.tests import bool_flags as expected_text  # noqa: E402
from rocke.tests import integral_fields as integral_fields_text  # noqa: E402


@pytest.mark.parametrize("a", range(-20, 21))
@pytest.mark.parametrize("b", (1, 2, 3, 7, 16, -3))
def test_ceil_div_is_the_exact_ceiling(a, b):
    want = a // b + (1 if a % b else 0)
    assert ceil_div(a, b) == want
    if b > 0 and a >= 0:
        assert ceil_div(a, b) == (a + b - 1) // b


def test_ceil_div_takes_integer_likes_only():
    np = pytest.importorskip("numpy")
    got = ceil_div(np.int64(100), np.int32(16))
    assert got == 7 and type(got) is int
    assert ceil_div(True, 1) == 1
    with pytest.raises(TypeError):
        ceil_div(100.0, 16)
    with pytest.raises(ZeroDivisionError):
        ceil_div(1, 0)


@pytest.mark.parametrize(
    "n,m,want", [(0, 64, 0), (1, 64, 64), (64, 64, 64), (65, 64, 128), (-5, 4, -4)]
)
def test_align_up(n, m, want):
    assert align_up(n, m) == want


def test_ceil_div_grid_unchanged():
    assert ceil_div_grid((100, 16), (128, 32)) == (7, 4, 1)
    assert ceil_div_grid((100, 16), (128, 32), (4, 1)) == (7, 4, 4)
    with pytest.raises(ValueError):
        ceil_div_grid((100, 0))


@dataclasses.dataclass(frozen=True)
class _Spec:
    shape: int
    a: int = 1
    b: str = "x"
    c: tuple = dataclasses.field(default_factory=tuple)
    name: str = "k"


def test_non_default_fields():
    assert non_default_fields(_Spec(3)) == ()
    s = _Spec(3, b="y", a=2, c=(1,), name="other")
    # field order; the required field and the default_factory field never
    assert non_default_fields(s) == (("a", 2), ("b", "y"), ("name", "other"))
    assert non_default_fields(s, skip=("name", "a")) == (("b", "y"),)


def test_salted_kernel_name():
    assert salted_kernel_name("k", []) == "k"
    assert salted_kernel_name("k", iter(())) == "k"
    pairs = [("b", (2, "x")), ("a", 1)]
    assert salted_kernel_name("k", pairs) == "k_420a851fb6"
    assert salted_kernel_name("k", reversed(pairs)) == "k_420a851fb6"


# Truthy and falsy stand-ins a coercion would read as a flag.
_NOT_BOOLS = ("false", "", 0, 1, 0.0, np.bool_(True), np.bool_(False))


def test_the_exact_type_check_matches_isinstance():
    """``bool_flag_reason`` checks ``type(value) is bool``: ``bool`` cannot be
    subclassed, so no ``isinstance`` bool is refused, and ``numpy.bool_`` is a
    separate type, refused like ``1``."""
    with pytest.raises(TypeError):
        type("BoolSubclass", (bool,), {})
    assert not isinstance(np.bool_(True), bool)
    assert bool_flag_reason("emit_lse", np.bool_(True)) is not None


@pytest.mark.parametrize("flag", (True, False))
def test_a_bool_passes(flag):
    assert bool_flag_reason("emit_lse", flag) is None
    require_bool("emit_lse", flag, what="Spec")


@pytest.mark.parametrize("value", (*_NOT_BOOLS, None))
def test_a_non_bool_is_refused_in_the_error_template(value):
    reason = f"emit_lse={value!r}, expected a bool"
    assert bool_flag_reason("emit_lse", value) == reason
    with pytest.raises(ValueError) as refusal:
        require_bool("emit_lse", value, what="Spec")
    assert str(refusal.value) == f"Spec failed - {reason}"
    assert str(refusal.value) == expected_text.bool_flag_refusal(
        "emit_lse", value, what="Spec"
    )


def test_allow_none_admits_none_only():
    assert bool_flag_reason("use_cfvst", None, allow_none=True) is None
    require_bool("use_cfvst", None, what="Spec", allow_none=True)
    for value in _NOT_BOOLS:
        reason = f"use_cfvst={value!r}, expected a bool or None"
        assert bool_flag_reason("use_cfvst", value, allow_none=True) == reason
        with pytest.raises(ValueError) as refusal:
            require_bool("use_cfvst", value, what="Spec", allow_none=True)
        assert str(refusal.value) == f"Spec failed - {reason}"
        assert str(refusal.value) == expected_text.bool_flag_refusal(
            "use_cfvst", value, what="Spec", allow_none=True
        )


@dataclasses.dataclass(frozen=True)
class _Flags:
    first: object = True
    second: object = False


class _SubFlags(_Flags):
    pass


def test_require_bool_fields_names_the_owner_class_and_the_first_bad_field():
    require_bool_fields(_Flags(), "first", "second")
    require_bool_fields(_Flags(first=None), "first", allow_none=True)
    with pytest.raises(ValueError) as refusal:
        require_bool_fields(_SubFlags(first=1, second="no"), "first", "second")
    assert str(refusal.value) == expected_text.bool_flag_refusal(
        "first", 1, what="_SubFlags"
    )


@dataclasses.dataclass(frozen=True)
class _Ints:
    head: object = 128
    count: object = 2


class _IntSub(int):
    pass


def test_require_int_fields_admits_plain_ints():
    require_int_fields(_Ints(), "head", "count")
    require_int_fields(_Ints(head=-1, count=0), "head", "count")
    require_int_fields(_Ints(head=10**30))
    require_int_fields(_Ints(head="not checked"))  # no names, nothing checked


@pytest.mark.parametrize(
    "value", (True, False, 1.0, 128.5, "4", None, _IntSub(4), np.int64(4))
)
def test_require_int_fields_refuses_anything_but_an_exact_int(value):
    """A bool, a float, a str, None, an int subclass and a numpy int are not
    exactly ``int``: refused with the C++ bridge's text, naming the field."""
    with pytest.raises(TypeError) as refusal:
        require_int_fields(_Ints(count=value), "head", "count")
    assert str(refusal.value) == "count must be an int"


def test_require_int_fields_names_the_first_bad_field():
    with pytest.raises(TypeError) as refusal:
        require_int_fields(_Ints(head=1.0, count=True), "head", "count")
    assert str(refusal.value) == "head must be an int"


@pytest.mark.parametrize(
    "value", (None, 0, -1, 2**40, _IntSub(4), np.int64(4), np.int32(-1))
)
def test_optional_integral_reason_admits_none_and_any_integer(value):
    assert optional_integral_reason("window_left", value) is None


@pytest.mark.parametrize(
    "value", (True, False, 1.0, 1.9, float("inf"), "5", np.float64(2.0))
)
def test_optional_integral_reason_refuses_a_bool_a_float_and_a_string(value):
    """Checked, never coerced: int(1.9) and int("5") would read as another value
    and int(inf) raises OverflowError; the reason names the field and the
    value."""
    assert optional_integral_reason("window_left", value) == (
        integral_fields_text.optional_integral_reason("window_left", value)
    )


_INTEGERS = (0, -1, 2**40, _IntSub(4), np.int64(4), np.int32(-1))
_NOT_INTEGERS = (True, False, 1.0, 1.9, float("inf"), "5", np.float64(2.0))


@pytest.mark.parametrize("value", _INTEGERS)
def test_is_integral_not_bool_admits_any_integer(value):
    assert is_integral_not_bool(value)


@pytest.mark.parametrize("value", (None, *_NOT_INTEGERS))
def test_is_integral_not_bool_refuses_none_a_bool_a_float_and_a_string(value):
    assert not is_integral_not_bool(value)


@pytest.mark.parametrize("value", _INTEGERS)
def test_integral_reason_admits_any_integer(value):
    assert integral_reason("sliding_window", value) is None


@pytest.mark.parametrize("value", (None, *_NOT_INTEGERS))
def test_integral_reason_refuses_none_a_bool_a_float_and_a_string(value):
    """A field that must be set takes no None; the reason names the field and
    the value."""
    assert integral_reason("sliding_window", value) == (
        integral_fields_text.integral_reason("sliding_window", value)
    )


def test_store_integral_fields_as_int_stores_other_integer_types_as_int():
    """A numpy integer in a named field of a frozen dataclass becomes the int it
    equals; an int subclass, None where allowed, and the fields not named are
    kept as they are."""
    owner = _Ints(head=np.int64(64), count=np.int64(2))
    store_integral_fields_as_int(owner, "head")
    assert type(owner.head) is int and owner.head == 64
    assert type(owner.count) is np.int64
    sub = _IntSub(4)
    kept = _Ints(head=np.int32(-1), count=sub)
    store_integral_fields_as_int(kept, "head", "count")
    assert type(kept.head) is int and kept.head == -1
    assert kept.count is sub
    unset = _Ints(head=0, count=None)
    store_integral_fields_as_int(unset, "head", "count", allow_none=True)
    assert (unset.head, unset.count) == (0, None)
    unchecked = _Ints(head="not checked")
    store_integral_fields_as_int(unchecked)  # no names, nothing checked
    assert unchecked.head == "not checked"


@pytest.mark.parametrize("value", _NOT_INTEGERS)
def test_store_integral_fields_as_int_refuses_in_the_error_template(value):
    """A ValueError, which dispatch reads as "cannot serve", naming the
    owner's class, the field and the value."""
    with pytest.raises(ValueError) as refusal:
        store_integral_fields_as_int(_Ints(count=value), "head", "count")
    assert str(refusal.value) == integral_fields_text.integral_refusal(
        "count", value, what="_Ints"
    )


def test_store_integral_fields_as_int_refuses_none_unless_allowed():
    with pytest.raises(ValueError) as refusal:
        store_integral_fields_as_int(_Ints(count=None), "count")
    assert str(refusal.value) == integral_fields_text.integral_refusal(
        "count", None, what="_Ints"
    )
    with pytest.raises(ValueError) as refusal:
        store_integral_fields_as_int(_Ints(count=1.5), "count", allow_none=True)
    assert str(refusal.value) == integral_fields_text.optional_integral_refusal(
        "count", 1.5, what="_Ints"
    )


def test_store_integral_fields_as_int_names_the_first_bad_field():
    with pytest.raises(ValueError) as refusal:
        store_integral_fields_as_int(_Ints(head=1.0, count=True), "head", "count")
    assert str(refusal.value) == integral_fields_text.integral_refusal(
        "head", 1.0, what="_Ints"
    )


@dataclasses.dataclass(frozen=True)
class _AnnotatedFlags:
    size: int = 1
    first: bool = True
    choice: bool | None = None
    name: str = "spec"

    def __post_init__(self) -> None:
        require_annotated_bool_fields(self)


@dataclasses.dataclass(frozen=True)
class _MoreAnnotatedFlags(_AnnotatedFlags):
    second: bool = False


def test_annotated_bool_fields_reads_the_flags_from_the_annotations():
    assert annotated_bool_fields(_AnnotatedFlags) == (("first",), ("choice",))
    assert annotated_bool_fields(_MoreAnnotatedFlags) == (
        ("first", "second"),
        ("choice",),
    )


@pytest.mark.parametrize("value", (*_NOT_BOOLS, None))
@pytest.mark.parametrize("flag", ("first", "second"))
def test_require_annotated_bool_fields_refuses_a_non_bool_flag(flag, value):
    _MoreAnnotatedFlags(first=False, second=True, choice=False)
    with pytest.raises(ValueError) as refusal:
        _MoreAnnotatedFlags(**{flag: value})
    assert str(refusal.value) == expected_text.bool_flag_refusal(
        flag, value, what="_MoreAnnotatedFlags"
    )


@pytest.mark.parametrize("value", _NOT_BOOLS)
def test_require_annotated_bool_fields_admits_none_for_an_optional_flag_only(value):
    _AnnotatedFlags(choice=None)
    with pytest.raises(ValueError) as refusal:
        _AnnotatedFlags(choice=value)
    assert str(refusal.value) == expected_text.bool_flag_refusal(
        "choice", value, what="_AnnotatedFlags", allow_none=True
    )


def test_annotated_bool_flag_reasons_lists_every_refused_flag_in_field_order():
    assert annotated_bool_flag_reasons(_MoreAnnotatedFlags()) == []
    flags = object.__new__(_MoreAnnotatedFlags)
    for name, value in (("size", 1), ("first", 1), ("choice", "no"), ("name", "s")):
        object.__setattr__(flags, name, value)
    object.__setattr__(flags, "second", None)
    assert annotated_bool_flag_reasons(flags) == [
        "first=1, expected a bool",
        "second=None, expected a bool",
        "choice='no', expected a bool or None",
    ]
