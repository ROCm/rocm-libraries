# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The exact text of an integer field refusal, for the tests that pin it.

``rocke.helpers.spec.int_reason`` refuses a field that holds something other
than an integer with ``"{name}={value!r}, expected an int"``, and
``optional_int_reason`` a field that may be unset with ``"{name}={value!r},
expected None or an int"``; a validator that raises puts ``"{what} failed - "``
before either (``rocke.helpers.spec.require_integral_fields``). The tests spell
the expected text through these functions rather than restating it, so each
form is written once on the Python test side.
"""

from __future__ import annotations

__all__ = [
    "int_reason",
    "int_refusal",
    "optional_int_reason",
    "optional_int_refusal",
]


def int_reason(name: str, value: object) -> str:
    """The reason an ``(ok, reason)`` gate gives for the integer ``name = value``."""
    return f"{name}={value!r}, expected an int"


def int_refusal(name: str, value: object, *, what: str) -> str:
    """The ``ValueError`` message of ``what`` refusing the integer ``name = value``."""
    return f"{what} failed - {int_reason(name, value)}"


def optional_int_reason(name: str, value: object) -> str:
    """The reason an ``(ok, reason)`` gate gives for the optional ``name = value``."""
    return f"{name}={value!r}, expected None or an int"


def optional_int_refusal(name: str, value: object, *, what: str) -> str:
    """The ``ValueError`` message of ``what`` refusing the optional ``name = value``."""
    return f"{what} failed - {optional_int_reason(name, value)}"
