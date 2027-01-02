# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The exact text of an integer field refusal, for the tests that pin it.

``rocke.helpers.spec.integral_reason`` refuses a field that holds something
other than an integer with ``"{name}={value!r}, expected an int"``, and
``optional_integral_reason`` a field that may be unset with
``"{name}={value!r}, expected None or an int"``; a validator that raises puts
``"{what} failed - "`` before either
(``rocke.helpers.spec.store_integral_fields_as_int``). The Python tests spell
the expected text through these functions rather than restating it.
"""

from __future__ import annotations

__all__ = [
    "integral_reason",
    "integral_refusal",
    "optional_integral_reason",
    "optional_integral_refusal",
]


def integral_reason(name: str, value: object) -> str:
    """The reason an ``(ok, reason)`` gate gives for the integer ``name = value``."""
    return f"{name}={value!r}, expected an int"


def integral_refusal(name: str, value: object, *, what: str) -> str:
    """The ``ValueError`` message of ``what`` refusing the integer ``name = value``."""
    return f"{what} failed - {integral_reason(name, value)}"


def optional_integral_reason(name: str, value: object) -> str:
    """The reason an ``(ok, reason)`` gate gives for the optional ``name = value``."""
    return f"{name}={value!r}, expected None or an int"


def optional_integral_refusal(name: str, value: object, *, what: str) -> str:
    """The ``ValueError`` message of ``what`` refusing the optional ``name = value``."""
    return f"{what} failed - {optional_integral_reason(name, value)}"
