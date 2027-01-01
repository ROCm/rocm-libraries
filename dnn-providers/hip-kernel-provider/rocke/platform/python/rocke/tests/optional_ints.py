# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The exact text of an optional-integer field refusal, for the tests that pin it.

``rocke.helpers.spec.optional_int_reason`` refuses a field that may be unset and
holds something other than ``None`` or an integer with ``"{name}={value!r},
expected None or an int"``; a validator that raises puts ``"{what} failed - "``
before it. The tests spell the expected text through these functions rather than
restating it, so the form is written once on the test side.
"""

from __future__ import annotations

__all__ = ["optional_int_reason", "optional_int_refusal"]


def optional_int_reason(name: str, value: object) -> str:
    """The reason an ``(ok, reason)`` gate gives for ``name = value``."""
    return f"{name}={value!r}, expected None or an int"


def optional_int_refusal(name: str, value: object, *, what: str) -> str:
    """The ``ValueError`` message of ``what`` refusing ``name = value``."""
    return f"{what} failed - {optional_int_reason(name, value)}"
