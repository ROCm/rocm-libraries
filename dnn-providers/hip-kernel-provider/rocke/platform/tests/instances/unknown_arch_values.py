# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Unknown-arch spellings whose refusal text is long or holds characters
CPython's ``repr`` escapes: the C++ twins must give Python's text whole.

``str(KeyError)`` of an unknown arch holds ``repr(arch)`` inside a message that
is itself repr'd, so a backslash or a quote expands several times over, and the
non-printable Unicode (NBSP, soft hyphen, line separator, ...) is escaped as
``\\xa0`` / ``\\u2028``. Shared by the five ``test_*_cpp_bridge.py`` files.
"""

from __future__ import annotations

UNKNOWN_ARCH_SPELLINGS = [
    "x" * 800,
    "x" * 100000,
    "gfx\u00a0x",
    "gfx\u00adx",
    "gfx\u2028x",
    "gfx\u2029x",
    "gfx\u200bx",
    "gfx\ufeffx",
    "gfx\U000e0001x",
    "gfx\U0010ffffx",
    "gfx\u0378x",  # unassigned
    "gfx\u00e9\u2603\U0001f600x",  # printable: kept as is
    "\\" * 300,
    "'" * 300,
    '"' * 300,
    "\\'" * 200 + '"' * 3,
    "gfx'\u00a0x",
    'gfx"\u00adx',
    "gfx\x85\u00a0x",
    "gfx\u2028'\"\\x",
    ("\u00a0\u00ad\u2028'\"\\\x85" * 400),
    "\x00".join(["gfx", "x"]) * 3,  # a NUL: not a C string
    "gfx\ud800x",  # a lone surrogate: no UTF-8 form
    # Runs that expand the most under the two repr layers (\xNN, escaped
    # backslash and quote): the message is up to ~5x the arch, past a 4x buffer.
    "\x01" * 5000,
    "\\" * 5000,
    "'\"\\" * 2000,
    "\x1f\x7f\x85" * 3000,
]
