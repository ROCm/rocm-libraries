# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""A stand-in for ``coverage._variants_of`` that a spawned probe process can import. It is the
two pieces of one type, one of which answers at length. No generator."""

import os
import time

LARGE = 1 << 24  # bytes of the long answer, many times what a result pipe holds
PATIENCE = 60.0  # seconds the short piece waits for the long answer to be on its way


def piece(arch, row, forms, unowned_mx=False, evidence=True):
    """The piece of layout TT answers with ``LARGE`` bytes at once. The other piece answers
    with no rows once the file ``row["sending"]`` is there, when the long answer is on its way."""
    if forms["TT"]:
        return bytes(LARGE)
    deadline = time.monotonic() + PATIENCE
    while not os.path.exists(row["sending"]) and time.monotonic() < deadline:
        time.sleep(0.01)
    return []
