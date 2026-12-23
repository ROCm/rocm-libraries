# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Shared helpers of the MLA decode CPU tests that read the compiled instruction stream:
parse an ``llvm-objdump -d`` listing (instruction, address, branch target) and find the loops
that issue a given kind of instruction. The per-arch tests classify the instructions
themselves (their direct-to-LDS copy protocols differ).
"""

from __future__ import annotations

import re
from collections.abc import Callable

_INS = re.compile(r"^\s+(\S.*?)\s*// ([0-9A-Fa-f]+):")
_TARGET = re.compile(r"<[^>+]+\+0x([0-9a-f]+)>")
_SYMBOL = re.compile(r"^([0-9a-f]+) <", re.M)
VMCNT = re.compile(r"vmcnt\((\d+)\)")


def parse_listing(text: str) -> list[tuple[int, str, int | None]]:
    """``[(address, instruction text, branch target address or None)]`` in address order."""
    base = int(_SYMBOL.search(text).group(1), 16)
    out = []
    for line in text.splitlines():
        m = _INS.match(line)
        if not m:
            continue
        ins = " ".join(m.group(1).split())
        target = None
        if ins.startswith(("s_branch", "s_cbranch")):
            mt = _TARGET.search(line)
            if mt:
                target = base + int(mt.group(1), 16)
        out.append((int(m.group(2), 16), ins, target))
    return out


def loops_issuing(stream: list, marker: Callable[[str], bool]) -> list[tuple[int, int]]:
    """Address ranges ``(first, last)`` of the outermost loops (backward-branch ranges) that
    contain an instruction for which ``marker(text)`` holds, in program order."""
    marked = [a for a, t, _ in stream if marker(t)]
    ends: dict = {}
    for addr, _t, target in stream:
        if target is not None and target < addr:
            ends[target] = max(ends.get(target, 0), addr)
    found = [(lo, hi) for lo, hi in ends.items() if any(lo <= a <= hi for a in marked)]
    return sorted(
        r
        for r in found
        if not any(o != r and o[0] <= r[0] and r[1] <= o[1] for o in found)
    )
