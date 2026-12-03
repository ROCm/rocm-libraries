# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Hot-loop statistics of a code object.

`parse_isa` counts the instructions of a whole kernel. A GEMM spends its time in one loop,
so the whole-kernel counts hide the changes that matter. This module finds that loop in the
`llvm-objdump` text and reports its instruction classes, their counts, and their order.

The hot loop is the innermost loop that contains matrix instructions. A loop starts at the
target of a backward branch and ends at the last backward branch to that target. LLVM can emit
several back-edges to one loop head, and the loop then covers all of them. When two loops
contain matrix instructions and one contains the other, the inner loop wins.

A kernel with a small trip count can be fully unrolled. It has no loop. `kernel_counts` then
gives the class counts of the whole kernel.

Use it as a zero-cost check: build a kernel by hand and with new primitives, then call
`diff_hot_loops`. The command line prints one table per code object:

    python -m rocke.analysis.hot_loop kernel.hsaco [more.hsaco ...] [--json]
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import json
import re
import shutil
import sys
from typing import Dict, List, Optional, Sequence

from .isa import IsaStats, analyze_hsaco, parse_isa

# Instruction classes, in the order a table prints them.
CLASSES = (
    "MFMA",
    "WMMA",
    "DSR",
    "DSW",
    "DSX",
    "VLD",
    "DMA",
    "VST",
    "ATOM",
    "ACC",
    "VALU",
    "SALU",
    "SMEM",
    "WAIT",
    "BAR",
    "PRIO",
    "NOP",
    "BR",
    "OTHER",
)

# Classes that a zero-cost check compares exactly.
EXACT_CLASSES = ("MFMA", "WMMA", "DSR", "DSW", "VLD", "DMA", "VST", "BAR")

_SYMBOL_RE = re.compile(r"^([0-9a-fA-F]+)\s+<([^>]+)>:\s*$")
_ADDRESS_RE = re.compile(r"//\s*([0-9A-Fa-f]{8,16}):")
_TARGET_RE = re.compile(r"<([^>+]+)(?:\+0x([0-9a-fA-F]+))?>\s*$")
_LDS_FLAG_RE = re.compile(r"\blds\b")


def classify(mnemonic: str, operands: str = "") -> str:
    """Return the class of one instruction.

    `operands` is the text after the mnemonic, without the trailing `//` comment. A global
    or buffer load with the `lds` modifier is a direct-to-LDS load (`DMA`).
    """
    m = mnemonic
    if m.startswith(("v_mfma", "v_smfmac")):
        return "MFMA"
    if m.startswith(("v_wmma", "v_swmmac")):
        return "WMMA"
    if m.startswith("v_accvgpr"):
        return "ACC"
    if m.startswith(("ds_read", "ds_load")):
        return "DSR"
    if m.startswith(("ds_write", "ds_store")):
        return "DSW"
    if m.startswith("ds_"):
        return "DSX"
    if m.startswith(("buffer_load", "global_load", "flat_load", "scratch_load")):
        return "DMA" if _LDS_FLAG_RE.search(operands) else "VLD"
    if m.startswith(("buffer_store", "global_store", "flat_store", "scratch_store")):
        return "VST"
    if m.startswith(("buffer_atomic", "global_atomic", "flat_atomic")):
        return "ATOM"
    if m in ("s_barrier", "s_barrier_wait"):
        return "BAR"
    if m.startswith(("s_waitcnt", "s_wait_")):
        return "WAIT"
    if m.startswith(("s_cbranch", "s_branch")):
        return "BR"
    if m == "s_nop":
        return "NOP"
    if m == "s_setprio":
        return "PRIO"
    if m.startswith(("s_load", "s_buffer_load", "s_store")):
        return "SMEM"
    if m.startswith("v_"):
        return "VALU"
    if m.startswith("s_"):
        return "SALU"
    return "OTHER"


@dataclass(frozen=True)
class HotLoop:
    """The hot loop of one kernel symbol.

    `start` and `end` are byte addresses of the first and the last instruction. `lines` holds
    the instruction text in program order, and `classes` holds one class name per line.
    """

    symbol: str
    start: int
    end: int
    lines: tuple
    classes: tuple

    @property
    def counts(self) -> Dict[str, int]:
        """Instruction count per class. Classes with no instruction are absent."""
        c = Counter(self.classes)
        return {k: c[k] for k in CLASSES if c[k]}

    @property
    def stats(self) -> IsaStats:
        """The `IsaStats` of the loop body (fine-grained counts from `parse_isa`)."""
        return parse_isa("\n".join(self.lines))

    def signature(self) -> str:
        """The class sequence with each run length-encoded, for example `DSRx4 MFMAx8 BAR`."""
        out: List[str] = []
        prev, run = None, 0
        for c in self.classes:
            if c == prev:
                run += 1
                continue
            if prev is not None:
                out.append(f"{prev}x{run}" if run > 1 else prev)
            prev, run = c, 1
        if prev is not None:
            out.append(f"{prev}x{run}" if run > 1 else prev)
        return " ".join(out)

    def as_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "start": self.start,
            "end": self.end,
            "instructions": len(self.lines),
            "counts": self.counts,
            "signature": self.signature(),
        }


@dataclass(frozen=True)
class _Inst:
    address: int
    mnemonic: str
    operands: str
    text: str
    target: Optional[int]  # absolute address of a branch target, or None


def _split_instruction(line: str):
    """Return `(body, address)` for one objdump line, or `None` if it is not an instruction."""
    if "//" not in line:
        return None
    body, comment = line.split("//", 1)
    body = body.strip()
    addr = _ADDRESS_RE.search("//" + comment)
    if not body or addr is None:
        return None
    return body, int(addr.group(1), 16), comment


def _symbols(text: str) -> Dict[str, List[_Inst]]:
    """Group the instructions of an objdump listing by symbol."""
    sections: Dict[str, List[_Inst]] = {}
    starts: Dict[str, int] = {}
    current: Optional[str] = None
    for raw in text.splitlines():
        header = _SYMBOL_RE.match(raw.strip())
        if header:
            current = header.group(2)
            starts[current] = int(header.group(1), 16)
            sections[current] = []
            continue
        if current is None:
            continue
        parsed = _split_instruction(raw)
        if parsed is None:
            continue
        body, addr, comment = parsed
        parts = body.split(None, 1)
        mnemonic = parts[0]
        operands = parts[1] if len(parts) > 1 else ""
        target = None
        if mnemonic.startswith(("s_cbranch", "s_branch")):
            t = _TARGET_RE.search(comment.strip())
            if t and t.group(1) in starts:
                target = starts[t.group(1)] + int(t.group(2) or "0", 16)
        sections[current].append(_Inst(addr, mnemonic, operands, body, target))
    return sections


def _matrix_count(insts: Sequence[_Inst]) -> int:
    return sum(1 for i in insts if classify(i.mnemonic, i.operands) in ("MFMA", "WMMA"))


def find_hot_loops(text: str) -> Dict[str, HotLoop]:
    """Return the hot loop of every kernel symbol that has a loop with matrix instructions."""
    result: Dict[str, HotLoop] = {}
    for symbol, insts in _symbols(text).items():
        latest: Dict[int, int] = {}  # loop head index -> index of its last back-edge
        for last, inst in enumerate(insts):
            if inst.target is not None and inst.target <= inst.address:
                first = next(
                    (k for k, j in enumerate(insts) if j.address >= inst.target), None
                )
                if first is not None:
                    latest[first] = max(latest.get(first, -1), last)
        loops = sorted(latest.items())
        with_matrix = [
            (f, la) for f, la in loops if _matrix_count(insts[f : la + 1]) > 0
        ]
        # Keep the innermost loops: drop a loop that strictly contains another candidate.
        innermost = [
            (f, la)
            for f, la in with_matrix
            if not any(
                (f2, la2) != (f, la) and f <= f2 and la2 <= la
                for f2, la2 in with_matrix
            )
        ]
        if not innermost:
            continue
        f, la = max(
            innermost,
            key=lambda p: (_matrix_count(insts[p[0] : p[1] + 1]), p[1] - p[0]),
        )
        body = insts[f : la + 1]
        result[symbol] = HotLoop(
            symbol=symbol,
            start=body[0].address,
            end=body[-1].address,
            lines=tuple(i.text for i in body),
            classes=tuple(classify(i.mnemonic, i.operands) for i in body),
        )
    return result


def kernel_counts(text: str, symbol: Optional[str] = None) -> Dict[str, int]:
    """Return the class counts of a whole kernel (use it when the kernel has no hot loop)."""
    sections = _symbols(text)
    if symbol is None:
        if len(sections) != 1:
            return {}
        insts = next(iter(sections.values()))
    else:
        insts = sections.get(symbol, [])
    c = Counter(classify(i.mnemonic, i.operands) for i in insts)
    return {k: c[k] for k in CLASSES if c[k]}


def find_hot_loop(text: str, symbol: Optional[str] = None) -> Optional[HotLoop]:
    """Return one hot loop: the loop of `symbol`, or the loop of the only kernel in `text`."""
    loops = find_hot_loops(text)
    if symbol is not None:
        return loops.get(symbol)
    return next(iter(loops.values())) if len(loops) == 1 else None


def _find_tool(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    for root in ("/opt/rocm/lib/llvm/bin", "/opt/rocm/llvm/bin"):
        candidate = Path(root) / name
        if candidate.exists():
            return str(candidate)
    raise FileNotFoundError(f"missing tool: {name}")


def hot_loop_of_hsaco(path, symbol: Optional[str] = None) -> Optional[HotLoop]:
    """Disassemble a code object and return its hot loop."""
    return find_hot_loop(_objdump_text(path), symbol)


def _objdump_text(path) -> str:
    analysis = analyze_hsaco(
        Path(path),
        objdump=_find_tool("llvm-objdump"),
        readelf=_find_tool("llvm-readelf"),
        keep_text=True,
    )
    return analysis.objdump_text


def diff_hot_loops(
    baseline: HotLoop, candidate: HotLoop, *, valu_tolerance: float = 0.0
) -> List[str]:
    """List the differences between two hot loops. An empty list means the loops match.

    The counts of `EXACT_CLASSES` must be equal. The `VALU` and `SALU` counts may differ by
    `valu_tolerance` of the baseline count. A different instruction order is not a difference
    here: read `signature()` for it.
    """
    out: List[str] = []
    a, b = baseline.counts, candidate.counts
    for cls in CLASSES:
        x, y = a.get(cls, 0), b.get(cls, 0)
        if cls in ("VALU", "SALU"):
            limit = valu_tolerance * x
            if abs(y - x) > limit:
                out.append(f"{cls}: {x} -> {y} (limit {limit:g})")
        elif cls in EXACT_CLASSES and x != y:
            out.append(f"{cls}: {x} -> {y}")
    return out


def _table(
    path: str, loop: Optional[HotLoop], whole: Optional[Dict[str, int]] = None
) -> str:
    if loop is None:
        counts = " ".join(f"{k}={v}" for k, v in (whole or {}).items())
        return f"{path}: no loop with matrix instructions (unrolled kernel)\n  whole kernel: {counts}"
    counts = " ".join(f"{k}={v}" for k, v in loop.counts.items())
    return (
        f"{path}: {loop.symbol}\n"
        f"  loop {loop.start:#x}..{loop.end:#x}, {len(loop.lines)} instructions\n"
        f"  {counts}\n"
        f"  {loop.signature()}"
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    as_json = "--json" in args
    paths = [a for a in args if a != "--json"]
    if not paths:
        print(__doc__)
        return 2
    rows, rc = [], 0
    for p in paths:
        text = _objdump_text(p)
        loop = find_hot_loop(text)
        whole = None if loop else kernel_counts(text)
        rc |= loop is None
        rows.append(
            {
                "path": p,
                **(
                    loop.as_dict()
                    if loop
                    else {"loop": None, "whole_kernel_counts": whole}
                ),
            }
        )
        if not as_json:
            print(_table(p, loop, whole))
    if as_json:
        print(json.dumps(rows, indent=1))
    return int(rc)


if __name__ == "__main__":
    sys.exit(main())
