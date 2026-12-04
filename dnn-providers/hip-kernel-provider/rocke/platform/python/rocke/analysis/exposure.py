# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Exposure metrics of a kernel file: how much instruction-level detail its author writes (AICK-3607).

The atom plan (section 2.1) defines five metrics. Each counts over the whole file, including the
helper functions the file defines.

| Metric | Counts                                                                                   |
|--------|------------------------------------------------------------------------------------------|
| E1     | raw builder calls `b.<op>(...)`. Allowed: `kernel`, `param`, `ret`, `lane_id`, `const_*`, |
|        | `block_id_*`, `thread_id_*`                                                              |
| E2     | integer literals passed to a wait (`s_waitcnt`, `wait`, `vmcnt=`, `lgkmcnt=`, ...)        |
| E3     | address literals: a constant built from arithmetic (`c(M * K * 2)`, `b.const_i32(a - b)`), |
|        | and an `XorSwizzle(...)` outside a module-level tuning table (an UPPER_CASE assignment)   |
| E4     | arch branches: an `if` or conditional expression whose test names `arch`, a gfx target,  |
|        | `target` or a feature query; any comparison with a gfx name; any feature query call      |
|        | (`.supported(...)`, `ArchTarget.from_gfx(...)`). Selectors of the atom layer             |
|        | (`select_*`) hold such queries and do not count.                                        |
| E5     | non-blank lines that are not comments (docstrings count)                                 |

The counts are syntactic (`ast`). E3 does not see arithmetic on Python ints that the kernel passes to
an atom without `const_i32`; review such values by hand.

Command line: `python -m rocke.analysis.exposure FILE... [-v]`.
"""

from __future__ import annotations

import ast
import io
import re
import sys
import tokenize
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

__all__ = ["Exposure", "exposure", "raw_calls"]

ALLOW_EXACT = {"kernel", "param", "ret", "lane_id"}
ALLOW_PREFIX = ("const_", "block_id_", "thread_id_")
WAIT_FUNCS = {
    "s_waitcnt",
    "wait",
    "vmcnt",
    "lgkmcnt",
    "s_waitcnt_vmcnt",
    "s_waitcnt_lgkmcnt",
}
ARCH_RE = re.compile(r"\barch\b|gfx\d|\btarget\b|\.supported\(|_ok\(")
_ARITH = (ast.BinOp, ast.UnaryOp)


@dataclass
class Exposure:
    e1: int = 0
    e2: int = 0
    e3: int = 0
    e4: int = 0
    e5: int = 0
    where: List[Tuple[str, int, str]] = field(default_factory=list)

    def as_tuple(self) -> Tuple[int, int, int, int, int]:
        return (self.e1, self.e2, self.e3, self.e4, self.e5)


def _name(func: ast.AST) -> str:
    return func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")


def raw_calls(tree: ast.AST, var: str = "b") -> Counter:
    """The E1 calls per op name."""
    ops: Counter = Counter()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            v = node.func.value
            if isinstance(v, ast.Name) and v.id == var:
                name = node.func.attr
                if name not in ALLOW_EXACT and not name.startswith(ALLOW_PREFIX):
                    ops[name] += 1
    return ops


def exposure(source: str, var: str = "b") -> Exposure:
    """E1 to E5 of one kernel file's source text."""
    tree = ast.parse(source)
    out = Exposure()
    for name, n in raw_calls(tree, var).items():
        out.e1 += n
        out.where.append(("E1", n, name))
    tables = set()
    for node in tree.body:
        if isinstance(node, ast.Assign) and all(
            isinstance(t, ast.Name) and t.id.lstrip("_").isupper() for t in node.targets
        ):
            tables |= {id(n) for n in ast.walk(node)}
    in_branch = set()  # nodes inside a counted `if` test: count the branch once
    for node in ast.walk(tree):
        if isinstance(node, (ast.If, ast.IfExp)) and ARCH_RE.search(
            ast.unparse(node.test)
        ):
            in_branch |= {id(n) for n in ast.walk(node.test)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = _name(node.func)
            if name in WAIT_FUNCS:
                for a in node.args:
                    if isinstance(a, ast.Constant) and isinstance(a.value, int):
                        out.e2 += 1
                        out.where.append(("E2", node.lineno, ast.unparse(node)[:80]))
            for k in node.keywords:
                if k.arg in ("vmcnt", "lgkmcnt", "expcnt") and isinstance(
                    k.value, ast.Constant
                ):
                    out.e2 += 1
                    out.where.append(("E2", node.lineno, ast.unparse(node)[:80]))
            if (
                name in ("c", "const_i32")
                and node.args
                and isinstance(node.args[0], _ARITH)
            ) or (name == "XorSwizzle" and id(node) not in tables):
                out.e3 += 1
                out.where.append(("E3", node.lineno, ast.unparse(node)[:80]))
        hit = None
        if isinstance(node, (ast.If, ast.IfExp)) and ARCH_RE.search(
            ast.unparse(node.test)
        ):
            hit = node.test
        elif id(node) in in_branch:
            pass
        elif isinstance(node, ast.Compare) and re.search(r"gfx\d", ast.unparse(node)):
            hit = node
        elif isinstance(node, ast.Call) and _name(node.func) in (
            "supported",
            "from_gfx",
        ):
            hit = node
        if hit is not None:
            out.e4 += 1
            out.where.append(("E4", node.lineno, ast.unparse(hit)[:80]))
    comments = {
        t.start[0]
        for t in tokenize.generate_tokens(io.StringIO(source).readline)
        if t.type == tokenize.COMMENT and t.line.strip().startswith("#")
    }
    out.e5 = sum(
        1
        for i, line in enumerate(source.splitlines(), 1)
        if line.strip() and i not in comments
    )
    return out


def main(argv: List[str]) -> int:
    verbose = "-v" in argv
    for path in [a for a in argv if a != "-v"]:
        m = exposure(Path(path).read_text())
        print(
            f"{Path(path).name:40} E1={m.e1:4} E2={m.e2:3} E3={m.e3:3} E4={m.e4:3} E5={m.e5:5}"
        )
        if verbose:
            for row in m.where:
                if row[0] != "E1":
                    print("   ", *row)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
