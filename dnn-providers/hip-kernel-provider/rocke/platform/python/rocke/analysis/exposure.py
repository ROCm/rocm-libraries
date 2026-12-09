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

E6 (follow-up item F7) counts decisions, not calls. E1 can reach 0 with thin wrappers of builder ops;
E6 counts the instruction-level values that stay in the kernel file. `decisions()` returns E6 per
class:

| Class | Counts                                                                                  |
|-------|-----------------------------------------------------------------------------------------|
| W     | wait values: the E2 sites                                                               |
| S     | swizzle constants: each `XorSwizzle(...)` call (tuning tables included), each `k_swap=` |
|       | keyword with a literal value                                                            |
| T     | numeric and bool leaves of a module-level tuning table (UPPER_CASE assignment), outside |
|       | the S calls                                                                             |
| P     | placement values: a literal given to a name in `PLACEMENT_KNOBS` as a parameter        |
|       | default, a call keyword or an assignment (`None` does not count: the atom decides)      |
| F     | codegen-form values: the same for a name in `FORM_KNOBS`                                |
| H     | hardware-constant arithmetic: an arithmetic node with an int literal >= 2 as operand    |
|       | (`64 * n_waves`, `warp_m // 16`, `tile_k // 2`). Not counted: raise statements, `if`    |
|       | tests whose body only raises, f-strings, tuning tables                                  |
| L     | operand literals: an int literal >= 2 in the arguments of a call to a name imported     |
|       | from `rocke.tiling` (`KPack(16, ...)`, the MMA shape of `MmaAtom`) or of a builder call |
|       | `b.<op>(...)` (`b.const_i32(8)`; not `kernel`, `param`, `ret`), outside the S calls     |

E6 is the sum. Host code (`run_*` and `main` functions, `if __name__ == "__main__"` blocks) does not
count. Limits: E6 does not follow values through variables (a knob read from a local
variable counts where the literal is written), and it does not see literals in `range(...)`.

Command line: `python -m rocke.analysis.exposure FILE[::FUNC,...]... [-v]`. With `::FUNC`, the line
shows E6 of those functions only.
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
from typing import Dict, Iterator, List, Sequence, Set, Tuple

__all__ = [
    "Decisions",
    "Exposure",
    "FORM_KNOBS",
    "PLACEMENT_KNOBS",
    "decisions",
    "exposure",
    "raw_calls",
]

# Knobs of the pipelines and kernel configs that place instructions in the loop body.
PLACEMENT_KNOBS = frozenset(
    {
        "ld_span",
        "dsw_at",
        "split",
        "fence",
        "depth",
        "stages",
        "dma_waves",
        "dma_pos",
        "dma_spread",
        "dma_first",
        "mac_prio",
        "prio",
        "schedule",
        "peel",
        "pp_order",
        "pace",
        "strategy",
        "waves_per_eu",
        "group_m",
        "xcds",
    }
)
# Knobs that select one of two codegen forms with equal values (report section 4).
FORM_KNOBS = frozenset({"xor_on", "guard", "block_align", "epilogue", "row_perm"})
SWIZZLE_CALLS = frozenset({"XorSwizzle"})
SWIZZLE_KNOBS = frozenset({"k_swap"})
DECISION_CLASSES = ("W", "S", "T", "P", "F", "H", "L")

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
    e6: int = 0
    where: List[Tuple[str, int, str]] = field(default_factory=list)

    def as_tuple(self) -> Tuple[int, int, int, int, int]:
        return (self.e1, self.e2, self.e3, self.e4, self.e5)


@dataclass
class Decisions:
    """E6 of one kernel file, per decision class (see the module table)."""

    counts: Dict[str, int] = field(
        default_factory=lambda: {k: 0 for k in DECISION_CLASSES}
    )
    where: List[Tuple[str, int, str]] = field(default_factory=list)

    @property
    def total(self) -> int:
        return sum(self.counts.values())

    def add(self, cls: str, node: ast.AST, text: str = "") -> None:
        self.counts[cls] += 1
        self.where.append(
            (cls, getattr(node, "lineno", 0), text or ast.unparse(node)[:80])
        )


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


def _wait_sites(tree: ast.AST) -> Iterator[ast.Call]:
    """One entry per wait literal (E2): a literal argument or `vmcnt=` / `lgkmcnt=` / `expcnt=`."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if _name(node.func) in WAIT_FUNCS:
            for a in node.args:
                if isinstance(a, ast.Constant) and isinstance(a.value, int):
                    yield node
        for k in node.keywords:
            if k.arg in ("vmcnt", "lgkmcnt", "expcnt") and isinstance(
                k.value, ast.Constant
            ):
                yield node


def _table_assigns(tree: ast.Module) -> List[ast.Assign]:
    """Module-level tuning tables: assignments to UPPER_CASE names."""
    return [
        node
        for node in tree.body
        if isinstance(node, ast.Assign)
        and all(
            isinstance(t, ast.Name) and t.id.lstrip("_").isupper() for t in node.targets
        )
    ]


def _ids(nodes) -> Set[int]:
    return {id(n) for root in nodes for n in ast.walk(root)}


def _is_int_ge2(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, int)
        and not isinstance(node.value, bool)
        and node.value >= 2
    )


def _has_literal(node: ast.AST) -> bool:
    """True if the expression holds a literal other than `None`."""
    return any(
        isinstance(n, ast.Constant) and n.value is not None for n in ast.walk(node)
    )


def _tiling_names(tree: ast.AST) -> Set[str]:
    out: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(
            ("rocke.tiling", "helpers.tiling", "rocke.helpers.tiling")
        ):
            out |= {a.asname or a.name for a in node.names}
    return out


def _is_raw_call(node: ast.Call, var: str) -> bool:
    """A builder call `b.<op>(...)` (E1 or an allowed op such as `const_i32`)."""
    f = node.func
    return (
        isinstance(f, ast.Attribute)
        and isinstance(f.value, ast.Name)
        and f.value.id == var
        and f.attr not in ALLOW_EXACT  # `param` alignment and the kernel frame are ABI
    )


def _is_host_code(node: ast.AST) -> bool:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return node.name == "main" or node.name.startswith("run_")
    return isinstance(node, ast.If) and "__name__" in ast.unparse(node.test)


def _root_name(func: ast.AST) -> str:
    while isinstance(func, ast.Attribute):
        func = func.value
    return func.id if isinstance(func, ast.Name) else ""


def decisions(
    source: str, var: str = "b", functions: Sequence[str] | None = None
) -> Decisions:
    """E6 of one kernel file's source text: the decision values per class.

    **functions**: count only these top-level functions and the module-level tables they read.
    Use it to compare one control function with one atom kernel.
    """
    tree = ast.parse(source)
    # Host code runs the kernel and decides nothing in it: drop `run_*` / `main` functions and
    # `if __name__ == "__main__"` blocks.
    tree.body = [n for n in tree.body if not _is_host_code(n)]
    if functions is not None:
        keep = [
            n
            for n in tree.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            and n.name in functions
        ]
        missing = set(functions) - {n.name for n in keep}
        if missing:
            raise ValueError(f"no top-level function {sorted(missing)}")
        read = {n.id for f in keep for n in ast.walk(f) if isinstance(n, ast.Name)}
        tables = [
            t for t in _table_assigns(tree) if any(x.id in read for x in t.targets)
        ]
        tree.body = [*tables, *keep]
    out = Decisions()
    waits = set()
    for node in _wait_sites(tree):
        out.add("W", node)
        waits.add(id(node))

    swizzles = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and _name(n.func) in SWIZZLE_CALLS
    ]
    in_swizzle = _ids(swizzles)
    for node in swizzles:
        out.add("S", node)

    tables = _table_assigns(tree)
    for t in tables:
        skip = set(in_swizzle)
        for n in ast.walk(t.value):
            if isinstance(n, ast.Dict):
                skip |= _ids(k for k in n.keys if k is not None)
            elif isinstance(n, (ast.DictComp, ast.ListComp, ast.SetComp)):
                skip |= _ids(g.iter for g in n.generators)
        for n in ast.walk(t.value):
            if (
                isinstance(n, ast.Constant)
                and isinstance(n.value, (int, float))
                and id(n) not in skip
            ):
                out.add("T", n, f"{ast.unparse(t.targets[0])}: {n.value!r}")
    in_table = _ids(tables)

    def knob(name: str, value: ast.AST, site: ast.AST) -> None:
        if not _has_literal(value):
            return
        text = f"{name}={ast.unparse(value)[:60]}"
        if name in PLACEMENT_KNOBS:
            out.add("P", site, text)
        elif name in FORM_KNOBS:
            out.add("F", site, text)
        elif name in SWIZZLE_KNOBS:
            out.add("S", site, text)

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            a = node.args
            pos = a.posonlyargs + a.args
            for arg, d in zip(pos[len(pos) - len(a.defaults) :], a.defaults):
                knob(arg.arg, d, d)
            for arg, d in zip(a.kwonlyargs, a.kw_defaults):
                if d is not None:
                    knob(arg.arg, d, d)
        elif isinstance(node, ast.Call):
            for k in node.keywords:
                if k.arg:
                    knob(k.arg, k.value, node)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)) and id(node) not in in_table:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                if isinstance(t, ast.Name) and node.value is not None:
                    knob(t.id, node.value, node)

    # H: hardware-constant arithmetic outside checks, messages and tables.
    skip = in_table | in_swizzle
    for node in ast.walk(tree):
        if isinstance(node, ast.Raise):
            skip |= _ids([node])
        elif isinstance(node, ast.If) and all(
            isinstance(s, ast.Raise) for s in node.body
        ):
            skip |= _ids([node.test])
        elif isinstance(node, ast.JoinedStr):
            skip |= _ids([node])
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.BinOp)
            and id(node) not in skip
            and (_is_int_ge2(node.left) or _is_int_ge2(node.right))
        ):
            out.add("H", node)

    # L: literal operands of atom calls (knob keywords are P / F / S).
    atoms = _tiling_names(tree)
    knobs = PLACEMENT_KNOBS | FORM_KNOBS | SWIZZLE_KNOBS
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call)
            and (_root_name(node.func) in atoms or _is_raw_call(node, var))
            and id(node) not in in_swizzle
            and id(node) not in waits  # W counts them
        ):
            continue
        values = list(node.args) + [
            k.value for k in node.keywords if k.arg not in knobs
        ]
        for v in values:
            for n in ast.walk(v):
                if _is_int_ge2(n) and id(n) not in in_swizzle:
                    out.add("L", n, f"{_name(node.func)}(... {n.value} ...)")
    return out


def exposure(source: str, var: str = "b") -> Exposure:
    """E1 to E6 of one kernel file's source text."""
    tree = ast.parse(source)
    out = Exposure()
    for name, n in raw_calls(tree, var).items():
        out.e1 += n
        out.where.append(("E1", n, name))
    tables = _ids(_table_assigns(tree))
    for node in _wait_sites(tree):
        out.e2 += 1
        out.where.append(("E2", node.lineno, ast.unparse(node)[:80]))
    in_branch = set()  # nodes inside a counted `if` test: count the branch once
    for node in ast.walk(tree):
        if isinstance(node, (ast.If, ast.IfExp)) and ARCH_RE.search(
            ast.unparse(node.test)
        ):
            in_branch |= {id(n) for n in ast.walk(node.test)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = _name(node.func)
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
    out.e6 = decisions(source, var).total
    return out


def main(argv: List[str]) -> int:
    verbose = "-v" in argv
    for arg in [a for a in argv if a != "-v"]:
        path, _, funcs = arg.partition("::")
        src = Path(path).read_text()
        d = decisions(src, functions=funcs.split(",") if funcs else None)
        per = " ".join(f"{k}={v}" for k, v in d.counts.items())
        if funcs:  # E1 to E5 are per file
            print(f"{Path(path).name + '::' + funcs:60} E6={d.total:4} ({per})")
            m = Exposure()
        else:
            m = exposure(src)
            print(
                f"{Path(path).name:40} E1={m.e1:4} E2={m.e2:3} E3={m.e3:3} E4={m.e4:3}"
                f" E5={m.e5:5} E6={d.total:4} ({per})"
            )
        if verbose:
            for row in m.where:
                if row[0] != "E1":
                    print("   ", *row)
            for row in d.where:
                print("    E6", *row)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
