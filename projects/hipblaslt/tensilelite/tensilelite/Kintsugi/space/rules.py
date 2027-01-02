# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Inventory of the places where the solution generator refuses a configuration.

A rule is a catalog record of a ``reject()`` call, a direct ``Valid = False`` write or a
``raise``, in the solution derivation, its validators or the execution-policy
normalizer. Rules are found by reading the generator's syntax tree, so the inventory
follows the code. A rule explains a refusal. It never asserts that anything is legal.
"""

from __future__ import annotations

import ast
import hashlib
from functools import cache
from pathlib import Path

from .schema import identity

GENERATOR = Path(__file__).resolve().parents[2]


def rule_modules() -> list[Path]:
    """The modules that derive and validate a solution, and so can refuse one.

    ``ExecutionPolicy.py`` normalizes the policy of every stored entry before it is
    derived and refuses an unsupported one by raising ``UnsupportedExecutionPolicy``.
    """
    structs = GENERATOR / "SolutionStructs"
    return [
        structs / "Solution.py",
        *sorted((structs / "Validators").glob("*.py")),
        GENERATOR / "ExecutionPolicy.py",
    ]


def _is_reject(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    called = node.func
    name = called.id if isinstance(called, ast.Name) else getattr(called, "attr", None)
    return name == "reject"


def _is_invalidation(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Constant)
        and node.value.value is False
        and any(
            isinstance(target, ast.Subscript)
            and isinstance(target.slice, ast.Constant)
            and target.slice.value == "Valid"
            for target in node.targets
        )
    )


def rule_kind(node: ast.AST) -> str | None:
    if _is_reject(node):
        return "reject"
    if _is_invalidation(node):
        return "invalidate"
    return "raise" if isinstance(node, ast.Raise) else None


def state_keys(node: ast.AST) -> list[str]:
    """The state keys an expression names as constant subscripts, in source order."""
    found = {}
    for part in ast.walk(node):
        if (
            isinstance(part, ast.Subscript)
            and isinstance(part.slice, ast.Constant)
            and isinstance(part.slice.value, str)
        ):
            found.setdefault(part.slice.value, (part.lineno, part.col_offset))
    return sorted(found, key=found.get)


def _raises(node: ast.AST) -> str | None:
    """The name of the exception class a ``raise`` statement raises, if it names one."""
    if not isinstance(node, ast.Raise) or node.exc is None:
        return None
    raised = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
    if isinstance(raised, ast.Name):
        return raised.id
    return raised.attr if isinstance(raised, ast.Attribute) else None


def _message(node: ast.AST) -> str:
    """The constant text of a rule's message, with ``{}`` where a value is computed."""
    if isinstance(node, ast.Call):
        parts = node.args[2:] if _is_reject(node) else node.args
    elif isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call):
        parts = node.exc.args
    else:
        parts = []
    texts = []
    for part in parts:
        for piece in ast.walk(part):
            if isinstance(piece, ast.Constant) and isinstance(piece.value, str):
                texts.append(piece.value)
            elif isinstance(piece, ast.FormattedValue):
                texts.append("{}")
    return " ".join(" ".join(texts).split())


class _Survey(ast.NodeVisitor):
    """The rules of one module, each with the state keys its innermost ``if`` guard names."""

    def __init__(self, module: str):
        self.module = module
        self.functions: list[str] = []
        self.guards: list[ast.AST] = []
        self.rules: list[dict] = []
        self.spans: list[tuple[int, int]] = []
        self.seen: dict[tuple, int] = {}

    def visit_FunctionDef(self, node):
        self.functions.append(node.name)
        self.generic_visit(node)
        self.functions.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_If(self, node):
        self.visit(node.test)
        self.guards.append(node.test)
        for statement in node.body:
            self.visit(statement)
        self.guards.pop()
        for statement in node.orelse:
            self.visit(statement)

    def generic_visit(self, node):
        kind = rule_kind(node)
        if kind:
            function = ".".join(self.functions) or "<module>"
            syntax = hashlib.sha256(ast.dump(node).encode("utf-8")).hexdigest()[:16]
            key = (function, kind, syntax)
            ordinal = self.seen[key] = self.seen.get(key, -1) + 1
            fields = [name for guard in self.guards[-1:] for name in state_keys(guard)]
            if kind == "reject":
                fields += [name for name in state_keys(node) if name not in fields]
            self.rules.append(
                {
                    "id": identity(
                        "rule",
                        {
                            "module": self.module,
                            "function": function,
                            "kind": kind,
                            "syntax": syntax,
                            "ordinal": ordinal,
                        },
                    ),
                    "kind": kind,
                    "module": self.module,
                    "function": function,
                    "syntax": syntax,
                    "ordinal": ordinal,
                    "line": node.lineno,
                    "column": node.col_offset,
                    "message": _message(node),
                    "fields": fields,
                    "incidence": "static",
                }
            )
            if kind == "raise":
                self.rules[-1]["raises"] = _raises(node)
            self.spans.append((node.lineno, node.end_lineno or node.lineno))
        super().generic_visit(node)


@cache
def _surveys() -> tuple[tuple[dict, tuple[int, int]], ...]:
    """Every rule with the lines its statement or call spans in the source."""
    found = []
    for path in rule_modules():
        survey = _Survey(path.relative_to(GENERATOR).as_posix())
        survey.visit(ast.parse(path.read_text(encoding="utf-8")))
        found.extend(zip(survey.rules, survey.spans))
    return tuple(found)


@cache
def _inventory() -> tuple[dict, ...]:
    return tuple(rule for rule, _ in _surveys())


@cache
def _sites_by_line() -> dict:
    """Per module and line, the rules whose syntax covers that line, innermost first."""
    found: dict = {}
    for rule, (first, last) in _surveys():
        for line in range(first, last + 1):
            found.setdefault((rule["module"], line), []).append((last - first, rule["id"]))
    return {key: sorted(rules) for key, rules in found.items()}


def rules_at(filename: str, line: int) -> list[str]:
    """The narrowest rules whose syntax spans this line of a generator module.

    A rejection is recorded at the line the generator was executing, which may be any
    line of a call that spans several. Only the rule whose own source covers that line
    is named, never a neighbour found by guessing.
    """
    try:
        module = Path(filename).resolve().relative_to(GENERATOR).as_posix()
    except ValueError:
        return []
    found = _sites_by_line().get((module, line), [])
    return [rule for width, rule in found if width == found[0][0]]


def rule_inventory() -> list[dict]:
    """Every refusal site of the generator, in module and source order."""
    return [dict(rule, fields=list(rule["fields"])) for rule in _inventory()]


@cache
def _raise_sites() -> dict:
    return {
        (rule["module"], rule["line"]): rule["raises"]
        for rule in _inventory()
        if rule["kind"] == "raise" and rule.get("raises")
    }


def raised_by_rule(error: BaseException) -> tuple[str, int] | None:
    """The site of the inventory's ``raise`` that raised this error, if one did.

    The error must leave the generator from a ``raise`` statement of the rule
    inventory that names the error's own class. An error raised anywhere else, such as
    a failed division or a format string that does not fit its arguments, is not a
    refusal, because no rule decided it.
    """
    trace = error.__traceback__
    last = None
    while trace is not None:
        last, trace = trace, trace.tb_next
    if last is None:
        return None
    filename, line = last.tb_frame.f_code.co_filename, last.tb_lineno
    try:
        module = Path(filename).resolve().relative_to(GENERATOR).as_posix()
    except ValueError:
        return None
    if _raise_sites().get((module, line)) != type(error).__name__:
        return None
    return filename, line
