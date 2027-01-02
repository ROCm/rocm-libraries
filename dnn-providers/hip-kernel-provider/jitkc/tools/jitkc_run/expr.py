# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Safe arithmetic expressions for run specs and --tensors/--derive: names, numbers, + - * / // % **,
comparisons, `a if c else b`, and the calls ceil_div, min, max, abs, int. Works on ints and NumPy arrays
(hook coordinates are evaluated over index grids)."""
import ast

FUNCS = {
    "ceil_div": lambda a, b: -(-a // b),
    "min": min,
    "max": max,
    "abs": abs,
    "int": int,
}
_OK = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Compare,
    ast.BoolOp,
    ast.IfExp,
    ast.Call,
    ast.Name,
    ast.Load,
    ast.Constant,
    ast.Tuple,
    ast.List,
    ast.operator,
    ast.unaryop,
    ast.cmpop,
    ast.boolop,
)


class ExprError(ValueError):
    pass


def compile_expr(text):
    try:
        tree = ast.parse(str(text), mode="eval")
    except SyntaxError as e:
        raise ExprError("bad expression %r: %s" % (text, e.msg))
    for n in ast.walk(tree):
        if not isinstance(n, _OK):
            raise ExprError(
                "expression %r: %s is not allowed" % (text, type(n).__name__)
            )
        if isinstance(n, ast.Call) and not (
            isinstance(n.func, ast.Name) and n.func.id in FUNCS
        ):
            raise ExprError(
                "expression %r: only %s may be called"
                % (text, ", ".join(sorted(FUNCS)))
            )
    return compile(tree, "<expr>", "eval")


def names(text):
    return {
        n.id
        for n in ast.walk(ast.parse(str(text), mode="eval"))
        if isinstance(n, ast.Name)
    } - set(FUNCS)


def evaluate(text, env):
    if isinstance(text, (int, float)):
        return text
    code = compile_expr(text)
    missing = names(text) - set(env)
    if missing:
        raise ExprError(
            "expression %r needs %s (not in the problem, knobs or derived params)"
            % (text, ", ".join(sorted(missing)))
        )
    return eval(code, {"__builtins__": {}}, dict(FUNCS, **env))


def shape(text, env):
    """'rows, cols' -> (rows, cols) as ints."""
    if isinstance(text, (list, tuple)):
        return tuple(int(evaluate(t, env)) for t in text)
    v = evaluate("(" + str(text) + ",)", env)
    return tuple(int(x) for x in v)
