#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# check_emission_order.py -- keep C++ builder calls from emitting ops in a
# compiler-dependent order.
#
# Every op the IR builder emits, constants included, takes the next SSA number.
# Python evaluates call arguments left to right; C and C++ leave the order
# unspecified (GCC goes right to left). So a call with two or more arguments
# that each emit an op, such as
#
#     rocke_b_add(b, rocke_b_mul(b, x, y), rocke_b_const_i32(b, 1))
#
# can number its ops differently from the Python twin, and byte identity then
# holds or breaks depending on the compiler. The fix is to bind the arguments to
# locals in the Python twin's order and make the call with plain values.
#
# A call through one of the SEQUENCED_CALLS macros is the other fix and is not a
# site: it passes its operands through a braced-init-list, whose elements the
# standard evaluates in the order they are written, so the ops are numbered
# left to right as in Python.
#
# An argument "emits" when it calls a rocke_b_* builder function other than the
# type and info helpers in NON_OP, or a function whose body emits. The second
# set is derived from every function and member function defined in the scanned
# trees, to a fixed point: a body that calls an emitting function emits too.
# A function defined in a file is resolved there first: a call in that file to
# a name the file defines uses the file's own definition, so a member such as
# Ev::at that emits nothing is not mistaken for a like-named emitter elsewhere,
# and a call to a name the file only declares uses every definition in the
# trees. A lambda bound to a name (auto f = [&](...) { ... };) emits the same
# way, but only within its own file, since its name is local, and shadows a
# function of the same name defined elsewhere. A lambda body inside an
# argument does not count, since it runs when the callee calls it, not while
# the arguments are evaluated, unless the argument calls it on the spot
# ([&] { ... }()).
#
# A callee the scan cannot see into is assumed to emit, because it may:
#   - a call to a parameter of the enclosing function or lambda (a function
#     pointer, a std::function or a template callable). A function that calls a
#     parameter and passes it the builder or a build context first emits too; one
#     that just runs fn(), such as an error boundary, does not;
#   - a call to a name that nothing in the scanned trees defines and that
#     receives the builder or a build context (b, ctx, x->b or x.b) as its
#     first argument, such as a callback held in a struct member. A macro
#     (an all-capitals name) and a cast are not such a call.
# A call may name explicit template arguments (f<N>(...)).
#
# This is a lexical scan, not a C++ parser: comments, string literals and
# preprocessor lines are ignored, a call is matched to a function by name only
# (a member call x.f(...) to the file's own f, if it defines one, whatever the
# type of x), and these are not seen: an emitting call hidden behind a macro,
# a callback called through a pointer expression ((*fn)(...)), a callback that
# does not receive the builder or a build context first and is not a parameter
# of the enclosing function, and a template argument list nested more than
# three deep.
#
# It scans platform/cpp/, platform/tests/instances/parity/, library/cpp/ and
# library/tests/parity/ (plus any --also directories) and fails on any site not
# in KNOWN_SITES, and on any KNOWN_SITES entry that no longer occurs.

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

PLATFORM = Path(__file__).resolve().parents[1]
ROCKE = PLATFORM.parent
CPP_ROOT = PLATFORM / "cpp"
DEFAULT_ROOTS = (
    CPP_ROOT,
    PLATFORM / "tests" / "instances" / "parity",
    ROCKE / "library" / "cpp",
    ROCKE / "library" / "tests" / "parity",
)
SUFFIXES = {".c", ".cpp", ".h", ".hpp"}

# rocke_b_* functions that return a type, a name or an existing value and emit
# nothing.
NON_OP = frozenset(
    {
        "rocke_b_fmoe_ensure_2byte_dtype",
        "rocke_b_fmoe_gemm_dtype_to_universal",
        "rocke_b_get_param",
        "rocke_b_io_ir_type",
        "rocke_b_mfma_atom_for_dtype",
        "rocke_b_quant_ir_type",
    }
)

# (path as scan() reports it, callee) -> occurrences allowed. Burn down only.
# Paths are relative to platform/, or to rocke/ for files outside it.
KNOWN_SITES: dict[tuple[str, str], int] = {}

# Macros that sequence their own operands, so a call through one is not a site.
# DENSE_OP (library/cpp/instances/gfx950/attention_dense_internal.hpp) expands to
# std::apply(rocke_b_<op>, std::tuple{b, ...}): the elements of a braced-init-list
# are evaluated in the order they are written, so the operands emit left to right
# as in Python. OP is that file family's shorter alias for it
# (library/cpp/instances/gfx950/attention_dense_persistent.cpp). A macro added
# here must sequence its operands the same way; add it with the expansion that
# shows it, and keep the name out of the scanned trees for anything else.
SEQUENCED_CALLS = frozenset({"DENSE_OP", "OP"})

# Explicit template arguments after a callee's name: <4>, <A, 2 * N>, up to three
# levels deep. The class leaves out '&', ';', '=' and parentheses so that a
# comparison such as "i < n && ok > (x)" is not read as a template call.
_TARGS = r"[\w:\s,+\-*]*"
_TARGS_2 = rf"<{_TARGS}>"
_TARGS_3 = rf"<{_TARGS}(?:{_TARGS_2}{_TARGS})*>"
_TEMPLATE_ARGS = rf"<{_TARGS}(?:{_TARGS_3}{_TARGS})*>"
_CALL = re.compile(rf"\b([A-Za-z_]\w*)\s*(?:{_TEMPLATE_ARGS})?\s*\(")
# Template arguments that belong to a call: they are followed by its "(".
_TEMPLATE_CALL = re.compile(rf"{_TEMPLATE_ARGS}(?=\s*\()")
_NOT_CALLS = frozenset({"if", "for", "while", "switch", "return", "sizeof", "defined"})
# Names that can stand before "(...) {" without being a function definition.
_NOT_DEFINITIONS = _NOT_CALLS | {"catch"}
# Names called like functions that are never an emitter the scan cannot see into,
# though they can receive the builder or a context: the casts and the
# unevaluated operators, the error boundary guard_builder (the ops it wraps are
# in the lambda at its call, which is part of the calling function), and the
# library functions that only reset, free or fill the object they are given.
_NOT_OPAQUE = _NOT_CALLS | {
    "static_cast",
    "reinterpret_cast",
    "const_cast",
    "dynamic_cast",
    "decltype",
    "alignof",
    "assert",
    "static_assert",
    "guard_builder",
    "memset",
    "memcpy",
    "memmove",
    "free",
    "calloc",
    "malloc",
    "strlen",
    "snprintf",
    "fprintf",
    "push_back",
}
# A call's "(" followed by the builder or a build context as the first argument;
# group 1 is the name when it is a bare b or ctx.
_BUILDER_FIRST = re.compile(r"\(\s*(?:(b|ctx)|[A-Za-z_]\w*\s*(?:->|\.)\s*b)\s*[,)]")
# Stands in a function's callees for a call to one of its parameters, or to a
# name the scan cannot see into, that receives the builder first. It is not an
# identifier, so no function can have this name.
_CALLBACK = "(callback)"
# Words that end a parameter declaration without naming the parameter.
_TYPE_WORDS = frozenset(
    {"void", "int", "unsigned", "long", "short", "char", "float", "double", "bool"}
)
_FUNCTION_POINTER = re.compile(r"\(\s*[*&]+\s*([A-Za-z_]\w*)\s*\)")
_IDENTIFIER = re.compile(r"[A-Za-z_]\w*")
# What may sit between a parameter list's ')' and the body's '{'.
_QUALIFIERS = re.compile(r"\)\s*(?:(?:const|noexcept|override|final|mutable)\s*)*$")
_NAME_BEFORE = re.compile(r"([A-Za-z_]\w*)\s*$")
# What may sit between a lambda's parameter list and its body.
_LAMBDA_TAIL = re.compile(
    r"(?:\s*(?:mutable|constexpr|noexcept)\b)*(?:\s*->\s*[\w:<>,\s*&]+?)?\s*$"
)
# "name = [" where the '[' opens a lambda's capture list.
_LAMBDA_BINDING = re.compile(r"\b([A-Za-z_]\w*)\s*=\s*\[")


@dataclass(frozen=True)
class Site:
    line: int
    callee: str


def strip_source(src: str) -> str:
    """Blank out comments, string/char literals and preprocessor lines.

    Newlines are kept so offsets still map to the original line numbers."""
    out: list[str] = []
    i, n = 0, len(src)
    at_line_start = True
    while i < n:
        c = src[i]
        if src.startswith("//", i) or (c == "#" and at_line_start):
            j = src.find("\n", i)
            j = n if j < 0 else j
            out.append(" " * (j - i))
            i = j
        elif src.startswith("/*", i):
            j = src.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out.append(re.sub(r"[^\n]", " ", src[i:j]))
            i = j
        elif c in "\"'":
            j = i + 1
            while j < n and src[j] != c and src[j] != "\n":
                j += 2 if src[j] == "\\" else 1
            end = min(j + 1, n)
            out.append(" " * (end - i))
            i = end
        else:
            out.append(c)
            if c == "\n":
                at_line_start = True
            elif not c.isspace():
                at_line_start = False
            i += 1
            continue
        at_line_start = False
    return "".join(out)


def _close(text: str, start: int) -> int:
    """Index of the bracket closing the one at start (len(text) if none)."""
    opening, closing = text[start], {"(": ")", "[": "]", "{": "}"}[text[start]]
    depth = 0
    for i in range(start, len(text)):
        if text[i] == opening:
            depth += 1
        elif text[i] == closing:
            depth -= 1
            if depth == 0:
                return i
    return len(text)


def _open(text: str, end: int) -> int:
    """Index of the '(' matching the ')' at end (-1 if none)."""
    depth = 0
    for i in range(end, -1, -1):
        if text[i] == ")":
            depth += 1
        elif text[i] == "(":
            depth -= 1
            if depth == 0:
                return i
    return -1


def _header(text: str, brace: int) -> tuple[str | None, str] | None:
    """For the '{' at brace: (name, parameter list text) of the function or
    lambda whose body it opens, or None if it opens something else. The name is
    None for a lambda: [captures](params) { ... }."""
    head = _QUALIFIERS.search(text, max(0, brace - 200), brace)
    if head is None:
        return None
    paren = _open(text, head.start())
    if paren < 0:
        return None
    params = text[paren + 1 : head.start()]
    before = text[max(0, paren - 200) : paren]
    if before.rstrip().endswith("]"):
        return None, params
    name = _NAME_BEFORE.search(before)
    if name is None or name.group(1) in _NOT_DEFINITIONS:
        return None
    return name.group(1), params


def _split_top(text: str) -> list[str]:
    """text split at the commas outside any bracket or template argument list."""
    parts, depth, start = [], 0, 0
    for i, c in enumerate(text):
        if c in "([{<":
            depth += 1
        elif c in ")]}" or (c == ">" and text[i - 1 : i] != "-"):
            depth -= 1
        elif c == "," and depth == 0:
            parts.append(text[start:i])
            start = i + 1
    parts.append(text[start:])
    return parts


def _parameters(params: str) -> dict[str, bool]:
    """{name: passed by value} of the parameters declared by a parameter list's
    text.

    A function pointer's name stands inside "(*name)"; any other declaration
    ends with its name. A declaration with no name (just a type) has none. A
    parameter is passed by value when its declaration has no '*', '&' or '<'."""
    names: dict[str, bool] = {}
    for decl in _split_top(params):
        decl = decl.split("=")[0]
        pointer = _FUNCTION_POINTER.search(decl)
        if pointer is not None:
            names[pointer.group(1)] = False
            continue
        words = list(_IDENTIFIER.finditer(re.sub(r"\[[^\]]*\]", "", decl)))
        if len(words) < 2 or words[-1].group(0) in _TYPE_WORDS:
            continue
        if decl[: words[-1].start()].rstrip().endswith("::"):
            continue  # a qualified type with no parameter name
        names[words[-1].group(0)] = re.search(r"[*&<]", decl) is None
    return names


@dataclass(frozen=True)
class _Scope:
    start: int  # index of the body's '{'
    end: int  # index after its '}'
    name: str | None  # None for a lambda
    params: frozenset[str]
    values: frozenset[str]  # the parameters passed by value


def _scopes(text: str) -> list[_Scope]:
    """Every function and lambda body in text (stripped), in order of position."""
    scopes = []
    for brace in (m.start() for m in re.finditer(r"\{", text)):
        header = _header(text, brace)
        if header is not None:
            name, params = header
            declared = _parameters(params)
            scopes.append(
                _Scope(
                    brace,
                    _close(text, brace) + 1,
                    name,
                    frozenset(declared),
                    frozenset(n for n, by_value in declared.items() if by_value),
                )
            )
    return scopes


def _params_at(scopes: list[_Scope], pos: int) -> frozenset[str]:
    """Parameters of every function and lambda whose body contains pos."""
    return frozenset().union(*(s.params for s in scopes if s.start <= pos < s.end))


def _values_at(scopes: list[_Scope], pos: int) -> frozenset[str]:
    """The parameters passed by value, of the scopes that contain pos."""
    return frozenset().union(*(s.values for s in scopes if s.start <= pos < s.end))


def _calls(text: str, scopes: list[_Scope]) -> Iterable[tuple[re.Match, list[_Scope]]]:
    """Every call in text, in order of position, with the scopes that contain it."""
    active: list[_Scope] = []
    following = 0
    for m in _CALL.finditer(text):
        while following < len(scopes) and scopes[following].start <= m.start():
            active.append(scopes[following])
            following += 1
        active = [s for s in active if s.end > m.start()]
        yield m, active


def _builder_first(text: str, open_paren: int, values: frozenset[str]) -> bool:
    """Whether the call whose '(' is at open_paren receives the builder or a build
    context first. A bare b or ctx that is one of values (a number, a flag) does
    not."""
    m = _BUILDER_FIRST.match(text, open_paren)
    return m is not None and m.group(1) not in values


def _is_lambda_body(text: str, brace: int) -> bool:
    """Whether the '{' at brace opens a lambda body."""
    tail = _LAMBDA_TAIL.search(text, max(0, brace - 200), brace)
    head = text[: tail.start() if tail else brace].rstrip()
    if head.endswith("]"):
        return True
    if head.endswith(")"):
        paren = _open(head, len(head) - 1)
        return paren > 0 and head[:paren].rstrip().endswith("]")
    return False


def _without_lambda_bodies(arg: str) -> str:
    """arg with the body of every lambda in it blanked out, except a lambda
    the argument calls on the spot."""
    out, i = arg, 0
    while True:
        i = out.find("{", i)
        if i < 0:
            return out
        if _is_lambda_body(out, i):
            j = _close(out, i)
            if not out[j + 1 :].lstrip().startswith("("):
                out = out[:i] + " " * (j + 1 - i) + out[j + 1 :]
        i += 1


def _lambda_body(text: str, capture: int) -> tuple[int, str] | None:
    """(index of '{', body) of the lambda whose capture list opens at capture,
    if it is one."""
    end = _close(text, capture)
    rest = end + 1
    while rest < len(text) and text[rest].isspace():
        rest += 1
    if rest < len(text) and text[rest] == "(":
        rest = _close(text, rest) + 1
    brace = text.find("{", rest)
    if brace < 0 or ";" in text[rest:brace] or not _is_lambda_body(text, brace):
        return None
    return brace, text[brace : _close(text, brace) + 1]


def _named_lambdas(text: str) -> dict[str, list[tuple[int, str]]]:
    """{name: [(index of '{', body), ...]} of every lambda bound to a name."""
    found: dict[str, list[tuple[int, str]]] = {}
    for m in _LAMBDA_BINDING.finditer(text):
        lambda_ = _lambda_body(text, m.end() - 1)
        if lambda_ is not None:
            found.setdefault(m.group(1), []).append(lambda_)
    return found


def named_lambdas(text: str) -> dict[str, str]:
    """{name: body} of every lambda bound to a name in text (stripped)."""
    return {
        name: "".join(body for _, body in bodies)
        for name, bodies in _named_lambdas(text).items()
    }


def _calls_an_op(names: Iterable[str]) -> bool:
    return any(
        n == _CALLBACK or (n.startswith("rocke_b_") and n not in NON_OP) for n in names
    )


def _call_names(body: str, params: frozenset[str], values: frozenset[str]) -> set[str]:
    """Names body calls, with each call to one of params replaced.

    A parameter shadows a function of the same name. A call to it that passes the
    builder or a build context first may emit, so it becomes _CALLBACK; any other
    call to it (an error boundary running fn()) is dropped. values are the
    parameters passed by value (see _builder_first)."""
    calls: set[str] = set()
    for m in _CALL.finditer(body):
        name = m.group(1)
        if name not in params:
            calls.add(name)
        elif _builder_first(body, m.end() - 1, values):
            calls.add(_CALLBACK)
    return calls


def _definitions(text: str, scopes: list[_Scope] | None = None) -> dict[str, set[str]]:
    """{name: names called} of every function defined in text (stripped).

    A call to a parameter of the function, or of a lambda inside it, is a call
    to _CALLBACK if it receives the builder first (see _call_names)."""
    scopes = _scopes(text) if scopes is None else scopes
    defs: dict[str, set[str]] = {}
    for scope in scopes:
        if scope.name is None:
            continue
        inside = [s for s in scopes if scope.start <= s.start < scope.end]
        calls = _call_names(
            text[scope.start : scope.end],
            frozenset().union(*(s.params for s in inside)),
            frozenset().union(*(s.values for s in inside)),
        )
        defs.setdefault(scope.name, set()).update(calls)
    return defs


def _opaque_callees(
    text: str, known: frozenset[str], scopes: list[_Scope]
) -> frozenset[str]:
    """Names text calls with the builder or a build context as the first
    argument that the scan cannot see into.

    Nothing in the scanned trees defines such a name (known holds every name
    that is defined) and text binds no lambda to it, so it is a callback held in
    a struct member, a function pointer or an emitter declared elsewhere. A
    macro, a cast and a std:: function are not such a name."""
    lambdas = _named_lambdas(text).keys()
    found: set[str] = set()
    for m, active in _calls(text, scopes):
        name = m.group(1)
        if (
            name in known
            or name in found
            or name in lambdas
            or name in _NOT_OPAQUE
            or name.startswith("rocke_b_")
            or name.isupper()
            or text[max(0, m.start() - 5) : m.start()] == "std::"
        ):
            continue
        values = frozenset().union(*(s.values for s in active))
        if _builder_first(text, m.end() - 1, values):
            found.add(name)
    return frozenset(found)


def _facts(
    texts: list[str],
    scopes: list[list[_Scope]],
    known: frozenset[str] = frozenset(),
) -> tuple[list[dict[str, set[str]]], list[frozenset[str]]]:
    """(each text's _definitions, each text's _opaque_callees).

    A function that calls one of its text's opaque callees calls _CALLBACK
    instead. known adds names that count as defined."""
    defs = [_definitions(t, sc) for t, sc in zip(texts, scopes)]
    known = known.union(*(d.keys() for d in defs))
    opaque = [_opaque_callees(t, known, sc) for t, sc in zip(texts, scopes)]
    for file_defs, names in zip(defs, opaque):
        for calls in file_defs.values():
            if calls & names:
                calls.difference_update(names)
                calls.add(_CALLBACK)
    return defs, opaque


def _resolve(
    files: list[dict[str, set[str]]], outer: frozenset[str] = frozenset()
) -> tuple[frozenset[str], list[set[str]]]:
    """(names that emit in some file, names that emit in each file).

    files holds each file's _definitions. A call to a name a file defines is
    resolved to that file's definitions, except a call from a function to its
    own name, which is a forwarder to a like-named function elsewhere; any other
    call is resolved to every definition, and to outer, which adds names that
    count as emitting."""
    local: list[set[str]] = [set() for _ in files]
    anywhere = set(outer)
    changed = True
    while changed:
        changed = False
        for defs, emitting in zip(files, local):
            for name, calls in defs.items():
                if name in emitting:
                    continue
                if _calls_an_op(calls) or any(
                    (c in emitting) if c in defs and c != name else (c in anywhere)
                    for c in calls
                ):
                    emitting.add(name)
                    anywhere.add(name)
                    changed = True
    return frozenset(anywhere), local


def _seen_from(
    defs: dict[str, set[str]], emitting: set[str], anywhere: frozenset[str]
) -> frozenset[str]:
    """Names that count as emitting in a file: its own definitions decide for
    the names it defines."""
    return frozenset((anywhere - defs.keys()) | emitting)


def emitting_functions(texts: Iterable[str]) -> frozenset[str]:
    """Names of the functions in texts (stripped sources) whose bodies emit."""
    texts = list(texts)
    defs, _ = _facts(texts, [_scopes(t) for t in texts])
    return _resolve(defs)[0]


def _with_local_lambdas(
    text: str, emitters: frozenset[str], scopes: list[_Scope]
) -> frozenset[str]:
    """emitters as text sees them: its named lambdas replace any function of the
    same name, and count when their bodies emit."""
    callees: dict[str, set[str]] = {}
    for name, bodies in _named_lambdas(text).items():
        calls = callees.setdefault(name, set())
        for brace, body in bodies:
            calls |= _call_names(
                body, _params_at(scopes, brace), _values_at(scopes, brace)
            )
    if not callees:
        return emitters
    anywhere, (emitting,) = _resolve([callees], emitters)
    return _seen_from(callees, emitting, anywhere)


def _arguments(src: str, open_paren: int) -> list[str]:
    """Top-level argument texts of the call whose '(' is at open_paren."""
    depth, start, args = 0, open_paren + 1, []
    i = open_paren
    while i < len(src):
        c = src[i]
        if c == "<" and src[:i].rstrip()[-1:] not in ("", "(", ","):
            template = _TEMPLATE_CALL.match(src, i)
            if template is not None:  # its commas do not separate arguments
                i = template.end()
                continue
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
            if depth == 0:
                args.append(src[start:i])
                return args
        elif c == "," and depth == 1:
            args.append(src[start:i])
            start = i + 1
        i += 1
    return args


def _emits(arg: str, emitters: frozenset[str], params: frozenset[str]) -> bool:
    names = _CALL.findall(_without_lambda_bodies(arg))
    return _calls_an_op(names) or any(
        name in emitters or name in params for name in names
    )


def _sites(
    text: str, emitters: frozenset[str], scopes: list[_Scope] | None = None
) -> list[Site]:
    scopes = _scopes(text) if scopes is None else scopes
    emitters = _with_local_lambdas(text, emitters, scopes)
    sites: list[Site] = []
    for m, active in _calls(text, scopes):
        if m.group(1) in _NOT_CALLS or m.group(1) in SEQUENCED_CALLS:
            continue
        params = frozenset().union(*(s.params for s in active))
        args = _arguments(text, m.end() - 1)
        if sum(_emits(a, emitters, params) for a in args) >= 2:
            sites.append(Site(text.count("\n", 0, m.start()) + 1, m.group(1)))
    return sites


def find_sites(src: str, emitters: frozenset[str] = frozenset()) -> list[Site]:
    """Calls in src with two or more op-emitting arguments.

    emitters adds functions to count as emitting; by default only rocke_b_*
    calls, functions defined in src and the callees the scan cannot see into
    (see the top of this file) do."""
    text = strip_source(src)
    scopes = _scopes(text)
    (defs,), (opaque,) = _facts([text], [scopes], frozenset(emitters))
    anywhere, (emitting,) = _resolve([defs], frozenset(emitters))
    return _sites(text, _seen_from(defs, emitting, anywhere) | opaque, scopes)


def _display(path: Path) -> str:
    for base in (PLATFORM, ROCKE, Path.cwd()):
        if path.is_relative_to(base):
            return path.relative_to(base).as_posix()
    return path.as_posix()


def scan(roots: Iterable[Path]) -> dict[str, list[Site]]:
    """{path (see _display): sites} for every C/C++ file under roots."""
    paths = sorted(
        {
            p.resolve()
            for root in roots
            for p in Path(root).rglob("*")
            if p.is_file() and p.suffix in SUFFIXES
        }
    )
    texts = {
        p: strip_source(p.read_text(encoding="utf-8", errors="replace")) for p in paths
    }
    scopes = [_scopes(text) for text in texts.values()]
    defs, opaque = _facts(list(texts.values()), scopes)
    anywhere, emitting = _resolve(defs)
    found = {}
    for (path, text), file_defs, file_opaque, file_scopes, file_emitting in zip(
        texts.items(), defs, opaque, scopes, emitting
    ):
        seen = _seen_from(file_defs, file_emitting, anywhere) | file_opaque
        sites = _sites(text, seen, file_scopes)
        if sites:
            found[_display(path)] = sites
    return found


def problems(found: dict[str, list[Site]]) -> list[str]:
    """Sites beyond KNOWN_SITES, and KNOWN_SITES entries that no longer occur."""
    out = []
    counts = Counter()
    for rel, sites in sorted(found.items()):
        for site in sites:
            counts[rel, site.callee] += 1
            if counts[rel, site.callee] > KNOWN_SITES.get((rel, site.callee), 0):
                out.append(
                    f"{rel}:{site.line}: {site.callee}(...) has two or more "
                    "arguments that emit ops; bind them to locals in the Python "
                    "twin's order (C++ leaves argument evaluation order unspecified)"
                )
    for (rel, callee), allowed in sorted(KNOWN_SITES.items()):
        if counts[rel, callee] < allowed:
            out.append(
                f"{rel}: KNOWN_SITES allows {allowed} {callee} site(s) but "
                f"{counts[rel, callee]} remain; lower or delete the entry"
            )
    return out


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--also",
        action="append",
        default=[],
        type=Path,
        metavar="DIR",
        help="also scan the C/C++ files under DIR",
    )
    args = parser.parse_args(argv)
    errors = problems(scan([*DEFAULT_ROOTS, *args.also]))
    for line in errors:
        print(line, file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
