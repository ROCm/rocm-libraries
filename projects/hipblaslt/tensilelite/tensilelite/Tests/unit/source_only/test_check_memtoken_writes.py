# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Only the GIR frame recorder writes memory tokens.

`Components/GirFrame/Recorder.py` owns the token tables and cursors (`states.ldsTokens`) and is the
one module that puts a token on an instruction. Outside it, no package module may:

- call rocisa's token API: `setMemToken`, directly, as a bound method or through `getattr`, or
  `MemTokenData`, under any name;
- write an instruction's `memToken` field, which rocisa binds read-write, by assignment, `del` or
  `setattr`;
- write a TDM component's `mem_token`, which `girTagTensorLoads` also reads, or the tagger
  callbacks `_tagLoad` and `_tagStore` that `tdmIssue` and `tdmStore` bind with it;
- write `ldsTokens` or anything reached through it, by assignment, augmented assignment, `del`,
  `setattr` or a mutating method, also through a local name bound to it;
- import or call the recorder's token helpers `_attachTokens` and `_stamp`, or `dropTokens`
  outside the modules that strip tokens.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

_PACKAGE_DIR = Path(__file__).resolve().parents[3]
_RECORDER = "Components/GirFrame/Recorder.py"
_DROP_CALLERS = frozenset({"GirContract.py", "Components/GirFrame/Finalize.py", "Lowering/gir_to_rocisa.py"})
_PRIVATE_HELPERS = frozenset({"_attachTokens", "_stamp"})
_TDM_TOKEN_FIELDS = frozenset({"mem_token", "_tagLoad", "_tagStore"})
_MUTATORS = frozenset({"append", "extend", "insert", "pop", "popitem", "remove", "clear", "update",
                       "setdefault", "sort", "reverse"})
_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)


def _ownNodes(scope):
    """The nodes of `scope` outside the functions nested in it."""
    stack = list(ast.iter_child_nodes(scope))
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(node, _SCOPES):
            stack.extend(ast.iter_child_nodes(node))


def _reachesTokens(node, aliases):
    """Whether `node` is `ldsTokens`, or a field or item reached through it or through a name
    bound to it."""
    while True:
        if isinstance(node, ast.Attribute):
            if node.attr == "ldsTokens":
                return True
            node = node.value
        elif isinstance(node, ast.Subscript):
            node = node.value
        elif isinstance(node, ast.Name):
            return node.id in aliases
        else:
            return False


def _aliases(nodes):
    """The local names bound to `ldsTokens` or to something reached through it."""
    aliases = set()
    while True:
        found = set(aliases)
        for node in nodes:
            if isinstance(node, ast.Assign) and _reachesTokens(node.value, aliases):
                found.update(t.id for t in node.targets if isinstance(t, ast.Name))
            elif isinstance(node, (ast.For, ast.comprehension)) and _reachesTokens(node.iter, aliases) \
                    and isinstance(node.target, ast.Name):
                found.add(node.target.id)
        if found == aliases:
            return aliases
        aliases = found


def _targets(node):
    if isinstance(node, (ast.Tuple, ast.List)):
        for elt in node.elts:
            yield from _targets(elt)
    else:
        yield node


def _writes(target, aliases):
    """What writing `target` writes: "memToken", a TDM token field, "ldsTokens" or None."""
    if isinstance(target, ast.Attribute) and target.attr == "memToken":
        return "memToken"
    if isinstance(target, ast.Attribute) and target.attr in _TDM_TOKEN_FIELDS:
        return target.attr
    if isinstance(target, ast.Attribute) and target.attr == "ldsTokens":
        return "ldsTokens"
    if isinstance(target, (ast.Attribute, ast.Subscript)) and _reachesTokens(target.value, aliases):
        return "ldsTokens"
    return None


def _constant(node, value):
    return isinstance(node, ast.Constant) and node.value == value


def _find_token_writes(source: str, rel: str = "module.py") -> list[tuple[int, str, str]]:
    """`(lineno, kind, name)` for every memory-token write in `source`, the module at package path
    `rel`."""
    tree = ast.parse(source)
    tokenData = {"MemTokenData"}
    findings = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "MemTokenData":
                    tokenData.add(alias.asname or alias.name)
                if (node.module or "").endswith("Recorder"):
                    if alias.name in _PRIVATE_HELPERS \
                            or (alias.name == "dropTokens" and rel not in _DROP_CALLERS):
                        findings.append((node.lineno, "token helper", alias.name))

    for scope in [tree] + [node for node in ast.walk(tree) if isinstance(node, _SCOPES)]:
        nodes = list(_ownNodes(scope))
        aliases = _aliases(nodes)
        for node in nodes:
            targets = []
            if isinstance(node, ast.Assign):
                targets = node.targets
            elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
                targets = [node.target]
            elif isinstance(node, ast.Delete):
                targets = node.targets
            for target in targets:
                for leaf in _targets(target):
                    what = _writes(leaf, aliases)
                    if what:
                        findings.append((node.lineno, what, "write"))
            if isinstance(node, ast.Attribute):
                if node.attr == "setMemToken":
                    findings.append((node.lineno, "setMemToken", node.attr))
                elif node.attr == "MemTokenData":
                    findings.append((node.lineno, "MemTokenData", node.attr))
                elif node.attr == "dropTokens" and rel not in _DROP_CALLERS:
                    findings.append((node.lineno, "token helper", node.attr))
                elif node.attr in _PRIVATE_HELPERS and isinstance(node.value, ast.Name) \
                        and node.value.id == "Recorder":
                    findings.append((node.lineno, "token helper", node.attr))
            if not isinstance(node, ast.Call):
                continue
            func, args = node.func, node.args
            if isinstance(func, ast.Name) and func.id in tokenData:
                findings.append((node.lineno, "MemTokenData", func.id))
            elif isinstance(func, ast.Name) and func.id == "getattr" and len(args) >= 2 \
                    and _constant(args[1], "setMemToken"):
                findings.append((node.lineno, "setMemToken", "getattr"))
            elif isinstance(func, ast.Name) and func.id in ("setattr", "delattr") and len(args) >= 2:
                if _constant(args[1], "memToken"):
                    findings.append((node.lineno, "memToken", func.id))
                elif isinstance(args[1], ast.Constant) and args[1].value in _TDM_TOKEN_FIELDS:
                    findings.append((node.lineno, args[1].value, func.id))
                elif _constant(args[1], "ldsTokens") or _reachesTokens(args[0], aliases):
                    findings.append((node.lineno, "ldsTokens", func.id))
            elif isinstance(func, ast.Attribute) and func.attr in _MUTATORS \
                    and _reachesTokens(func.value, aliases):
                findings.append((node.lineno, "ldsTokens", func.attr))
    return sorted(set(findings))


@pytest.mark.parametrize("snippet, kind", [
    ("inst.setMemToken(data)", "setMemToken"),
    ("tag = inst.setMemToken\ntag(data)", "setMemToken"),
    ("getattr(inst, 'setMemToken')(data)", "setMemToken"),
    ("MemTokenData([0, 1])", "MemTokenData"),
    ("rocisa.container.MemTokenData([0])", "MemTokenData"),
    ("from rocisa.container import MemTokenData as Tok\nTok([0])", "MemTokenData"),
    ("inst.memToken = other.memToken", "memToken"),
    ("del inst.memToken", "memToken"),
    ("setattr(inst, 'memToken', token)", "memToken"),
    ("comp.mem_token = [0]", "mem_token"),
    ("store._tagStore = tag", "_tagStore"),
    ("del comp._tagLoad", "_tagLoad"),
    ("setattr(comp, 'mem_token', [0])", "mem_token"),
    ("writer.states.ldsTokens.readIdx = 1", "ldsTokens"),
    ("states.ldsTokens = LdsTokenState()", "ldsTokens"),
    ("states.ldsTokens.split[0][1] = 3", "ldsTokens"),
    ("states.ldsTokens.readIdx += 1", "ldsTokens"),
    ("states.ldsTokens.split.append([0, 1])", "ldsTokens"),
    ("del states.ldsTokens.dcp['A']", "ldsTokens"),
    ("setattr(states.ldsTokens, 'readIdx', 1)", "ldsTokens"),
    ("def f(states):\n    t = states.ldsTokens\n    t.readIdx = 2", "ldsTokens"),
    ("def f(states):\n    for row in states.ldsTokens.split:\n        row[0] = 0", "ldsTokens"),
    ("from .GirFrame.Recorder import _attachTokens", "token helper"),
    ("Recorder._stamp(inst, data)", "token helper"),
    ("from ..Components.GirFrame.Recorder import dropTokens", "token helper"),
    ("Recorder.dropTokens(module)", "token helper"),
])
def test_detects_token_writes(snippet, kind):
    assert kind in {k for _, k, _ in _find_token_writes(snippet, "KernelWriter.py")}


@pytest.mark.parametrize("snippet, rel", [
    ("# inst.setMemToken(MemTokenData([0]))\n", "KernelWriter.py"),
    ("memToken = inst.getMemToken()\n", "KernelWriter.py"),
    ("render(memToken=inst.getMemToken())\n", "KernelWriter.py"),
    ("class Load:\n    mem_token = None\n    _tagLoad = None\n", "Components/TensorDataMover.py"),
    ("girTagTensorLoads(writer, load, tiles, comp.mem_token)\n", "KernelWriterAssembly.py"),
    ("def f(states):\n    t = states.ldsTokens\n    return t.split[t.readIdx]\n", "Component.py"),
    ("def f(writer):\n    t = writer.thing\n    t.readIdx = 1\n", "Component.py"),
    ("def f(states):\n    t = states.ldsTokens\ndef g(t):\n    t.readIdx = 1\n", "Component.py"),
    ("recorderOf(writer).ldsAccess(inst, operand('A'), READ, [0])\n", "KernelWriter.py"),
    ("from .Components.GirFrame.Recorder import dropTokens\ndropTokens([item])\n", "GirContract.py"),
])
def test_ignores_non_writes(snippet, rel):
    assert _find_token_writes(snippet, rel) == []


def test_the_package_writes_tokens_only_in_the_recorder():
    offenders = []
    for path in sorted(_PACKAGE_DIR.rglob("*.py")):
        rel = path.relative_to(_PACKAGE_DIR).as_posix()
        if rel.startswith("Tests/") or rel == _RECORDER:
            continue
        for lineno, kind, name in _find_token_writes(path.read_text(encoding="utf-8"), rel):
            offenders.append(f"{rel}:{lineno}: {kind} ({name})")
    assert offenders == [], "memory-token writes outside %s:\n%s" % (_RECORDER, "\n".join(offenders))
