# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Behaviour no test names (tree check `untested`, rkmon_lib/tree_checks.py): what the PR adds, changes or deletes
that no test at the head names, in three forms, each a rule for any repository.

- deleted tests (flags): test functions the PR deletes (from a test file it changes, or with a test file it deletes)
  that were the last tests naming a product symbol: a name the test reads through its file's imports (`from M import
  X`, `import M as m` then `m.X`) whose module is product code that still has it at the head, and that no test file
  there, pending records and helpers included, names. A test the head still defines in any test file is moved, not
  deleted; a test that reads a symbol the PR removes from the product code goes with that code, and is no item;
- refusals (leads): a refusal the PR adds to the product code (a Python `raise X("...")`, a C++ `throw X("...")`) whose
  message no test file holds. The message's longest literal stretch, format fields cut out, is looked for in the
  tests' text, letters and digits only; a test's `match=` pattern (or assertRaisesRegex pattern) that the message holds
  counts too. A message with no literal stretch of MIN_MESSAGE characters is not read. Leads: a test may reach a
  refusal without its message, and many are guards no caller can reach;
- changed expectations (leads): the families whose recorded expectations the PR changes (the golden_files data: JSON
  whose entries change) that no test of the kind that runs the family's code (numeric_tests) names, by its name or the
  name of a family it belongs to (`named`), one item for each file. Leads: a test may run a family it does not name.

`check` gives the deleted tests first, then the changed expectations, then the refusals, one item for each file
(`by_file`: a file's several refusals in one item that lists their lines).

The tests are the files under the project roots that rkmon_lib/hybrid/common.is_test_path takes for tests, of the
source kinds TEST_KINDS; the product code is every other file of PRODUCT_KINDS there.

Data (tree_checks.*): project_roots, the folders read (blank: the watched folder); golden_files and numeric_tests,
glob patterns of paths from the repository's root (fnmatch: `*` crosses folders); golden_family, a regular expression
whose first group is the family in a changed entry's path, its JSON keys joined by "/". The changed-expectations form
runs only when all three of its values are set.
"""

from __future__ import annotations

import ast
import builtins
import fnmatch
import keyword
import re

from .hybrid.common import is_test_path
from .prtree import project_roots
from .source_text import STRING, leaves, literals, norm, prose_lines

TEST_KINDS = (
    ".py",
    ".cpp",
    ".cc",
    ".cxx",
    ".c",
    ".h",
    ".hpp",
    ".hxx",
    ".inc",
    ".cmake",
    ".yaml",
    ".yml",
)
PRODUCT_KINDS = (".py", ".cpp", ".cc", ".cxx", ".c", ".h", ".hpp", ".hxx")
MIN_MESSAGE = 12  # a message's shortest literal stretch that is looked for (letters, digits and single spaces)
MIN_PATTERN = (
    16  # a test's match pattern's shortest stretch that counts as naming a message
)
STATEMENT_LINES = 8  # a refusal statement's lines read from the raise or throw
SHOWN = 4  # names an item lists
SHOWN_LINES = 12  # lines an item of a file's refusals lists

RAISE = re.compile(r"^\s*(?:raise|throw)\s+(?:new\s+)?([A-Za-z_][\w.:]*)\s*\(")
FIELD = re.compile(r"\{[^{}]*\}|%[-#0 +]*\d*(?:\.\d+)?[sdifgxrc]|\\[nt]")
MATCH = re.compile(
    r"""(?:\bmatch\s*=\s*|assertRaisesRegexp?\([^,()]*,\s*)[rRbBuU]{0,2}("(?:[^"\\\n]|\\.)*"|'(?:[^'\\\n]|\\.)*')"""
)
REGEX_PARTS = re.compile(r"\\.|[.][*+?]|\[[^\]]*\]|[()|^$*+?]")
TEST_DEF = re.compile(r"^([ \t]*)(?:async[ \t]+)?def[ \t]+(test\w*)[ \t]*\(", re.M)
WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
IGNORED = set(keyword.kwlist) | set(dir(builtins))  # never a product symbol


def statement(lines: list[str], at: int) -> str:
    """The statement that starts on line AT (1-based) of LINES: that line and the ones after it, up to STATEMENT_LINES,
    until its parentheses close (the string literals' own are not counted)."""
    out, depth = [], 0
    for line in lines[at - 1 : at - 1 + STATEMENT_LINES]:
        out.append(line)
        bare = STRING.sub("", line)
        depth += bare.count("(") - bare.count(")")
        if depth <= 0:
            break
    return "\n".join(out)


def fragment(parts: list[str]) -> str:
    """The longest stretch of a message's literal PARTS once format fields are cut out, normalised (norm); "" when
    none has MIN_MESSAGE characters."""
    pieces = [norm(p) for part in parts for p in FIELD.split(part)]
    best = max(pieces, key=len, default="")
    return best if len(best) >= MIN_MESSAGE else ""


def match_pieces(text: str) -> set[str]:
    """The stretches of the match patterns a test file's text holds (`match=`, assertRaisesRegex), normalised, of at
    least MIN_PATTERN characters."""
    out = set()
    for m in MATCH.finditer(text):
        for piece in REGEX_PARTS.split(m.group(1)[1:-1]):
            p = norm(piece)
            if len(p) >= MIN_PATTERN:
                out.add(p)
    return out


class Tests:
    """The test files under ROOTS at the head: their text, all of it normalised (norm), the test functions they
    define, the words they hold and their match patterns' stretches."""

    def __init__(self, trees, roots_: list[str]):
        paths = [
            p
            for root in roots_
            for p in trees.files(trees.head, root)
            if is_test_path(p) and p.endswith(TEST_KINDS)
        ]
        self.texts = {
            p: t for p, t in trees.texts(trees.head, paths).items() if t is not None
        }
        self.normed = " | ".join(norm(t) for t in self.texts.values())
        self.defined = {
            m.group(2)
            for p, t in self.texts.items()
            if p.endswith(".py")
            for m in TEST_DEF.finditer(t)
        }
        self.words = {w for t in self.texts.values() for w in WORD.findall(t)}
        self.patterns = {x for t in self.texts.values() for x in match_pieces(t)}


def _short(text: str, n: int = 90) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 3] + "..."


def refusals(trees, tests: Tests, roots_: list[str]) -> list[dict]:
    """Each refusal the PR adds to the product code under ROOTS_ whose message no test holds: {"at", "what",
    "exception", "message"}."""
    items = []
    for path, d in sorted(trees.diff.items()):
        if is_test_path(path) or not path.endswith(PRODUCT_KINDS):
            continue
        if not any(path.startswith(r + "/") for r in roots_):
            continue
        lines = None
        for at, added in d["lines"]:
            m = RAISE.match(added)
            if not m:
                continue
            if lines is None:
                lines = (trees.text(trees.head, path) or "").split("\n")
            parts = literals(statement(lines, at))
            frag = fragment(parts)
            if not frag or frag in tests.normed:
                continue
            whole = norm(" ".join(parts))
            if any(p in whole for p in tests.patterns):
                continue
            items.append(
                {
                    "at": f"{path}:{at}",
                    "what": f"the PR adds the refusal {m.group(1)}(\"{_short(' '.join(parts))}\"), and no test "
                    "holds its message: nothing shows that it refuses",
                    "exception": m.group(1),
                    "message": " ".join(parts),
                }
            )
    return items


def by_file(items: list[dict]) -> list[dict]:
    """The refusal ITEMS as the check gives them, leads: a file's one refusal as it is, a file's several as one item at
    the first, with each line (SHOWN_LINES of them) and the first message."""
    files: dict[str, list[dict]] = {}
    for x in items:
        files.setdefault(x["at"].rsplit(":", 1)[0], []).append(x)
    out = []
    for path, found in files.items():
        first = found[0]
        if len(found) == 1:
            out.append({"at": first["at"], "what": first["what"], "lead": True})
            continue
        lines = [x["at"].rsplit(":", 1)[1] for x in found]
        shown = ", ".join(lines[:SHOWN_LINES]) + (
            f" +{len(lines) - SHOWN_LINES}" if len(lines) > SHOWN_LINES else ""
        )
        out.append(
            {
                "at": first["at"],
                "what": f"the PR adds {len(found)} refusals whose messages no test holds (lines {shown}; the first "
                f"{first['exception']}(\"{_short(first['message'], 60)}\")): nothing shows that they refuse",
                "lead": True,
            }
        )
    return out


def _deleted(trees, tests: Tests) -> dict[str, set[int]]:
    """path at the merge base -> the first lines of the test functions the PR deletes there: its file deleted, or its
    `def` line removed, and no test file at the head defines it."""
    out: dict[str, set[int]] = {
        c["old"]: set()
        for c in trees.changes
        if c["status"] == "D" and c["old"].endswith(".py") and is_test_path(c["old"])
    }
    for path, d in trees.diff.items():
        if path.endswith(".py") and is_test_path(path):
            ats = {
                at
                for at, line in d.get("removed") or []
                if (m := TEST_DEF.match(line)) and m.group(2) not in tests.defined
            }
            if ats:
                out[d.get("old") or path] = ats
    return out


def _parse(text: str | None):
    try:
        return ast.parse(text or "")
    except (SyntaxError, ValueError):
        return None


class Product:
    """The product code's Python files under the roots at REV (the head by default; no tests), found by the module an
    import names."""

    def __init__(self, trees, roots_: list[str], rev: str | None = None):
        self.trees, self.rev = trees, rev or trees.head
        self.files = {
            p
            for root in roots_
            for p in trees.files(self.rev, root)
            if p.endswith(".py") and not is_test_path(p)
        }
        self.by_name: dict[str, list[str]] = {}
        for p in self.files:
            self.by_name.setdefault(p.rsplit("/", 1)[-1], []).append(p)

    def modules(self, module: str, level: int, at: str) -> list[str]:
        """The product files an import of MODULE (LEVEL leading dots, in the file AT) can name."""
        parts = [x for x in module.split(".") if x]
        if level:
            base = at.rsplit("/", 1)[0]
            for _ in range(level - 1):
                base = base.rsplit("/", 1)[0]
            rel = "/".join([base, *parts])
            return [p for p in (rel + ".py", rel + "/__init__.py") if p in self.files]
        if not parts:
            return []
        tail = "/".join(parts)
        named = self.by_name.get(parts[-1] + ".py", []) + self.by_name.get(
            "__init__.py", []
        )
        return [
            p
            for p in named
            if p.endswith(f"/{tail}.py") or p.endswith(f"/{tail}/__init__.py")
        ]

    def has(self, path: str, name: str) -> bool:
        """Whether the product file PATH holds NAME on a line that is not prose (a definition, a re-export)."""
        text = self.trees.text(self.rev, path) or ""
        prose = prose_lines(path, text)
        rx = re.compile(rf"(?<![\w.]){re.escape(name)}\b")
        return any(
            rx.search(line)
            for i, line in enumerate(text.split("\n"), 1)
            if i not in prose
        )


def _imported(tree) -> tuple[dict, dict]:
    """A test file's imports: name -> (level, module, the name imported) for `from M import X [as name]`, and
    name -> (level, module) for `import M [as name]` (a dotted `import a.b` binds `a` to the module `a`).
    """
    names, modules = {}, {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for a in node.names:
                names[a.asname or a.name] = (node.level, node.module or "", a.name)
        elif isinstance(node, ast.Import):
            for a in node.names:
                if a.asname:
                    modules[a.asname] = (0, a.name)
                else:
                    modules[a.name.split(".")[0]] = (0, a.name.split(".")[0])
    return names, modules


def _symbols(
    fn, names: dict, modules: dict, product: Product, before: Product, at: str
) -> tuple[dict, set]:
    """The product symbols the test function FN reads through its file's imports (a name it imports from a product
    module, or an attribute of a product module it imports): symbol -> its product file for those the module still has
    at the head, and the set of those the merge base's product code had and the head's does not (the PR removes them;
    BEFORE: the merge base's Product)."""
    out: dict[str, str] = {}
    gone: set[str] = set()
    for node in ast.walk(fn):
        cands = []
        if isinstance(node, ast.Name) and node.id in names:
            level, module, orig = names[node.id]
            cands = [(level, module, orig)]
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            alias = node.value.id
            if alias in modules:
                level, module = modules[alias]
                cands = [(level, module, node.attr)]
            elif alias in names:  # `from pkg import mod`, then `mod.attr`
                level, module, orig = names[alias]
                cands = [(level, f"{module}.{orig}" if module else orig, node.attr)]
        for level, module, sym in cands:
            if sym in out or sym in gone or sym in IGNORED or len(sym) < 4:
                continue
            hit = next(
                (p for p in product.modules(module, level, at) if product.has(p, sym)),
                None,
            )
            if hit:
                out[sym] = hit
            elif any(before.has(p, sym) for p in before.modules(module, level, at)):
                gone.add(sym)
    return out, gone


def deleted_tests(trees, tests: Tests, roots_: list[str]) -> list[dict]:
    deleted = _deleted(trees, tests)
    if not deleted:
        return []
    product = Product(trees, roots_)
    before = Product(trees, roots_, trees.mb)
    items = []
    for path, text in sorted(trees.texts(trees.mb, list(deleted)).items()):
        tree = _parse(text)
        if tree is None:
            continue
        names, modules = _imported(tree)
        orphans: dict[str, str] = {}
        named = []
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if not fn.name.startswith("test") or fn.name in tests.defined:
                continue
            if deleted[path] and fn.lineno not in deleted[path]:
                continue
            present, gone = _symbols(fn, names, modules, product, before, path)
            if gone:  # a test of code the PR removes goes with it
                continue
            hit = {s: p for s, p in present.items() if s not in tests.words}
            if hit:
                named.append((fn.lineno, fn.name))
                for s, p in hit.items():
                    orphans.setdefault(s, p)
        if not orphans:
            continue
        named.sort()
        syms = list(orphans)
        shown = ", ".join(f"`{s}`" for s in syms[:SHOWN]) + (
            f" +{len(syms) - SHOWN}" if len(syms) > SHOWN else ""
        )
        deleted_names = ", ".join(n for _a, n in named[:SHOWN]) + (
            f" +{len(named) - SHOWN}" if len(named) > SHOWN else ""
        )
        items.append(
            {
                "at": f"{path}:{named[0][0]}",
                "what": f"the PR deletes {deleted_names}, the last tests naming {shown}, which the product code still "
                f"defines ({orphans[syms[0]]}); no test at the head names them",
            }
        )
    return items


def changed_families(trees, tests: Tests, data: dict) -> list[dict]:
    globs = [g for g in data.get("golden_files") or [] if g]
    numeric = [g for g in data.get("numeric_tests") or [] if g]
    family = (data.get("golden_family") or "").strip()
    if not (globs and numeric and family):
        return []
    rx = re.compile(family)
    numeric_texts = [
        f"{p}\n{t}"
        for p, t in tests.texts.items()
        if any(fnmatch.fnmatchcase(p, g) for g in numeric)
    ]
    items = []
    for c in trees.changes:
        path = c["new"]
        if not path or not any(fnmatch.fnmatchcase(path, g) for g in globs):
            continue
        before = leaves(trees.text(trees.mb, c["old"]) if c["old"] else None)
        after = leaves(trees.text(trees.head, path))
        counts: dict[str, int] = {}
        for key in set(before) | set(after):
            if before.get(key) != after.get(key):
                m = rx.search(key)
                if m and m.group(1):
                    counts[m.group(1)] = counts.get(m.group(1), 0) + 1
        unnamed = [
            (fam, n)
            for fam, n in sorted(counts.items())
            if not any(named(fam, t) for t in numeric_texts)
        ]
        if not unnamed:
            continue
        shown = ", ".join(
            f"`{f}` ({n} entr{'ies' if n != 1 else 'y'})"
            for f, n in unnamed[:SHOWN_LINES]
        ) + (f" +{len(unnamed) - SHOWN_LINES}" if len(unnamed) > SHOWN_LINES else "")
        items.append(
            {
                "at": f"{path}:1",
                "what": f"the PR changes the recorded expectations of {len(unnamed)} "
                f"famil{'ies' if len(unnamed) != 1 else 'y'} that no numeric test names, so their numbers are not "
                f"checked: {shown}",
                "lead": True,
            }
        )
    return items


def named(family: str, text: str) -> bool:
    """Whether TEXT names FAMILY, or a family it belongs to: its name cut at an underscore, two parts at least
    (`a_b_c` belongs to `a_b`)."""
    parts = family.split("_")
    for n in range(len(parts), min(2, len(parts)) - 1, -1):
        name = re.escape("_".join(parts[:n]))
        if re.search(rf"(?:(?<![A-Za-z0-9_])|(?<=test_)){name}(?![A-Za-z0-9])", text):
            return True
    return False


def check(trees, data: dict) -> list[dict]:
    if not trees.changes:
        return []
    roots_ = project_roots(trees.K, data)
    tests = Tests(trees, roots_)
    return (
        deleted_tests(trees, tests, roots_)
        + changed_families(trees, tests, data)
        + by_file(refusals(trees, tests, roots_))
    )
