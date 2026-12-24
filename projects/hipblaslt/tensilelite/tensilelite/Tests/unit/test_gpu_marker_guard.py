# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Unit tests that need a GPU say so with one ``gpu("gfxNNN")`` mark, checked statically.

The ``gpu`` mark decides which lanes run a hardware test: TheRock's ``standard`` tier
selects ``-m gpu`` on a GPU runner, and the CPU-only lanes run ``-m "not gpu"`` on a
machine without one. These checks run on the CPU lanes too, so a test that breaks one of
the rules below fails there instead of quietly not running:

- No test decides from which GPU or HIP is present whether it runs. These values say
  which: ``hip``, ``gpu_is``, ``detect_gpu_target``, ``GFX_TARGET``, a ``HAS_GFX*``,
  ``ON_GFX*`` or ``IS_GFX*`` flag, the ``/dev/kfd`` and ``/dev/dri`` paths, the
  ``HIP_VISIBLE_DEVICES`` and ``ROCR_VISIBLE_DEVICES`` variables, and ``which`` of a
  tool that lists GPUs (``rocminfo``, ``amd-smi``). None of them may decide a
  ``skipif``, ``skipIf`` or ``skipUnless`` condition (string conditions included), an
  ``xfail(..., run=False)``, an ``if`` either of whose branches skips or, in a test,
  returns, continues or breaks, or a ``try`` that imports ``hip`` and skips in its
  ``except``. Nor may a test call ``importorskip("hip")``. Names are followed through
  the assignments a test can see (module and class level, inside ``try``, and the
  test's own locals, which its parameters shadow) and through the file's own functions,
  so ``on950 = gpu_is("gfx950")`` or ``def _on_950(): return gpu_is("gfx950")``
  followed by a skip is caught. Another function's locals do not count.
- At most one ``gpu`` mark per test across module, class, function and param, with arch
  strings only, spelled like ``gfx950`` or ``gfx1250-strict``. ``-m "not gpu"`` deselects
  before ``conftest.py`` checks the marks at setup, so without this a bad mark only shows
  up on a GPU lane. The count comes from pytest's own collection of ``unit/``
  (``test_collected_gpu_marks_are_well_formed``), so inherited ``pytestmark``, aliases and
  ``getattr(pytest.mark, "gpu")`` are all seen; the static check below keeps a quick count
  for the common spellings. A module that fails to import, or skips itself while importing
  (a module-level ``importorskip``), fails that test, because its marks would go unchecked:
  skip inside a test instead.
- A test without a ``gpu`` mark does not call ``run_on_gpu`` or the HIP runtime, and
  its own body does not branch on the values above. On a pull request the CPU lanes run
  such a test without a GPU and TheRock's ``standard`` tier does not select it, so its
  GPU branch runs only in Math CI's ``preliminary`` and the nightly tiers. A marked test
  may branch on its arch, for example to pick the expected value.

Not followed: names imported from another module (other than the ones above), a skip
inside a function of a module outside ``unit/``, a return or branch inside a function
defined in a test (fakes of the detection code branch on these values), and values
reached through ``getattr`` or ``eval``. A test that skips itself in one of these ways
still runs wherever the whole unit tree runs on a GPU machine: Math CI's
``preliminary`` and TheRock's nightly tiers.
"""

import ast
import os
from pathlib import Path

import pytest

from gpu_detection import arch_matches, check_gpu_marks

pytestmark = pytest.mark.unit

_UNIT_DIR = Path(__file__).resolve().parent
_HELPERS = _UNIT_DIR / "gpu_test_helpers.py"

# Values that say which GPU or HIP this process has. A skip that reads one of them decides
# from the hardware whether the test runs, which only its gpu mark should decide. Prefix
# match for HAS_GFX950 etc.
_PRODUCERS = {"GFX_TARGET", "HIP_AVAILABLE", "hip", "gpu_is", "detect_gpu_target",
              "hip_available", "get_available_archs", "has_arch",
              # tensilelite.GpuArch's detectors, and torch's device query.
              "detect_gpu_arch", "detect_gpu_archs", "cuda"}
_PRODUCER_PREFIXES = ("HAS_GFX", "ON_GFX", "IS_GFX")
# Strings a test could check instead of asking HIP: the device nodes and the variables that
# hide devices. Tools that list GPUs count only as the argument of ``which``: tests of the
# detection code compare fake ``amd-smi`` commands.
_PRODUCER_STRINGS = ("/dev/kfd", "/dev/dri", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES",
                     "TENSILE_GPU_TARGET")
_GPU_TOOLS = ("rocminfo", "amd-smi", "rocm-smi", "amdgpu-arch")
# Calls whose arguments name a tool to find or run.
_RUNS_TOOL = {"which", "run", "check_output", "check_call", "call", "Popen", "getoutput"}
# The conftest.py that turns gpu marks into skips, and this file. Every other file under
# unit/ is checked: gpu_test_helpers.py, and the conftest.py files of its subdirectories.
_EXEMPT = {_UNIT_DIR / "conftest.py", Path(__file__).resolve()}


def _is_producer(name):
    return (name in _PRODUCERS or name.startswith(_PRODUCER_PREFIXES)
            or name in _PRODUCER_STRINGS or name in _GPU_TOOLS)


def _scope_nodes(tree, function):
    """Nodes of ``tree`` outside every function body except ``function``'s: module and class
    level, ``try`` blocks, and the test's own locals. Another function's locals never apply,
    since a test's parameter ``header`` is not the ``header = hip / "include"`` a helper
    test assigns (ROCm/rocm-libraries#15288's test_helper_pch.py). With no ``function``,
    every node: the arch-skip check reads the whole file."""
    if function is None:
        yield from ast.walk(tree)
        return
    stack = [tree]
    while stack:
        node = stack.pop()
        yield node
        for child in ast.iter_child_nodes(node):
            if (isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
                    and child is not function):
                yield child  # bound by name below, body not descended
                continue
            stack.append(child)


def _aliases(tree, function=None):
    """The values each name is bound to in ``function``'s scope, for following a condition back
    to what it reads: assignments at module or class level, in ``try``, and the test's own
    locals; the file's functions (a predicate such as ``_on_950()``); and ``import ... as``
    names. The test's parameters shadow any of these."""
    aliases = {}
    for node in _scope_nodes(tree, function):
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.NamedExpr)):
            if node.value is None:
                continue
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for name in (n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name)):
                aliases.setdefault(name, []).append(node.value)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            aliases.setdefault(node.name, []).append(node)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if alias.asname:
                    original = ast.Name(id=alias.name.split(".")[-1])
                    aliases.setdefault(alias.asname, []).append(original)
    if function is not None:
        arguments = function.args
        for parameter in (arguments.posonlyargs + arguments.args + arguments.kwonlyargs
                          + [a for a in (arguments.vararg, arguments.kwarg) if a]):
            aliases.pop(parameter.arg, None)
    return aliases


def _module_aliases(tree):
    """Module-level ``name = expr`` assignments, for expanding the names in a mark."""
    aliases = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    aliases.setdefault(target.id, []).append(node.value)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value:
            aliases.setdefault(node.target.id, []).append(node.value)
    return aliases


def _referenced_names(expr, aliases, seen=None):
    """Names and attribute names ``expr`` reads, following ``aliases``, the
    ``_PRODUCER_STRINGS`` its strings contain, and the ``_GPU_TOOLS`` it passes to ``which``."""
    seen = set() if seen is None else seen
    names = set()
    for node in ast.walk(expr):
        if isinstance(node, ast.Call) and getattr(
                node.func, "attr", getattr(node.func, "id", None)) in _RUNS_TOOL:
            # which("rocminfo"), or subprocess.run(["rocminfo", ...]) and the like.
            names |= {c.value for a in node.args for c in ast.walk(a)
                      if isinstance(c, ast.Constant) and c.value in _GPU_TOOLS}
        if isinstance(node, ast.Name):
            names.add(node.id)
            if node.id not in seen:
                seen.add(node.id)
                for value in aliases.get(node.id, ()):
                    names |= _referenced_names(value, aliases, seen)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            names |= {text for text in _PRODUCER_STRINGS if text in node.value}
    return names


def _producers_in(expr, aliases):
    return sorted(n for n in _referenced_names(expr, aliases) if _is_producer(n))


def _skip_imports(tree):
    """Local names bound by ``from pytest import skip`` or ``from unittest import skipIf``
    (and ``as`` aliases), mapped to the name they import."""
    bound = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in ("pytest", "unittest"):
            for alias in node.names:
                bound[alias.asname or alias.name] = alias.name
    return bound


def _called(call, attr, imported):
    """True if ``call`` is ``<anything>.attr(...)`` or a bare name imported as attr."""
    func = call.func
    if isinstance(func, ast.Attribute):
        return func.attr == attr
    return isinstance(func, ast.Name) and imported.get(func.id) == attr


def _condition(call):
    """The condition argument of a skip call. A string condition, which pytest evaluates in
    the test's module, is parsed so the names in it are read like any other."""
    condition = call.args[0] if call.args else next(
        (k.value for k in call.keywords if k.arg == "condition"), None)
    if isinstance(condition, ast.Constant) and isinstance(condition.value, str):
        try:
            return ast.parse(condition.value, mode="eval").body
        except SyntaxError:
            return None
    return condition


def _conditional_skip(call, imported):
    """``(kind, condition)`` if ``call`` skips on a condition, else None."""
    for attr in ("skipif", "skipIf", "skipUnless"):
        if _called(call, attr, imported):
            return attr, _condition(call)
    if _called(call, "xfail", imported) and any(
            k.arg == "run" and isinstance(k.value, ast.Constant) and k.value.value is False
            for k in call.keywords):
        return "xfail(run=False)", _condition(call)
    return None


def _skips(statements, imported):
    """True if ``statements`` skip the test: ``pytest.skip``, ``self.skipTest``, or raising
    ``unittest.SkipTest``."""
    for node in (n for statement in statements for n in ast.walk(statement)):
        if isinstance(node, ast.Call) and (_called(node, "skip", imported)
                                           or _called(node, "skipTest", imported)):
            return True
        if isinstance(node, ast.Raise) and node.exc is not None and (
                "SkipTest" in _referenced_names(node.exc, {})):
            return True
    return False


def _leaves_early(statements):
    """``return``, ``continue`` or ``break`` if ``statements`` end the test or its current
    loop iteration early, else None. Loops and functions inside ``statements`` are their own."""
    stack = [(statement, False) for statement in statements]
    while stack:
        node, in_inner_loop = stack.pop()
        if isinstance(node, ast.Return):
            return "return"
        if isinstance(node, (ast.Continue, ast.Break)) and not in_inner_loop:
            return "continue" if isinstance(node, ast.Continue) else "break"
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            continue
        inner = in_inner_loop or isinstance(node, (ast.For, ast.AsyncFor, ast.While))
        stack.extend((child, inner) for child in ast.iter_child_nodes(node))
    return None


def _own_nodes(function):
    """The nodes of ``function``'s body, without the functions and classes defined in it."""
    stack = list(function.body)
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            stack.extend(ast.iter_child_nodes(node))


def _test_functions(tree):
    """Module-level ``test*`` functions and the ``test*`` methods of module-level classes."""
    functions = (ast.FunctionDef, ast.AsyncFunctionDef)
    for node in tree.body:
        if isinstance(node, functions) and node.name.startswith("test"):
            yield node
        elif isinstance(node, ast.ClassDef):
            yield from (item for item in node.body
                        if isinstance(item, functions) and item.name.startswith("test"))


def _try_producers(node, aliases):
    """Producers the body of a ``try`` imports (``from hip import hip``) or reads."""
    names = set()
    for statement in node.body:
        for child in ast.walk(statement):
            if isinstance(child, ast.Import):
                names |= {alias.name.split(".")[0] for alias in child.names}
            elif isinstance(child, ast.ImportFrom) and child.module:
                names |= {child.module.split(".")[0]} | {alias.name for alias in child.names}
        names |= _referenced_names(statement, aliases)
    return sorted(n for n in names if _is_producer(n))


def arch_skips(source, name="<test>"):
    """Arch or hip skips in ``source``, as ``name:line: kind on <names>`` strings."""
    tree = ast.parse(source, name)
    aliases = _aliases(tree)
    imported = _skip_imports(tree)
    found = []
    reported = set()

    def report(node, kind, hits):
        if hits and id(node) not in reported:
            reported.add(id(node))
            found.append(f"{name}:{node.lineno}: {kind} on {', '.join(hits)}")

    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _called(node, "importorskip", imported):
            module = node.args[0] if node.args else None
            if isinstance(module, ast.Constant) and str(module.value).split(".")[0] == "hip":
                report(node, "importorskip", ["hip"])
        elif isinstance(node, ast.Call) and _conditional_skip(node, imported):
            kind, condition = _conditional_skip(node, imported)
            if condition is not None:
                report(node, kind, _producers_in(condition, aliases))
        elif isinstance(node, ast.If) and (
                _skips(node.body, imported) or _skips(node.orelse, imported)):
            report(node, "if ...: skip", _producers_in(node.test, aliases))
        elif isinstance(node, ast.Try) and any(_skips(h.body, imported) for h in node.handlers):
            report(node, "try ...: except: skip", _try_producers(node, aliases))
    # An early return passes the test instead of skipping it, which is quieter still.
    for function in _test_functions(tree):
        for node in _own_nodes(function):
            leave = isinstance(node, ast.If) and _leaves_early(node.body + node.orelse)
            if leave:
                report(node, f"if ...: {leave}", _producers_in(node.test, aliases))
    return found


def _is_gpu_mark_node(node):
    """``pytest.mark.gpu`` / ``mark.gpu`` (with or without a call)."""
    return (isinstance(node, ast.Attribute) and node.attr == "gpu"
            and isinstance(node.value, (ast.Attribute, ast.Name))
            and getattr(node.value, "attr", getattr(node.value, "id", None)) == "mark")


def _helper_mark_aliases():
    """Names ``gpu_test_helpers`` binds to gpu marks (``requires_gpu``, ``GPU_MARKS``)."""
    tree = ast.parse(_HELPERS.read_text(), str(_HELPERS))
    aliases = _module_aliases(tree)
    marked = set()
    for name, values in aliases.items():
        if any(any(_is_gpu_mark_node(n) for n in ast.walk(value))
               or _referenced_names(value, {}) & marked for value in values):
            marked.add(name)
    return marked


def _gpu_marks(expr, mark_aliases):
    """The gpu-mark expressions in ``expr``: ``(count, problems)``."""
    count, problems = 0, []
    for node in ast.walk(expr):
        if _is_gpu_mark_node(node):
            count += 1
        elif isinstance(node, ast.Name) and node.id in mark_aliases:
            count += 1
        if isinstance(node, ast.Call) and _is_gpu_mark_node(node.func):
            if node.keywords:
                problems.append("keyword arguments")
            if any(isinstance(a, ast.Constant) and not isinstance(a.value, str) for a in node.args):
                problems.append("a non-string arch")
    return count, problems


def _pytestmark(body):
    return [n.value for n in body if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "pytestmark" for t in n.targets)]


def _hip_names(tree):
    """Names bound to the HIP runtime module: ``hip``, and ``as`` names for it."""
    names = {"hip"}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names |= {alias.asname for alias in node.names
                      if alias.asname and alias.name.split(".")[-1] == "hip"}
    return names


def _calls_gpu(function, hip_names):
    """True if ``function``, or a function nested in it, calls ``run_on_gpu`` or a ``hip*``
    runtime function."""
    for node in ast.walk(function):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if getattr(func, "id", getattr(func, "attr", None)) == "run_on_gpu":
            return True
        if isinstance(func, ast.Attribute) and func.attr.startswith("hip"):
            owner = func.value
            if (isinstance(owner, ast.Name) and owner.id in hip_names) or (
                    isinstance(owner, ast.Attribute) and owner.attr == "hip"):
                return True
    return False


def _branches_on_producers(function, aliases):
    """Producers that an ``if``, ``while`` or conditional expression in ``function``'s own
    body reads."""
    hits = set()
    for node in _own_nodes(function):
        if isinstance(node, (ast.If, ast.IfExp, ast.While)):
            hits |= set(_producers_in(node.test, aliases))
    return sorted(hits)


def gpu_mark_problems(source, name="<test>", mark_aliases=frozenset()):
    """Tests in ``source`` with more than one gpu mark or a malformed one, and unmarked tests
    that call ``run_on_gpu`` or the HIP runtime, or branch on which GPU is present (TheRock's
    ``standard`` tier does not select them, so on a pull request their GPU branch runs only in
    Math CI's ``preliminary``)."""
    tree = ast.parse(source, name)
    aliases = _module_aliases(tree)
    hip_names = _hip_names(tree)
    found = []

    def expanded(expr):
        """``expr`` plus the module-level values it names, e.g. a CASES list of pytest.param."""
        return [expr] + [value for n in _referenced_names(expr, {})
                         if n in aliases and n not in mark_aliases for value in aliases[n]]

    def param_marks(exprs):
        """The ``marks=`` of each ``pytest.param`` in ``exprs``."""
        return [k.value for e in exprs for n in ast.walk(e)
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                and n.func.attr == "param" for k in n.keywords if k.arg == "marks"]

    def scope_marks(exprs):
        total, problems = 0, []
        for expr in exprs:
            count, issues = _gpu_marks(expr, mark_aliases)
            total += count
            problems += issues
        return total, problems

    module_count, module_problems = scope_marks(_pytestmark(tree.body))

    def check(function, outer_count, outer_problems):
        if not function.name.startswith("test"):
            return
        decorators = [expanded(d) for d in function.decorator_list]
        is_param = [any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                        and n.func.attr == "param" for e in exprs for n in ast.walk(e))
                    for exprs in decorators]
        own, problems = scope_marks(
            e for exprs, param in zip(decorators, is_param) if not param for e in exprs)
        param_exprs = [e for exprs, param in zip(decorators, is_param) if param for e in exprs]
        _, param_problems = scope_marks(param_exprs)
        # Each pytest.param carries its own marks, so a generated test gets one param's.
        per_param = max((_gpu_marks(marks, mark_aliases)[0] for marks in param_marks(param_exprs)),
                        default=0)
        total = outer_count + own + per_param
        problems = outer_problems + problems + param_problems
        where = f"{name}:{function.lineno}: {function.name}"
        if total > 1:
            found.append(f"{where}: {total} gpu marks across module, class, function and param")
        for problem in dict.fromkeys(problems):
            found.append(f"{where}: gpu() with {problem}; use arch strings, e.g. gpu(\"gfx950\")")
        if total == 0 and _calls_gpu(function, hip_names):
            found.append(f"{where}: calls run_on_gpu or the HIP runtime but has no gpu mark")
        branches = (_branches_on_producers(function, _aliases(tree, function))
                    if total == 0 else [])
        if branches:
            found.append(f"{where}: branches on {', '.join(branches)} but has no gpu mark")

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            check(node, module_count, module_problems)
        elif isinstance(node, ast.ClassDef):
            class_count, class_problems = scope_marks(
                list(node.decorator_list) + _pytestmark(node.body))
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    check(item, module_count + class_count, module_problems + class_problems)
    return found


def _unit_test_files():
    return [p for p in sorted(_UNIT_DIR.rglob("*.py")) if p.resolve() not in _EXEMPT]


def test_no_arch_skip_in_unit_tests():
    found = [hit for path in _unit_test_files()
             for hit in arch_skips(path.read_text(), str(path.relative_to(_UNIT_DIR)))]
    assert not found, (
        "Use @pytest.mark.gpu(\"gfxNNN\"), not a skip:\n  " + "\n  ".join(found))


# Loaded into the nested collection by test_collected_gpu_marks_are_well_formed: applies the
# same check conftest.py runs at setup to every collected test, and writes the failures.
_COLLECTOR = """
import json, os

import pytest

# Modules that failed to import or skipped themselves while importing (a module-level
# pytest.importorskip): their tests never reach the mark check below.
_errors = []


def pytest_configure(config):
    # A scratch directory has no pytest.ini; unregistered, gpu warns (an error under -W error).
    config.addinivalue_line("markers", "gpu: needs a GPU")


def pytest_collectreport(report):
    # The whole error text: its last line can be a hint ("HINT: remove __pycache__ ...").
    if report.failed or report.skipped:
        _errors.append(f"{report.nodeid}:\\n{report.longreprtext.strip()}")


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    from gpu_detection import check_gpu_marks

    problems = []
    for item in items:
        try:
            check_gpu_marks(item)
        except pytest.UsageError as error:
            problems.append(str(error))
    with open(os.environ["GPU_MARK_REPORT"], "w") as report:
        json.dump({"checked": len(items), "problems": problems, "errors": _errors}, report)
"""


def _collect_gpu_mark_problems(tmp_path, target, cwd):
    """Collect ``target`` in a child pytest with ``_COLLECTOR`` loaded; return its report."""
    import json
    import os
    import subprocess
    import sys

    plugin_dir = tmp_path / "collector"
    plugin_dir.mkdir()
    (plugin_dir / "gpu_mark_collector.py").write_text(_COLLECTOR)
    report = tmp_path / "report.json"
    path = [str(plugin_dir), str(_UNIT_DIR.parent), os.environ.get("PYTHONPATH")]
    # Not the outer run's PYTEST_ADDOPTS: "-n 2" is a usage error after "-p no:xdist", and an
    # option Tests/conftest.py registers (--require-gpu) is unknown in a scratch directory.
    env = {name: value for name, value in os.environ.items() if name != "PYTEST_ADDOPTS"}
    env.update(GPU_MARK_REPORT=str(report), PYTHONPATH=os.pathsep.join(filter(None, path)),
               # Collection must not ask HIP for the device; any target will do.
               TENSILE_GPU_TARGET="gfx942")
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
         "-p", "no:xdist", "-p", "gpu_mark_collector", "--continue-on-collection-errors",
         str(target)],
        cwd=cwd, env=env, capture_output=True, text=True, timeout=600, check=False)
    # The last 2,000 characters of each stream: pytest prints its error and summary last.
    output = (f"exit code {result.returncode}\nstdout:\n{result.stdout[-2000:]}"
              f"\nstderr:\n{result.stderr[-2000:]}")
    assert report.is_file(), f"the nested collection wrote no report; {output}"
    data = json.loads(report.read_text())
    # A module that fails to import, or skips while importing, has no tests, so its gpu marks
    # would go unchecked. Skip inside a test instead, or use the gpu mark. The
    # exit code alone can't say this: syrupy exits 1 on unused snapshots under --collect-only.
    assert not data["errors"], "\n  ".join(
        ["the nested collection failed or skipped these modules; their gpu marks were not checked:"]
        + data["errors"] + [output])
    return data


def test_collected_gpu_marks_are_well_formed(tmp_path):
    """Every unit test's gpu marks pass ``check_gpu_marks``, as pytest itself collects them."""
    data = _collect_gpu_mark_problems(tmp_path, _UNIT_DIR, _UNIT_DIR.parents[2])
    assert data["checked"] > 1000, (
        f"collected only {data['checked']} tests; the unit suite has more than 1000")
    assert not data["problems"], "\n  ".join(["gpu mark problems:"] + data["problems"])


def test_collection_check_sees_what_the_static_check_misses(tmp_path):
    """The four stackings from review that the static count missed, each a setup error."""
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    (scratch / "test_stacked.py").write_text(
        "import pytest\n"
        "class Base:\n    pytestmark = pytest.mark.gpu('gfx942')\n"
        "@pytest.mark.gpu('gfx950')\nclass TestSubclass(Base):\n    def test_a(self): pass\n"
        "class TestMethod(Base):\n    @pytest.mark.gpu('gfx950')\n    def test_b(self): pass\n"
        "_PARAM_MARKS = [pytest.mark.gpu('gfx950')]\n_FUNCTION_MARK = pytest.mark.gpu('gfx942')\n"
        "@_FUNCTION_MARK\n@pytest.mark.parametrize('x', [pytest.param(1, marks=_PARAM_MARKS)])\n"
        "def test_c(x): pass\n"
        "@getattr(pytest.mark, 'gpu')('gfx950')\n@pytest.mark.gpu('gfx942')\n"
        "def test_d(): pass\n")
    data = _collect_gpu_mark_problems(tmp_path, scratch, scratch)
    flagged = {problem.split("::")[-1].split(":")[0] for problem in data["problems"]}
    assert flagged == {"test_a", "test_b", "test_c[1]", "test_d"}, data["problems"]


def test_collection_check_ignores_the_outer_pytest_addopts(tmp_path, monkeypatch):
    """The outer run's PYTEST_ADDOPTS ("-n 2 --require-gpu") stays out of the child."""
    monkeypatch.setenv("PYTEST_ADDOPTS", "-n 2 --require-gpu")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    (scratch / "test_one.py").write_text("def test_a(): pass\n")
    assert _collect_gpu_mark_problems(tmp_path, scratch, scratch)["checked"] == 1


def test_collection_check_fails_on_a_module_that_does_not_import(tmp_path):
    """A module that fails to import fails the check instead of dropping out of it."""
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    (scratch / "test_broken.py").write_text(
        "import pytest\nimport no_such_module\n"
        "@pytest.mark.gpu('gfx950')\n@pytest.mark.gpu('gfx942')\ndef test_a(): pass\n")
    with pytest.raises(AssertionError, match=r"(?s)test_broken\.py.*no_such_module"):
        _collect_gpu_mark_problems(tmp_path, scratch, scratch)


def test_collection_check_fails_on_a_module_that_skips_while_importing(tmp_path):
    """A module-level importorskip hides the module's marks just like a failed import."""
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    (scratch / "test_skipped.py").write_text(
        "import pytest\npytest.importorskip('no_such_module')\n"
        "@pytest.mark.gpu('gfx950')\n@pytest.mark.gpu('gfx942')\ndef test_a(): pass\n")
    with pytest.raises(AssertionError, match="test_skipped.py"):
        _collect_gpu_mark_problems(tmp_path, scratch, scratch)


def test_collection_check_registers_the_gpu_mark(tmp_path):
    """With warnings as errors, an unregistered gpu mark would fail a scratch directory."""
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    (scratch / "pytest.ini").write_text("[pytest]\nfilterwarnings = error\n")
    (scratch / "test_one.py").write_text(
        "import pytest\n@pytest.mark.gpu('gfx950')\ndef test_a(): pass\n")
    assert _collect_gpu_mark_problems(tmp_path, scratch, scratch)["checked"] == 1


def test_gpu_marks_are_well_formed():
    aliases = _helper_mark_aliases()
    found = [hit for path in _unit_test_files()
             for hit in gpu_mark_problems(path.read_text(), str(path.relative_to(_UNIT_DIR)),
                                          aliases)]
    assert not found, "\n  ".join(["gpu mark problems:"] + found)


@pytest.mark.parametrize("source", [
    # The four forms that got past the first version of this guard.
    "import pytest\nfrom gpu_detection import gpu_is\n_ON_950 = gpu_is('gfx950')\n"
    "@pytest.mark.skipif(not _ON_950, reason='x')\ndef test_a(): pass\n",
    "from pytest import skip\nfrom gpu_test_helpers import hip\n"
    "def test_a():\n    if hip is None:\n        skip('no hip')\n",
    "import pytest\nhip = pytest.importorskip('hip')\ndef test_a(): pass\n",
    "import pytest\nfrom gpu_test_helpers import hip\n"
    "def test_a():\n    if not hip:\n        pytest.skip('no hip')\n",
    # Forms the guard always caught.
    "import pytest\nfrom gpu_test_helpers import GFX_TARGET\n"
    "@pytest.mark.skipif(GFX_TARGET != 'gfx950', reason='x')\ndef test_a(): pass\n",
    "import pytest\nfrom gpu_detection import detect_gpu_target\n"
    "def test_a():\n    if detect_gpu_target() is None:\n        pytest.skip('x')\n",
    # Locals, else branches, early exits, try, string and unittest conditions, flags, paths.
    "import pytest\nfrom gpu_detection import gpu_is\n"
    "def test_a():\n    on950 = gpu_is('gfx950')\n    if not on950:\n        pytest.skip('x')\n",
    "import pytest\nfrom gpu_detection import gpu_is\n"
    "def test_a():\n    if gpu_is('gfx950'):\n        pass\n    else:\n        pytest.skip('x')\n",
    "from gpu_detection import gpu_is\n"
    "def test_a():\n    if not gpu_is('gfx950'):\n        return\n    assert True\n",
    "from gpu_detection import gpu_is\n"
    "def test_a():\n    for arch in ('gfx942', 'gfx950'):\n        if not gpu_is(arch):\n"
    "            continue\n        assert arch\n",
    "import pytest\nfrom gpu_test_helpers import HIP_AVAILABLE\n"
    "@pytest.mark.skipif('not HIP_AVAILABLE', reason='x')\ndef test_a(): pass\n",
    "import pytest\ndef test_a():\n    try:\n        from hip import hip\n"
    "    except ImportError:\n        pytest.skip('x')\n",
    "import pytest\ntry:\n    from hip import hip\n    HAVE_DEVICE = hip.hipGetDeviceCount()[1] > 0\n"
    "except ImportError:\n    HAVE_DEVICE = False\n"
    "@pytest.mark.skipif(not HAVE_DEVICE, reason='x')\ndef test_a(): pass\n",
    "import pytest\nfrom gpu_detection import gpu_is\ndef _on_950():\n    return gpu_is('gfx950')\n"
    "@pytest.mark.skipif(not _on_950(), reason='x')\ndef test_a(): pass\n",
    "import os, pytest\n@pytest.mark.skipif(not os.path.exists('/dev/kfd'), reason='x')\n"
    "def test_a(): pass\n",
    "import shutil, pytest\n@pytest.mark.skipif(not shutil.which('rocminfo'), reason='x')\n"
    "def test_a(): pass\n",
    "import unittest\nfrom gpu_detection import gpu_is\nclass T(unittest.TestCase):\n"
    "    @unittest.skipIf(not gpu_is('gfx950'), 'x')\n    def test_a(self): pass\n",
    "import unittest\nfrom gpu_detection import gpu_is\nclass T(unittest.TestCase):\n"
    "    def test_a(self):\n        if not gpu_is('gfx950'):\n            self.skipTest('x')\n",
    "import pytest\nfrom gpu_detection import gpu_is\n"
    "@pytest.mark.xfail(not gpu_is('gfx950'), run=False, reason='x')\ndef test_a(): pass\n",
    "import pytest\nfrom other_helpers import ON_GFX950\n"
    "@pytest.mark.skipif(not ON_GFX950, reason='x')\ndef test_a(): pass\n",
    # The four probes from review that got past the guard.
    "import os, pytest\n"
    "@pytest.mark.skipif(os.environ.get('TENSILE_GPU_TARGET') != 'gfx950', reason='x')\n"
    "def test_a(): pass\n",
    "import subprocess, pytest\n"
    "def test_a():\n    if 'gfx950' not in subprocess.check_output(['rocminfo'], text=True):\n"
    "        pytest.skip('x')\n",
    "import pytest\nfrom tensilelite.GpuArch import detect_gpu_arch\n"
    "@pytest.mark.skipif(detect_gpu_arch() != 'gfx950', reason='x')\ndef test_a(): pass\n",
    "import pytest, torch\n"
    "@pytest.mark.skipif(not torch.cuda.is_available(), reason='x')\ndef test_a(): pass\n",
], ids=["aliased-gpu_is", "from-pytest-skip", "importorskip-hip", "if-not-hip",
        "GFX_TARGET", "detect_gpu_target", "local-alias", "skip-in-else", "early-return",
        "continue-in-arch-loop", "string-condition", "try-import-hip", "flag-set-in-module-try",
        "helper-predicate", "dev-kfd", "which-rocminfo", "unittest-skipIf", "skipTest",
        "xfail-run-false", "ON_GFX-flag", "TENSILE_GPU_TARGET", "subprocess-rocminfo",
        "GpuArch-detect", "torch-cuda"])
def test_arch_skips_are_found(source):
    assert arch_skips(source)


# Tests of the detection code fake it; a branch or return in the fake is not the test's.
_FAKE_DETECTION = (
    "import os\ndef test_a():\n    def fake():\n        if os.environ.get('HIP_VISIBLE_DEVICES'):\n"
    "            return None\n        return 'gfx950'\n    assert fake() in (None, 'gfx950')\n")


@pytest.mark.parametrize("source", [
    # The reason text names a producer; the condition does not.
    "import sys, pytest\n"
    "@pytest.mark.skipif(sys.platform == 'win32', reason='GFX_TARGET is not set on Windows')\n"
    "def test_a(): pass\n",
    # Not an arch skip. At module level it still fails test_collected_gpu_marks_are_well_formed
    # wherever yaml is missing, because the module's marks would go unchecked.
    "import pytest\nyaml = pytest.importorskip('yaml')\ndef test_a(): pass\n",
    "import os, pytest\ndef test_a():\n    if not os.environ.get('CI'):\n        pytest.skip('x')\n",
    "import pytest\ndef test_a():\n    try:\n        import yaml\n"
    "    except ImportError:\n        pytest.skip('x')\n",
    "import os\ndef test_a():\n    if not os.environ.get('CI'):\n        return\n    assert True\n",
    # A helper may choose a code path by arch; only a test returning early is a gate.
    "from gpu_detection import gpu_is\ndef _pick():\n    if gpu_is('gfx950'):\n        return 1\n"
    "    return 2\ndef test_a():\n    assert _pick() in (1, 2)\n",
    # A tool name is a producer only as an argument of ``which`` or a subprocess call.
    "def test_a():\n    def fake(cmd):\n        if cmd[0] == 'amd-smi':\n            return 1\n"
    "    assert fake(['amd-smi']) == 1\n",
    _FAKE_DETECTION,
    # pytest.ini sets xfail_strict, so this xfail still runs the test and fails if it passes.
    "import pytest\nfrom gpu_detection import gpu_is\n"
    "@pytest.mark.xfail(gpu_is('gfx942'), reason='x')\ndef test_a(): pass\n",
], ids=["producer-only-in-reason", "importorskip-other-module", "unrelated-condition",
        "try-import-other-module", "early-return-unrelated", "helper-chooses-by-arch",
        "fake-amd-smi", "fake-detection", "xfail-that-runs"])
def test_other_skips_are_allowed(source):
    assert not arch_skips(source)


@pytest.mark.parametrize("source, message", [
    ("import pytest\npytestmark = pytest.mark.gpu('gfx942')\n"
     "@pytest.mark.gpu('gfx950')\ndef test_a(): pass\n", "2 gpu marks"),
    ("import pytest\n@pytest.mark.gpu\nclass TestA:\n"
     "    @pytest.mark.gpu('gfx950')\n    def test_a(self): pass\n", "2 gpu marks"),
    ("import pytest\n@pytest.mark.gpu\n"
     "@pytest.mark.parametrize('a', [pytest.param(1, marks=pytest.mark.gpu('gfx950'))])\n"
     "def test_a(a): pass\n", "2 gpu marks"),
    ("import pytest\n@pytest.mark.gpu(arch='gfx950')\ndef test_a(): pass\n", "keyword"),
    ("import pytest\n@pytest.mark.gpu(950)\ndef test_a(): pass\n", "non-string"),
    ("from gpu_test_helpers import run_on_gpu\ndef test_a():\n    run_on_gpu('k.co', 4)\n",
     "no gpu mark"),
    ("from gpu_test_helpers import hip\ndef test_a():\n    hip.hipModuleLaunchKernel()\n",
     "no gpu mark"),
    ("import pytest\nfrom gpu_test_helpers import GPU_MARKS\npytestmark = GPU_MARKS\n"
     "@pytest.mark.gpu('gfx942')\ndef test_a(): pass\n", "2 gpu marks"),
    ("import pytest\n@pytest.mark.parametrize('a', [pytest.param(1, marks=[\n"
     "    pytest.mark.gpu('gfx942'), pytest.mark.gpu('gfx950')])])\ndef test_a(a): pass\n",
     "2 gpu marks"),
    ("import gpu_test_helpers\ndef test_a():\n    gpu_test_helpers.run_on_gpu('k.co', 4)\n",
     "no gpu mark"),
    ("from hip import hip as h\ndef test_a():\n    h.hipModuleLaunchKernel()\n", "no gpu mark"),
    ("from gpu_detection import gpu_is\ndef test_a():\n    if gpu_is('gfx950'):\n"
     "        assert True\n", "branches on gpu_is but has no gpu mark"),
], ids=["module-and-function", "class-and-method", "function-and-param", "keyword",
        "non-string", "run_on_gpu-unmarked", "hip-call-unmarked", "helper-alias-and-function",
        "two-marks-on-one-param", "module-run_on_gpu-unmarked", "aliased-hip-unmarked",
        "branches-on-gpu_is-unmarked"])
def test_gpu_mark_problems_are_found(source, message):
    found = gpu_mark_problems(source, mark_aliases=_helper_mark_aliases())
    assert any(message in f for f in found), found


@pytest.mark.parametrize("source", [
    "import pytest\n@pytest.mark.gpu('gfx950', 'gfx942')\ndef test_a(): pass\n",
    "import pytest\n@pytest.mark.parametrize('a', [\n"
    "    pytest.param(1, marks=pytest.mark.gpu('gfx950')),\n"
    "    pytest.param(2, marks=pytest.mark.gpu('gfx942'))])\ndef test_a(a): pass\n",
    "import pytest\npytestmark = pytest.mark.gpu\nfrom gpu_test_helpers import run_on_gpu\n"
    "def test_a():\n    run_on_gpu('k.co', 4)\n",
    "import pytest\nTARGET = 'gfx1250'\n@pytest.mark.gpu(TARGET)\ndef test_a(): pass\n",
    # A marked test may branch on its arch, e.g. for the expected value.
    "import pytest\nfrom gpu_detection import gpu_is\n@pytest.mark.gpu('gfx942', 'gfx950')\n"
    "def test_a():\n    expected = 1 if gpu_is('gfx950') else 2\n    assert expected\n",
    _FAKE_DETECTION,
    # Another test's local of the same name, built from a path named hip, is not this test's
    # parameter (test_helper_pch.py, ROCm/rocm-libraries#15288).
    "import pytest\ndef test_a(tmp_path):\n    hip = tmp_path / 'hip'\n"
    "    header = hip / 'include'\n    assert header\n"
    "@pytest.mark.parametrize('header', ['hip/hip_fp8.h'])\n"
    "def test_b(header):\n    if header.endswith('.h'):\n        pass\n",
], ids=["one-mark-two-archs", "one-mark-per-param", "module-mark-covers-launch", "named-arch",
        "marked-test-branches-on-arch", "fake-detection", "other-tests-local"])
def test_well_formed_gpu_marks_pass(source):
    assert not gpu_mark_problems(source, mark_aliases=_helper_mark_aliases())


@pytest.mark.parametrize("found,wanted,expected", [
    ("gfx950", "gfx950", True),
    ("gfx942", "gfx950", False),
    ("gfx1250", "gfx1250", True),
    ("gfx1250-strict", "gfx1250", True),
    ("gfx1250", "gfx1250-strict", False),
    ("gfx1250-strict", "gfx1250-strict", True),
    ("gfx12500", "gfx1250", False),
])
def test_arch_matches(found, wanted, expected):
    assert arch_matches(found, wanted) is expected


class _Item:
    """The part of a pytest item check_gpu_marks reads: its gpu marks, nearest first."""

    def __init__(self, *marks):
        self.nodeid = "t"
        self._marks = [m.mark for m in marks]

    def iter_markers(self, name):
        return (m for m in self._marks if m.name == name)


@pytest.mark.parametrize("item", [
    _Item(pytest.mark.gpu),
    _Item(pytest.mark.gpu("gfx950", "gfx942")),
    _Item(pytest.mark.unit, pytest.mark.gpu("gfx1250")),
    _Item(pytest.mark.gpu("gfx90a", "gfx1250-strict")),
], ids=["bare", "archs", "other-marks", "hex-digit-and-stepping"])
def test_check_gpu_marks_accepts(item):
    check_gpu_marks(item)


@pytest.mark.parametrize("item, message", [
    (_Item(pytest.mark.gpu("gfx950"), pytest.mark.gpu("gfx942")), "2 gpu marks"),
    (_Item(pytest.mark.gpu("gfx942"), pytest.mark.gpu), "2 gpu marks"),
    (_Item(pytest.mark.gpu(arch="gfx950")), "arch strings only"),
    (_Item(pytest.mark.gpu(950)), "arch strings only"),
    (_Item(pytest.mark.gpu("")), "not like gfx950"),
    (_Item(pytest.mark.gpu("GFX942")), "not like gfx950"),
    (_Item(pytest.mark.gpu("gfx95")), "not like gfx950"),
    (_Item(pytest.mark.gpu("gfx942:sramecc+")), "not like gfx950"),
    (_Item(pytest.mark.gpu("gfx1250-stict")), "not like gfx950"),
], ids=["stacked-or-param", "function-and-class", "keyword", "non-string", "empty",
        "upper-case", "too-short", "target-features", "misspelt-stepping"])
def test_check_gpu_marks_rejects(item, message):
    with pytest.raises(pytest.UsageError, match=message):
        check_gpu_marks(item)


class _Probe:
    """Stand-in for the probe's child process: records its env, returns canned output."""

    def __init__(self, stdout, returncode=0):
        self.stdout, self.returncode, self.env = stdout, returncode, None

    def __call__(self, cmd, **kwargs):
        import types

        self.env = kwargs.get("env")
        return types.SimpleNamespace(stdout=self.stdout, stderr="", returncode=self.returncode)


@pytest.fixture
def probe(monkeypatch):
    """detect_gpu_target with hip-python present and the child process replaced."""
    import gpu_detection

    monkeypatch.delenv("TENSILE_GPU_TARGET", raising=False)
    monkeypatch.delenv("PYTEST_XDIST_WORKER", raising=False)
    monkeypatch.setattr(gpu_detection, "_hip", lambda: object())
    gpu_detection.detect_gpu_target.cache_clear()

    def run(stdout, returncode=0):
        fake = _Probe(stdout, returncode)
        monkeypatch.setattr(gpu_detection.subprocess, "run", fake)
        gpu_detection.detect_gpu_target.cache_clear()
        return gpu_detection.detect_gpu_target(), fake

    yield run
    gpu_detection.detect_gpu_target.cache_clear()


@pytest.mark.parametrize("stdout, returncode, expected", [
    ("GPU_ARCH=gfx942:sramecc+:xnack-\n", 0, "gfx942"),
    ("GPU_ARCH=gfx1250-strict\n", 0, "gfx1250-strict"),
    # A sitecustomize banner before the answer is ignored.
    ("site banner\nGPU_ARCH=gfx950\n", 0, "gfx950"),
    # A sanitizer's exit-time report after a valid answer is not a HIP error.
    ("GPU_ARCH=gfx942\n", 1, "gfx942"),
    # No answer and exit 0: the probe found no device.
    ("site banner\n", 0, None),
    ("", 0, None),
], ids=["features", "stepping", "banner", "exit-after-answer", "banner-only", "no-device"])
def test_probe_reads_only_its_answer_line(probe, stdout, returncode, expected):
    assert probe(stdout, returncode)[0] == expected


@pytest.mark.parametrize("stdout, returncode", [
    ("", 1),  # a HIP error or crash with no answer
    ("GPU_ARCH=banner\n", 0),  # an answer that is not an arch
], ids=["error-without-answer", "not-an-arch"])
def test_probe_fails_loudly(probe, stdout, returncode):
    with pytest.raises(RuntimeError):
        probe(stdout, returncode)


@pytest.mark.parametrize("override, expected", [
    ("gfx942", "gfx942"),
    ("gfx942:sramecc+:xnack-", "gfx942"),  # the amdgpu-arch and rocminfo spelling
    (" gfx1250-strict ", "gfx1250-strict"),
], ids=["plain", "target-features", "whitespace"])
def test_target_override_is_spelt_like_the_probe(monkeypatch, override, expected):
    import gpu_detection

    monkeypatch.setenv("TENSILE_GPU_TARGET", override)
    gpu_detection.detect_gpu_target.cache_clear()
    try:
        assert gpu_detection.detect_gpu_target() == expected
    finally:
        gpu_detection.detect_gpu_target.cache_clear()


def test_target_override_typo_fails(monkeypatch):
    import gpu_detection

    monkeypatch.setenv("TENSILE_GPU_TARGET", "gfx95")
    gpu_detection.detect_gpu_target.cache_clear()
    try:
        with pytest.raises(RuntimeError, match="TENSILE_GPU_TARGET"):
            gpu_detection.detect_gpu_target()
    finally:
        gpu_detection.detect_gpu_target.cache_clear()


@pytest.mark.parametrize("worker, environ, expected", [
    ("gw5", {"HIP_VISIBLE_DEVICES": "2,3"}, "3"),  # HIP ids are kept as ids
    ("gw5", {"ROCR_VISIBLE_DEVICES": "2,3"}, "1"),  # ROCR survivors are re-indexed from 0
    ("master", {"HIP_VISIBLE_DEVICES": "2,3"}, None),
    ("gw1", {"HSA_MODEL_MEMFILE": "/tmp/m", "HIP_VISIBLE_DEVICES": "2,3"}, None),
    # Set but empty hides every GPU from HIP, so the worker must not get one from amd-smi.
    ("gw3", {"HIP_VISIBLE_DEVICES": ""}, None),
    ("gw3", {"HIP_VISIBLE_DEVICES": " , "}, None),
    ("gw3", {"ROCR_VISIBLE_DEVICES": ""}, None),
], ids=["hip-ids", "rocr-ordinals", "controller", "emulator", "hip-empty", "hip-blank-list",
        "rocr-empty"])
def test_pinned_gpu(monkeypatch, worker, environ, expected):
    from gpu_detection import pinned_gpu

    for var in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "HSA_MODEL_MEMFILE"):
        monkeypatch.delenv(var, raising=False)
    for var, value in environ.items():
        monkeypatch.setenv(var, value)
    assert pinned_gpu(worker) == expected


def test_pinned_gpu_without_a_device_count(monkeypatch):
    """With amd-smi failing and hipInfo reporting 0 devices, the worker pins device 0."""
    import tensilelite.ParallelExecution as parallel_execution
    from gpu_detection import pinned_gpu

    for var in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "HSA_MODEL_MEMFILE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(parallel_execution, "detectAvailableGpus", lambda: 0)
    assert pinned_gpu("gw3") == "0"


_SEEN_AT_COLLECTION = """
import json, os

# Module level runs while the worker collects, before any fixture.
with open(os.path.join(os.environ["SEEN_DIR"], os.environ["PYTEST_XDIST_WORKER"]), "w") as seen:
    json.dump({{name: os.environ.get(name) for name in ("HIP_VISIBLE_DEVICES", "HSA_MODEL_MEMFILE")}},
              seen)


def test_nothing():
    pass
"""

# Loads Tests/conftest.py's hooks into a scratch directory, which has no conftest of its own.
_TESTS_CONFTEST = """
import importlib.util
import sys

sys.path.insert(0, {tests_dir!r})
_spec = importlib.util.spec_from_file_location("tensile_tests_conftest", {conftest!r})
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
pytest_addoption = _module.pytest_addoption
pytest_configure = _module.pytest_configure
pytest_sessionstart = _module.pytest_sessionstart
"""


@pytest.mark.parametrize("environ, expected", [
    ({"HIP_VISIBLE_DEVICES": "4,5"},
     {"gw0": {"HIP_VISIBLE_DEVICES": "4", "HSA_MODEL_MEMFILE": None},
      "gw1": {"HIP_VISIBLE_DEVICES": "5", "HSA_MODEL_MEMFILE": None}}),
    ({"HSA_MODEL_MEMFILE": "/emulator/memfile"},
     {"gw0": {"HIP_VISIBLE_DEVICES": None, "HSA_MODEL_MEMFILE": "/emulator/memfile_gw0"},
      "gw1": {"HIP_VISIBLE_DEVICES": None, "HSA_MODEL_MEMFILE": "/emulator/memfile_gw1"}}),
], ids=["gpu", "emulator-memfile"])
def test_xdist_workers_are_pinned_before_collection(tmp_path, environ, expected):
    """Under ``-n 2`` each worker already has its GPU or emulator memfile while it collects,
    where the unit conftest probes the GPU. A session fixture would set them only afterwards."""
    import json
    import subprocess
    import sys

    tests_dir = _UNIT_DIR.parent
    (tmp_path / "conftest.py").write_text(_TESTS_CONFTEST.format(
        tests_dir=str(tests_dir), conftest=str(tests_dir / "conftest.py")))
    (tmp_path / "test_seen.py").write_text(_SEEN_AT_COLLECTION.format())
    seen_dir = tmp_path / "seen"
    seen_dir.mkdir()
    # Not the outer run's PYTEST_ADDOPTS (it may hold -n or -p no:xdist), and not its GPU
    # variables: an outer xdist worker is itself pinned.
    env = {name: value for name, value in os.environ.items()
           if name not in ("PYTEST_ADDOPTS", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES",
                           "HSA_MODEL_MEMFILE")}
    env.update(environ, SEEN_DIR=str(seen_dir),
               PYTHONPATH=os.pathsep.join(filter(None, sys.path)))
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-n", "2", "-o",
         "addopts=", str(tmp_path / "test_seen.py")],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300, check=False)
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
    seen = {path.name: json.loads(path.read_text()) for path in seen_dir.iterdir()}
    assert seen == expected


class _GpuItem:
    """The part of a collected gpu test the unit conftest's collection hook reads."""

    def __init__(self, path):
        self.nodeid = "test_x.py::test_a"
        self.path = path
        self.stash = {}
        self.added = []
        self._marks = [pytest.mark.gpu.mark]

    def iter_markers(self, name):
        return (m for m in self._marks if m.name == name)

    def get_closest_marker(self, name):
        return next(self.iter_markers(name), None)

    def add_marker(self, mark):
        self.added.append(mark)


def _loaded_conftest(pytestconfig, path):
    """The conftest module pytest loaded from ``path``.

    From pytest's plugin list, not sys.modules: pytest drops a conftest's sys.modules entry
    when several directories each have a conftest.py.
    """
    import os

    return next(
        plugin for plugin in pytestconfig.pluginmanager.get_plugins()
        if os.path.realpath(getattr(plugin, "__file__", None) or "") == str(path))


@pytest.mark.parametrize("hip_present", [True, False], ids=["with-hip", "without-hip"])
def test_any_probe_error_fails_the_gpu_tests(monkeypatch, pytestconfig, hip_present):
    """Any probe error, not only RuntimeError, fails the gpu tests at setup, not collection."""
    import os

    unit_conftest = _loaded_conftest(pytestconfig, _UNIT_DIR / "conftest.py")

    def broken_probe():
        raise ZeroDivisionError("integer modulo by zero")

    monkeypatch.setattr(unit_conftest, "detect_gpu_target", broken_probe)
    # Without hip-python too: a malformed TENSILE_GPU_TARGET raises the same way.
    monkeypatch.setattr(unit_conftest, "hip_available", lambda: hip_present)
    item = _GpuItem(os.path.join(unit_conftest._UNIT_DIR, "test_x.py"))
    unit_conftest.pytest_collection_modifyitems(None, [item])
    assert item.stash[unit_conftest._GPU_PROBE_ERROR] == (
        "ZeroDivisionError: integer modulo by zero")
    assert not item.added  # failed at setup, not skipped


class _RequireGpuConfig:
    """The part of the controller's config that ``Tests/conftest.py`` reads."""

    def getoption(self, name):
        return name == "--require-gpu"


def test_require_gpu_names_any_probe_error(monkeypatch, pytestconfig):
    """A probe error that is not a RuntimeError is a usage error naming it, not a traceback."""
    import gpu_detection

    def broken_probe():
        raise ZeroDivisionError("integer modulo by zero")

    monkeypatch.setattr(gpu_detection, "detect_gpu_target", broken_probe)
    tests_conftest = _loaded_conftest(pytestconfig, _UNIT_DIR.parent / "conftest.py")
    with pytest.raises(pytest.UsageError,
                       match="--require-gpu: ZeroDivisionError: integer modulo by zero"):
        tests_conftest.pytest_configure(_RequireGpuConfig())


def test_require_gpu_names_a_malformed_target_without_hip_python(monkeypatch, pytestconfig):
    import gpu_detection

    monkeypatch.setenv("TENSILE_GPU_TARGET", "gfx95")
    monkeypatch.setattr(gpu_detection, "hip_available", lambda: False)
    tests_conftest = _loaded_conftest(pytestconfig, _UNIT_DIR.parent / "conftest.py")
    gpu_detection.detect_gpu_target.cache_clear()
    try:
        with pytest.raises(pytest.UsageError, match="--require-gpu: TENSILE_GPU_TARGET='gfx95'"):
            tests_conftest.pytest_configure(_RequireGpuConfig())
    finally:
        gpu_detection.detect_gpu_target.cache_clear()
