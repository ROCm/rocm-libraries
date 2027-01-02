# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Keep the boundaries between Kintsugi's two trees and TensileLite from growing.

``utilities/kintsugi`` is the product and ``tensilelite/Kintsugi`` the half that runs the
generator. The product may use the other tree's public names; neither may reach further into
TensileLite than the tables below record. The source is parsed, never imported, so the check
runs without the generator. Remove an entry when its last use goes.

Private names shared between modules of one tree are not checked.
"""

import ast
from pathlib import Path

import pytest

UTILITIES = Path(__file__).resolve().parents[1]
TENSILELITE = UTILITIES.parents[1] / "tensilelite" / "tensilelite"
ROOTS = {"kintsugi": UTILITIES, "tensilelite": TENSILELITE}

# TensileLite modules outside tensilelite.Kintsugi that utilities/kintsugi imports.
INTERNAL_MODULES = {
    "tensilelite.Activation",
    "tensilelite.BenchmarkProblems",
    "tensilelite.BenchmarkStructs",
    "tensilelite.Common.Architectures",
    "tensilelite.Common.DataType",
    "tensilelite.Common.GlobalParameters",
    "tensilelite.Common.MatrixInstructionNaming",
    "tensilelite.Common.Parallel",
    "tensilelite.Common.ScaleAlphaVec",
    "tensilelite.Common.TypeValidationErrors",
    "tensilelite.Common.Types",
    "tensilelite.Common.Utilities",
    "tensilelite.Common.ValidParameters",
    "tensilelite.Contractions",  # the loader's size mapping, so the scorer ranks what it holds
    "tensilelite.ExecutionPolicy",
    "tensilelite.KernelWriterAssembly",
    "tensilelite.LibraryIO",
    "tensilelite.LibraryLogic",
    "tensilelite.SolutionIdGen",
    "tensilelite.SolutionStructs.Problem",
    "tensilelite.SolutionStructs.Validators.MXScaleFormat",
    "tensilelite.Toolchain.Validators",
    "tensilelite.Utilities.DataTypes",  # the type table, which needs no generator
    "tensilelite.create_library.run",
}

# Underscore names used across a package boundary, by the package that uses them.
PRIVATE_NAMES = {
    "kintsugi": {
        "tensilelite.BenchmarkProblems._build_and_validate_solution",
        "tensilelite.Common.Parallel._cgroupMemoryLimit",
        "tensilelite.Kintsugi.logic_loader._toolchain",
        "tensilelite.Kintsugi.space.config._generator_state",
        "tensilelite.Kintsugi.space.config._rejections",
        "tensilelite.SolutionStructs.Problem._HPATypes",
        "tensilelite.SolutionStructs.Problem._defaultProblemType",
        "tensilelite.SolutionStructs.Problem._validGEMMTypes",
        "tensilelite.SolutionStructs.Validators.MXScaleFormat._E8_ONLY",
        "tensilelite.SolutionStructs.Validators.MXScaleFormat._FP4_SCALES",
        "tensilelite.SolutionStructs.Validators.MXScaleFormat._MX_ALL",
    },
    "tensilelite.Kintsugi": {
        "tensilelite.BenchmarkProblems._build_and_validate_solution",
        "tensilelite.SolutionStructs.Problem._defaultProblemType",
        "tensilelite.SolutionStructs.Solution._stinkyTuneAnnounced",
    },
}

NAMEDTUPLE_API = {"_asdict", "_field_defaults", "_fields", "_make", "_replace"}
SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)


def package(module):
    """The side of a boundary a dotted module name is on, or None outside all three."""
    for name in ("kintsugi", "tensilelite.Kintsugi", "tensilelite"):
        if module == name or module.startswith(name + "."):
            return name
    return None


def is_module(dotted):
    """Whether a dotted name under either tree names a module or package, not an attribute."""
    top, *rest = dotted.split(".")
    path = ROOTS[top].joinpath(*rest)
    return path.with_suffix(".py").is_file() or path.is_dir()


def hidden(name):
    dunder = name.startswith("__") and name.endswith("__")
    return name.startswith("_") and not dunder and name not in NAMEDTUPLE_API


def sources(root, prefix):
    """Production modules below ``root`` as (dotted name, path, is a package)."""
    for path in sorted(root.rglob("*.py")):
        parts = path.relative_to(root).with_suffix("").parts
        if {"tests", "Tests", "scripts"} & set(parts):
            continue
        initializer = parts[-1] == "__init__"
        yield ".".join([prefix, *parts[: -1 if initializer else None]]), path, initializer
    launcher = root / "hipblaslt-kintsugi"
    if launcher.is_file():
        yield f"{prefix}.hipblaslt-kintsugi", launcher, False


def relative(module, initializer, level, name):
    """The absolute name of ``name`` imported ``level`` dots up from ``module``."""
    base = module.split(".")
    base = base[: len(base) - level + initializer]
    return ".".join(base + ([name] if name else []))


def own(scope):
    """The nodes of one scope, everything below it that is not inside a nested function."""
    pending = list(ast.iter_child_nodes(scope))
    while pending:
        node = pending.pop()
        yield node
        if not isinstance(node, SCOPES):
            pending.extend(ast.iter_child_nodes(node))


def imports(module, text, initializer=False):
    """The modules one file imports, and each private name it uses with its owner.

    A name is followed to what an import statement, or an assignment from
    ``import_module("constant")``, bound it to in the nearest enclosing scope; a parameter or
    another assignment of the same name hides the import.
    """
    modules, private = set(), set()

    def record(target):
        """Note the module ``target`` names, or the module it is an attribute of."""
        if not package(target):
            return
        if is_module(target):
            modules.add(target)
        else:
            modules.add(target.rpartition(".")[0])
            if hidden(target.rpartition(".")[2]):
                private.add(target)

    def loaded(call, loaders):
        """The module a call imports by a constant name, or None."""
        function = call.func
        named = isinstance(function, ast.Name) and function.id in loaders
        if not named and getattr(function, "attr", "") != "import_module":
            return None
        arguments = {keyword.arg: keyword.value for keyword in call.keywords}
        arguments.update(zip(("name", "package"), call.args))
        name, anchor = (arguments.get(key) for key in ("name", "package"))
        if not isinstance(name, ast.Constant) or not isinstance(name.value, str):
            return None
        if not name.value.startswith("."):
            return name.value
        if not isinstance(anchor, ast.Constant):
            return None
        level = len(name.value) - len(name.value.lstrip("."))
        return relative(anchor.value, True, level, name.value.lstrip("."))

    def visit(scope, outer, loaders):
        bound, loaders = dict(outer), set(loaders)
        arguments = getattr(scope, "args", None)
        for argument in ast.walk(arguments) if arguments else ():
            if isinstance(argument, ast.arg):
                bound.pop(argument.arg, None)
        nodes = list(own(scope))
        stored = {
            node.id
            for node in nodes
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
        }
        for name in stored:
            bound.pop(name, None)
        for node in nodes:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    record(alias.name)
                    head = alias.name.partition(".")[0]
                    bound[alias.asname or head] = alias.name if alias.asname else head
            elif isinstance(node, ast.ImportFrom):
                source = node.module
                if node.level:
                    source = relative(module, initializer, node.level, node.module)
                for alias in node.names:
                    record(f"{source}.{alias.name}")
                    bound[alias.asname or alias.name] = f"{source}.{alias.name}"
                    if f"{source}.{alias.name}" == "importlib.import_module":
                        loaders.add(alias.asname or alias.name)
        for node in nodes:
            if isinstance(node, ast.Call) and (target := loaded(node, loaders)):
                record(target)
            value = getattr(node, "value", None)
            if isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)) and isinstance(
                value, ast.Call
            ):
                names = node.targets if isinstance(node, ast.Assign) else [node.target]
                if (target := loaded(value, loaders)) and len(names) == 1:
                    if isinstance(names[0], ast.Name):
                        bound[names[0].id] = target
        for node in nodes:
            if isinstance(node, ast.Attribute) and hidden(node.attr):
                chain, value = [node.attr], node.value
                while isinstance(value, ast.Attribute):
                    chain.append(value.attr)
                    value = value.value
                if isinstance(value, ast.Name) and value.id in bound:
                    record(".".join([bound[value.id], *reversed(chain)]))
            if isinstance(node, SCOPES):
                visit(node, bound, loaders)

    visit(ast.parse(text), {}, set())
    return modules, private


def survey():
    """For each package, the modules it imports and the private names it takes from elsewhere."""
    found = {}
    for prefix, root in (
        ("kintsugi", UTILITIES),
        ("tensilelite.Kintsugi", TENSILELITE / "Kintsugi"),
    ):
        modules, private = set(), set()
        for module, path, initializer in sources(root, prefix):
            imported, used = imports(module, path.read_text(encoding="utf-8"), initializer)
            modules.update(imported)
            private.update(crossing(prefix, used))
        found[prefix] = (modules, private)
    return found


def crossing(prefix, private):
    """The private names that belong to another package than ``prefix``."""
    return {name for name in private if package(name) not in (None, prefix)}


def differences(found, allowed):
    return {"new": sorted(found - allowed), "no longer used": sorted(allowed - found)}


def test_utilities_import_only_the_listed_tensilelite_internals():
    modules, _ = survey()["kintsugi"]
    internal = {name for name in modules if package(name) == "tensilelite"} - {"tensilelite"}
    assert differences(internal, INTERNAL_MODULES) == {"new": [], "no longer used": []}


def test_private_names_cross_a_package_boundary_only_where_listed():
    for name, (_, private) in survey().items():
        assert differences(private, PRIVATE_NAMES[name]) == {"new": [], "no longer used": []}, name


def test_the_generator_half_never_imports_the_product():
    modules, _ = survey()["tensilelite.Kintsugi"]
    assert not {name for name in modules if package(name) == "kintsugi"}


def test_tensilelite_never_imports_kintsugi():
    users = []
    for module, path, initializer in sources(TENSILELITE, "tensilelite"):
        text = path.read_text(encoding="utf-8")
        if package(module) == "tensilelite" and "kintsugi" in text.lower():
            modules, _ = imports(module, text, initializer)
            if any(package(name) in ("kintsugi", "tensilelite.Kintsugi") for name in modules):
                users.append(module)
    assert not users


HERE = "kintsugi.advisor.zeroshot.example"
TYPES = "tensilelite.Common.Types"
LOADER = "tensilelite.Kintsugi.logic_loader"


@pytest.mark.parametrize(
    "text, modules, private",
    [
        (f"import {TYPES}\n{TYPES}._hidden", {TYPES}, {f"{TYPES}._hidden"}),
        (
            f"import {TYPES} as t\nt._hidden\nt.SemanticVersion._fields",
            {TYPES},
            {f"{TYPES}._hidden"},
        ),
        ("from tensilelite.Common import Types\nTypes.__name__", {TYPES}, set()),
        (f"from {LOADER} import _toolchain", {LOADER}, {f"{LOADER}._toolchain"}),
        ("from ...schema import _validate_source", {"kintsugi.schema"}, set()),
        ("from . import oracle\noracle._x", {"kintsugi.advisor.zeroshot.oracle"}, set()),
        (
            f"import importlib\nm = importlib.import_module('{TYPES}')\nm._hidden",
            {TYPES},
            {f"{TYPES}._hidden"},
        ),
        (
            f"from importlib import import_module as load\nm = load(name='{TYPES}')\nm._hidden",
            {TYPES},
            {f"{TYPES}._hidden"},
        ),
        (
            "import importlib\nimportlib.import_module('.Kintsugi.planner', 'tensilelite')",
            {"tensilelite.Kintsugi.planner"},
            set(),
        ),
        # Each function has its own bindings, and a parameter hides an import of its name.
        (
            f"def a():\n    import {TYPES} as t\n    t._one\n"
            f"def b():\n    import {LOADER} as t\n    t._two\n"
            f"def c(t):\n    t._three\n",
            {TYPES, LOADER},
            {f"{TYPES}._one", f"{LOADER}._two"},
        ),
        (
            f"import {TYPES} as t\ndef f():\n    t = object()\n    t._local\ndef g():\n    t._seen",
            {TYPES},
            {f"{TYPES}._seen"},
        ),
    ],
)
def test_the_scanner_follows_each_import_form(text, modules, private):
    imported, used = imports(HERE, text)
    assert {name for name in imported if package(name)} == modules
    assert crossing("kintsugi", used) == private
