# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Exercise the benchmarks package without a developer's Python environment.

The tree under test is staged from the install rules in hipBLASLt's ``CMakeLists.txt``, so a
file the rules leave out, or put elsewhere, is missing here as it would be after
``cmake --install``.
"""

import ast
import fnmatch
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from ..schema import decode, encode
from .cases import candidates, edit, predictions

PACKAGE = Path(__file__).resolve().parents[1]
HIPBLASLT = PACKAGE.parents[1]
GENERATOR = HIPBLASLT / "tensilelite"
# Left out of the installed package on purpose. The launcher is installed to bin.
NOT_INSTALLED = (
    "*.md",
    "docs",
    "hipblaslt-kintsugi",
    "tests",
    "scripts",
    "pyproject.toml",
    "__pycache__",
    ".*",
)
# Third-party packages a module may need at import; the launcher itself needs none.
OPTIONAL = {"numpy", "scipy", "yaml"}
PLACES = {"${CMAKE_INSTALL_BINDIR}": "bin", "${CMAKE_INSTALL_DATADIR}": "share"}


def install_rules():
    """The ``rocm_install`` rules that install Kintsugi, as dictionaries.

    Only the forms these rules use are read; anything else fails, so that another form is
    added here deliberately.
    """
    text = re.sub(r"#[^\n]*", "", (HIPBLASLT / "CMakeLists.txt").read_text(encoding="utf-8"))
    rules = []
    for block in re.findall(r"rocm_install\((.*?)\)", text, re.DOTALL):
        if "/utilities/kintsugi" not in block and "/hipblaslt/tensilelite" not in block:
            continue
        words = [word.strip('"') for word in re.findall(r'"[^"]*"|\S+', block)]
        rule = {"kind": words.pop(0), "sources": [], "patterns": [], "excluded": []}
        assert rule["kind"] in ("PROGRAMS", "DIRECTORY", "FILES"), block
        while words[0] != "DESTINATION":
            source = words.pop(0)
            assert source.startswith("${CMAKE_CURRENT_SOURCE_DIR}/"), block
            rule["sources"].append(HIPBLASLT / source.partition("/")[2])
        place, _, below = words[1].partition("/")
        rule["destination"] = Path(PLACES[place]) / below
        assert words[2] == "COMPONENT", block
        rule["component"] = words[3]
        words = words[4:]
        if words:
            assert rule["kind"] == "DIRECTORY" and words.pop(0) == "FILES_MATCHING", block
        while words:
            assert words.pop(0) == "PATTERN", block
            name = words.pop(0)
            if words and words[0] == "EXCLUDE":
                words.pop(0)
                rule["excluded"].append(name)
            else:
                rule["patterns"].append(name)
        rules.append(rule)
    return rules


def install(prefix):
    """Stage what ``cmake --install`` of the benchmarks component puts under ``prefix``."""
    rules = install_rules()
    assert {rule["component"] for rule in rules} == {"benchmarks"}
    assert [rule["kind"] for rule in rules].count("PROGRAMS") == 1
    for rule in rules:
        target = prefix / rule["destination"]
        target.mkdir(parents=True, exist_ok=True)
        for source in rule["sources"]:
            if rule["kind"] != "DIRECTORY":
                shutil.copy(source, target / source.name)
                continue
            for path in source.rglob("*"):
                parts = path.relative_to(source).parts
                skipped = any(
                    fnmatch.fnmatch(part, name) for part in parts for name in rule["excluded"]
                )
                wanted = any(fnmatch.fnmatch(path.name, name) for name in rule["patterns"])
                if path.is_file() and wanted and not skipped:
                    copy = target / source.name / path.relative_to(source)
                    copy.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, copy)
    return prefix / "bin" / "hipblaslt-kintsugi"


def test_installed_launcher_without_generator(tmp_path):
    launcher = install(tmp_path)

    def run(*args):
        return subprocess.run(
            [sys.executable, "-ISB", launcher, *args, "--json"], cwd=tmp_path, capture_output=True
        )

    plan = candidates(edit())
    (tmp_path / "plan.json").write_bytes(encode(plan))
    (tmp_path / "predictions.json").write_bytes(encode(predictions(plan)))
    result = run("prioritize", "--candidates", "plan.json", "--predictions", "predictions.json")
    assert result.returncode == 0, result.stderr
    assert decode(result.stdout)["queue"] == [plan["edits"][0]["id"]]
    result = run("candidates", "--logic", "logic.yaml")
    assert result.returncode == 2 and "TensileLite" in decode(result.stdout)["error"]

    result = run("structure", "--logic", "logic.yaml")
    assert result.returncode == 2
    assert "requires the TensileLite generator" in decode(result.stdout)["error"]


def test_launcher_in_a_checkout_finds_the_package_beside_it(tmp_path):
    """From the source tree the launcher adds its own package, ahead of any other of that name
    on the caller's path; TensileLite is the caller's."""
    (tmp_path / "kintsugi.py").write_text("raise ImportError('not the package of the launcher')\n")
    result = subprocess.run(
        [sys.executable, "-B", PACKAGE / "hipblaslt-kintsugi", "--help"],
        cwd=tmp_path,
        env=dict(os.environ, PYTHONPATH=os.pathsep.join([str(tmp_path), str(GENERATOR)])),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[0].startswith("usage: hipblaslt-kintsugi ")


def test_install_rules_cover_every_data_file(tmp_path):
    """Everything in the package is installed, except what ``NOT_INSTALLED`` names."""
    install(tmp_path)
    installed = tmp_path / "share" / "hipblaslt" / "kintsugi"
    left_out = [
        str(path.relative_to(PACKAGE))
        for path in PACKAGE.rglob("*")
        if path.is_file()
        and not any(
            fnmatch.fnmatch(part, name)
            for part in path.relative_to(PACKAGE).parts
            for name in NOT_INSTALLED
        )
        and not (installed / path.relative_to(PACKAGE)).is_file()
    ]
    assert not left_out


def test_nothing_kept_out_on_purpose_is_installed(tmp_path):
    install(tmp_path)
    installed = tmp_path / "share" / "hipblaslt" / "kintsugi"
    unwanted = [
        str(path.relative_to(installed))
        for path in installed.rglob("*")
        if any(
            fnmatch.fnmatch(part, name)
            for part in path.relative_to(installed).parts
            for name in NOT_INSTALLED
        )
    ]
    assert not unwanted


def test_installed_modules_import_only_installed_tensilelite_files(tmp_path):
    """No module's import-time statements name a TensileLite file the install leaves out.

    Read from the source, so an import that follows one of a missing third-party package
    is seen too. Imports inside functions run later and are not checked.
    """
    share = install(tmp_path).parents[1] / "share" / "hipblaslt"
    absent = []
    for path in sorted((share / "kintsugi").rglob("*.py")):
        pending = list(ast.parse(path.read_text(encoding="utf-8")).body)
        while pending:
            node = pending.pop()
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                continue
            pending.extend(ast.iter_child_nodes(node))
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and not node.level:
                names = [f"{node.module}.{alias.name}" for alias in node.names]
            for name in names:
                if name.split(".")[0] != "tensilelite":
                    continue
                module = share.joinpath(*name.split("."))
                # ``from package.module import name`` needs the module, not ``name``.
                places = (module, module.parent)
                if not any(
                    place.with_suffix(".py").is_file() or place.is_dir() for place in places
                ):
                    absent.append(f"{path.relative_to(share)}: {name}")
    assert not absent


IMPORT_ALL = """
import importlib, json, pkgutil, sys
import kintsugi
missing = {}
for module in pkgutil.walk_packages(kintsugi.__path__, "kintsugi."):
    if module.name.endswith("__main__"):
        continue
    try:
        importlib.import_module(module.name)
    except ModuleNotFoundError as error:
        missing[module.name] = error.name
import tensilelite
from tensilelite.Kintsugi import parameters
found = {"missing": missing, "generator": getattr(tensilelite, "__file__", None)}
print(json.dumps(dict(found, parameters=parameters.__file__)))
"""


def import_all(tmp_path, *paths):
    share = install(tmp_path).parents[1] / "share" / "hipblaslt"
    code = f"import sys; sys.path[:0] = {[str(share), *map(str, paths)]!r}\n{IMPORT_ALL}"
    result = subprocess.run(
        [sys.executable, "-ISB", "-c", code], cwd=tmp_path, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout), share


def test_every_installed_module_imports_without_the_generator(tmp_path):
    """Importing each installed module misses nothing but an optional third-party package.

    The interpreter runs without site-packages, so NumPy, SciPy and PyYAML are absent.
    """
    found, share = import_all(tmp_path)
    assert found["generator"] is None  # the installed helpers form a namespace package
    assert Path(found["parameters"]).is_relative_to(share)
    assert {lost.split(".")[0] for lost in found["missing"].values()} <= OPTIONAL


def test_a_full_tensilelite_takes_precedence_over_the_installed_helpers(tmp_path):
    found, _ = import_all(tmp_path, GENERATOR)
    assert Path(found["generator"]).parent == GENERATOR / "tensilelite"
    assert Path(found["parameters"]).is_relative_to(GENERATOR)
    assert {lost.split(".")[0] for lost in found["missing"].values()} <= OPTIONAL
