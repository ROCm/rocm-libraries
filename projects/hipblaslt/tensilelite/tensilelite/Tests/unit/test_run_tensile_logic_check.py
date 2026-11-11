# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Unit tests for the ``--changed-files`` scoping in hipBLASLt's
``scripts/run_tensile_logic_check.py``.

The logic-corpus component lane passes a pull request's changed paths, and the
script turns them into the set of architectures ``TensileLogic --check-all``
validates. An empty set skips the check, so a mistake here quietly turns the
lane into a no-op. Logic-file cases use a synthetic tree under ``tmp_path``;
validator cases need no files, because a validator path decides the answer
before any logic is read.
"""

import ast
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

_SCRIPT = Path(__file__).resolve().parents[4] / "scripts" / "run_tensile_logic_check.py"
_LOGIC_REL = Path("library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full")


@pytest.fixture(scope="module")
def script():
    if not _SCRIPT.is_file():
        pytest.skip("hipBLASLt scripts/ is not in this tree")
    spec = importlib.util.spec_from_file_location("run_tensile_logic_check", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def project(tmp_path):
    """A hipBLASLt project root two levels below a repository root."""
    root = tmp_path / "repo" / "projects" / "hipblaslt"
    (root / "tensilelite" / "tensilelite" / "TensileLogic").mkdir(parents=True)
    return root


def _write_logic(root, rel, arch):
    path = root / _LOGIC_REL / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"MinimumRequiredVersion: 5.0.0\nScheduleName: {arch}\nArchitectureName: {arch}\n"
        "CUCount: null\nDeviceNames: []\nLibraryType: Equality\n"
    )
    return "projects/hipblaslt" / _LOGIC_REL / rel


def _changed(tmp_path, *lines):
    listFile = tmp_path / "changed_files.txt"
    listFile.write_text("".join(f"{line}\n" for line in lines))
    return listFile


def test_changed_logic_files_select_their_declared_architectures(script, project, tmp_path):
    a = _write_logic(project, "gfx1151/Equality/a.yaml", "gfx1151")
    b = _write_logic(project, "aldebaran/GridBased/b.yaml", "gfx90a")
    listFile = _changed(tmp_path, a, "", b)
    assert script._changed_architectures(project, listFile) == {"gfx1151", "gfx90a"}


def test_absolute_paths_are_accepted(script, project, tmp_path):
    rel = _write_logic(project, "gfx1151/Equality/a.yaml", "gfx1151")
    listFile = _changed(tmp_path, project.parents[1] / rel)
    assert script._changed_architectures(project, listFile) == {"gfx1151"}


def test_deleted_logic_file_takes_the_architecture_of_its_directory(script, project, tmp_path):
    _write_logic(project, "gfx1151/Equality/kept.yaml", "gfx1151")
    deleted = "projects/hipblaslt" / _LOGIC_REL / "gfx1151/Equality/deleted.yaml"
    assert script._changed_architectures(project, _changed(tmp_path, deleted)) == {"gfx1151"}


def test_deleted_logic_directory_checks_everything(script, project, tmp_path):
    deleted = "projects/hipblaslt" / _LOGIC_REL / "gfx1151/Equality/deleted.yaml"
    assert script._changed_architectures(project, _changed(tmp_path, deleted)) is None


def test_paths_outside_logic_and_validators_select_nothing(script, project, tmp_path):
    listFile = _changed(
        tmp_path,
        "projects/hipblaslt/tensilelite/tox.ini",
        "projects/hipblaslt/tensilelite/tensilelite/Tests/unit/logic_corpus.py",
        ".github/workflows/component-ci-logic-corpus.yml",
        "projects/hipblaslt/tensilelite/tensilelite/KernelWriterAssembly.py",
    )
    assert script._changed_architectures(project, listFile) == set()


@pytest.mark.parametrize(
    "validator",
    [
        "projects/hipblaslt/tensilelite/tensilelite/logic/run.py",
        "projects/hipblaslt/tensilelite/tensilelite/logic/known_bugs.yaml",
        "projects/hipblaslt/tensilelite/tensilelite/CustomYamlLoader.py",
        "projects/hipblaslt/scripts/run_tensile_logic_check.py",
        # Code outside logic/ that --check-all decides with (ROCM-33914).
        "projects/hipblaslt/tensilelite/tensilelite/SolutionStructs/Validators/MatrixInstruction.py",
        "projects/hipblaslt/tensilelite/tensilelite/SolutionStructs/Validators/WorkGroup.py",
        "projects/hipblaslt/tensilelite/tensilelite/SolutionStructs/Problem.py",
        "projects/hipblaslt/tensilelite/tensilelite/SolutionStructs/Utilities.py",
        "projects/hipblaslt/tensilelite/tensilelite/Common/__init__.py",
        "projects/hipblaslt/tensilelite/tensilelite/Common/Architectures.py",
        "projects/hipblaslt/tensilelite/tensilelite/Common/Capabilities.py",
        "projects/hipblaslt/tensilelite/tensilelite/Common/DataType.py",
        "projects/hipblaslt/tensilelite/tensilelite/Common/GlobalParameters.py",
        "projects/hipblaslt/tensilelite/tensilelite/Common/MatrixInstructionNaming.py",
        "projects/hipblaslt/tensilelite/tensilelite/Common/Parallel.py",
        "projects/hipblaslt/tensilelite/tensilelite/Common/Types.py",
        "projects/hipblaslt/tensilelite/tensilelite/Common/Utilities.py",
        "projects/hipblaslt/tensilelite/tensilelite/Common/ValidParameters.py",
        "projects/hipblaslt/tensilelite/tensilelite/Toolchain/Validators.py",
        "projects/hipblaslt/tensilelite/tensilelite/CustomKernels.py",
        "projects/hipblaslt/tensilelite/tensilelite/CustomKernels/"
        "RuntimeGroup_Cijk_Alik_Bljk_I4B_BBS_BH_SABBGU8_UserArgs_MT128x128x64_MI16x16x1_SK_gfx1151.s",
        "projects/hipblaslt/tensilelite/tensilelite/LibraryIO.py",
        "projects/hipblaslt/tensilelite/tensilelite/resources.py",
        "projects/hipblaslt/tensilelite/rocisa/rocisa/include/hardware_caps.hpp",
        "projects/hipblaslt/tensilelite/rocisa/rocisa/include/instruction/mfma.hpp",
    ],
)
def test_a_changed_validator_checks_everything(script, tmp_path, validator):
    # The real project root: the script compares against its own location.
    root = _SCRIPT.parents[1]
    assert script._changed_architectures(root, _changed(tmp_path, validator)) is None


_COMPONENT_CI = _SCRIPT.parents[3] / ".github" / "scripts" / "component_ci.py"


@pytest.fixture(scope="module")
def component_ci():
    """.github/scripts/component_ci.py, which decides whether the lane runs."""
    if not _COMPONENT_CI.is_file():
        # The logic-corpus lane checks it out and sets this, so it cannot skip there.
        if os.environ.get("HIPBLASLT_REQUIRE_LOGIC_CORPUS"):
            pytest.fail(f"{_COMPONENT_CI} is missing")
        pytest.skip(".github/scripts is not in this tree")
    sys.path.insert(0, str(_COMPONENT_CI.parent))
    try:
        spec = importlib.util.spec_from_file_location("component_ci", _COMPONENT_CI)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(_COMPONENT_CI.parent))
    return module


def _module_file(package, parts):
    target = package.joinpath(*parts)
    for candidate in (target.with_suffix(".py"), target / "__init__.py"):
        if candidate.is_file():
            return candidate
    return None


def _defines(path, name):
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name == name:
                return True
        elif isinstance(node, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
                return True
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id == name:
                return True
    return False


def _resolve_import_from(package, path, node):
    here = list(path.parent.relative_to(package).parts)
    dotted = node.module.split(".") if node.module else []
    if node.level:
        if node.level - 1 > len(here):
            return None
        return here[: len(here) - (node.level - 1)] + dotted
    if dotted and dotted[0] == "tensilelite":
        return dotted[1:]
    return None


def _reexport_sources(package, module_path, name, seen=None):
    """The TensileLite modules a package __init__.py re-exports *name* from
    (or all modules it re-exports when *name* is ``"*"``), following named and
    star re-exports across relative and ``tensilelite.`` imports."""
    if seen is None:
        seen = set()
    key = (module_path, name)
    if key in seen:
        return
    seen.add(key)

    for node in ast.parse(module_path.read_text()).body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".")[0]
                if name != "*" and bound != name:
                    continue
                parts = alias.name.split(".")
                if parts[0] == "tensilelite":
                    source = _module_file(package, parts[1:])
                    if source:
                        yield source
            continue
        if not isinstance(node, ast.ImportFrom):
            continue
        parts = _resolve_import_from(package, module_path, node)
        if parts is None:
            continue
        source = _module_file(package, parts)
        for alias in node.names:
            submodule = _module_file(package, parts + [alias.name]) if alias.name != "*" else None
            if name == "*":
                target = submodule or source
                if target:
                    yield target
                    # A star import binds what that module star-imports too.
                    if alias.name == "*" or target.name == "__init__.py":
                        yield from _reexport_sources(package, target, "*", seen)
                continue
            if alias.name == "*":
                if not source:
                    continue
                if _defines(source, name):
                    yield source
                else:
                    downstream = list(_reexport_sources(package, source, name, seen))
                    if downstream:
                        yield source
                        yield from downstream
                continue
            if (alias.asname or alias.name) == name:
                target = submodule or source
                if target:
                    yield target
                    if not submodule:
                        yield from _reexport_sources(package, target, alias.name, seen)


def _tensilelite_imports(package, path, text=None):
    """The TensileLite modules a file imports: relative imports, including
    `from .. import X`; absolute `tensilelite.` imports; and, for a name taken
    from a package __init__.py, the module it re-exports that name from.
    Imports by string, such as importlib.import_module(), are not seen; the
    lane's daily whole-corpus run covers those."""
    for node in ast.walk(ast.parse(path.read_text() if text is None else text)):
        if isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                if parts[0] == "tensilelite":
                    found = _module_file(package, parts[1:])
                    if found:
                        yield found
            continue
        if not isinstance(node, ast.ImportFrom):
            continue
        parts = _resolve_import_from(package, path, node)
        if parts is None:
            continue
        found = _module_file(package, parts)
        for alias in node.names:
            submodule = _module_file(package, parts + [alias.name]) if alias.name != "*" else None
            if submodule:
                yield submodule
                continue
            # A name defined in, or re-exported by, the module itself.
            if found:
                yield found
                if found.name == "__init__.py":
                    yield from _reexport_sources(package, found, alias.name)


def test_every_module_logic_decides_with_runs_the_lane_and_checks_everything(
    script, component_ci, tmp_path
):
    # A new import in logic/ or its validators must reach both selectors:
    # component_ci.py must run the lane, and the wrapper must check the whole
    # corpus. Either alone lets a change to that module skip validation.
    root = _SCRIPT.parents[1]
    package = root / "tensilelite" / "tensilelite"
    logic = sorted((package / "logic").rglob("*.py"))
    validatorDir = package / "SolutionStructs" / "Validators"
    validators = sorted(
        {
            p
            for s in logic
            for p in _tensilelite_imports(package, s)
            if p.parent == validatorDir and p.name != "__init__.py"
        }
    )
    assert {"MatrixInstruction.py", "WorkGroup.py"} <= {p.name for p in validators}, validators
    sources = logic + validators
    imported = {
        p.relative_to(package).as_posix() for s in sources for p in _tensilelite_imports(package, s)
    }
    assert {"SolutionStructs/Problem.py", "Common/Utilities.py"} <= imported, imported
    lane_skipped, wrapper_scoped = [], []
    for rel in sorted(imported):
        path = f"projects/hipblaslt/tensilelite/tensilelite/{rel}"
        if not component_ci.detect_changed_components({path})["hipblaslt_logic_corpus"]:
            lane_skipped.append(rel)
        if script._changed_architectures(root, _changed(tmp_path, path)) is not None:
            wrapper_scoped.append(rel)
    assert (lane_skipped, wrapper_scoped) == ([], []), (
        f"Imported by logic/ but missing from component_ci.py's hipblaslt_logic_corpus: "
        f"{lane_skipped}; missing from run_tensile_logic_check.py's validators: {wrapper_scoped}"
    )


def test_import_scan_follows_named_reexports(tmp_path):
    package = tmp_path / "pkg"
    (package / "Sub").mkdir(parents=True)
    (package / "Sub" / "__init__.py").write_text("from .Impl import helper as helper\n")
    (package / "Sub" / "Impl.py").write_text("def helper():\n    pass\n")
    probe = package / "logic" / "probe.py"
    found = {
        p.relative_to(package).as_posix()
        for p in _tensilelite_imports(package, probe, "from ..Sub import helper\n")
    }
    assert found == {"Sub/__init__.py", "Sub/Impl.py"}


def test_import_scan_follows_package_star_imports(tmp_path):
    package = tmp_path / "pkg"
    (package / "Sub").mkdir(parents=True)
    (package / "Sub" / "__init__.py").write_text("from .A import *\nfrom .B import helper\n")
    (package / "Sub" / "A.py").write_text("def a():\n    pass\n")
    (package / "Sub" / "B.py").write_text("def helper():\n    pass\n")
    probe = package / "logic" / "probe.py"
    found = {
        p.relative_to(package).as_posix()
        for p in _tensilelite_imports(package, probe, "from ..Sub import *\n")
    }
    assert found == {"Sub/__init__.py", "Sub/A.py", "Sub/B.py"}


def test_import_scan_follows_nested_star_imports(tmp_path):
    package = tmp_path / "pkg"
    (package / "Sub").mkdir(parents=True)
    (package / "Sub" / "__init__.py").write_text("from .A import *\n")
    (package / "Sub" / "A.py").write_text("from .Leaf import *\n")
    (package / "Sub" / "Leaf.py").write_text("def deep():\n    pass\n")
    probe = package / "logic" / "probe.py"
    found = {
        p.relative_to(package).as_posix()
        for p in _tensilelite_imports(package, probe, "from ..Sub import *\n")
    }
    assert found == {"Sub/__init__.py", "Sub/A.py", "Sub/Leaf.py"}


def test_import_scan_follows_reexported_imports_and_other_init_forms(tmp_path):
    package = tmp_path / "pkg"
    (package / "Sub").mkdir(parents=True)
    (package / "Other.py").write_text("def from_other():\n    pass\n")
    (package / "Leaf.py").write_text("def from_leaf():\n    pass\n")
    (package / "Sub" / "Mid.py").write_text("from ..Leaf import from_leaf\n")
    (package / "Sub" / "Mod.py").write_text("VALUE = 1\n")
    (package / "Sub" / "__init__.py").write_text(
        "from .Mid import *\n"
        "from ..Other import from_other\n"
        "from . import Mod as aliased_mod\n"
    )
    probe = package / "logic" / "probe.py"
    found = {
        p.relative_to(package).as_posix()
        for p in _tensilelite_imports(
            package,
            probe,
            "from ..Sub import from_leaf, from_other, aliased_mod\n",
        )
    }
    assert found == {
        "Sub/__init__.py",
        "Sub/Mid.py",
        "Leaf.py",
        "Other.py",
        "Sub/Mod.py",
    }


@pytest.mark.parametrize(
    "importLine,expected",
    [
        ("from ..Common.Types import IsaVersion", "Common/Types.py"),
        ("from .. import Contractions", "Contractions.py"),
        ("from ..Common import IsaVersion", "Common/Types.py"),
        ("import tensilelite.Hardware", "Hardware.py"),
        ("from tensilelite.Hardware import parseDeviceNameToHex", "Hardware.py"),
        ("from ..Common import elineno", "Common/Utilities.py"),
        ("from ..Common import *", "Common/Utilities.py"),
        ("from ..Common import isPersistentDataParallel", "ExecutionPolicy.py"),
    ],
)
def test_import_scan_resolves_each_import_form(importLine, expected):
    package = _SCRIPT.parents[1] / "tensilelite" / "tensilelite"
    if not (package / expected).is_file():
        pytest.skip(f"{expected} is not in this tree")
    # Scanned as if the line sat in a file in logic/; nothing is written there.
    probe = package / "logic" / "probe.py"
    found = {
        p.relative_to(package).as_posix() for p in _tensilelite_imports(package, probe, importLine)
    }
    assert expected in found


@pytest.mark.parametrize(
    "argv,expected",
    [
        (["--changed-files=list.txt"], "list.txt"),
        (["--changed-files="], ""),
        ([], None),
    ],
)
def test_parse_argv_reads_changed_files(script, monkeypatch, argv, expected):
    monkeypatch.setattr(sys, "argv", ["run_tensile_logic_check.py", *argv])
    _, changedFiles, passthrough = script._parse_argv(_SCRIPT.parents[1])
    assert changedFiles == expected
    assert passthrough == []


def test_parse_argv_rejects_a_separate_changed_files_value(script, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run_tensile_logic_check.py", "--changed-files", "list.txt"])
    with pytest.raises(SystemExit):
        script._parse_argv(_SCRIPT.parents[1])


def _fake_git(script, monkeypatch, has_parent: bool, base: dict) -> list:
    """Replace ``git`` in the script with an in-memory stand-in.

    Args:
        script: The loaded check script.
        monkeypatch: Pytest monkeypatch fixture.
        has_parent: Whether ``git rev-parse HEAD^`` succeeds.
        base: Base-revision text keyed by repository-relative path.

    Returns:
        The list that records each git argument vector.

    Raises:
        None.
    """
    calls = []

    def run(args, **kwargs):
        calls.append(args)
        if args[1] == "rev-parse":
            return subprocess.CompletedProcess(args, 0 if has_parent else 1, b"", b"")
        rel = args[2].split(":", 1)[1]
        if rel not in base:
            return subprocess.CompletedProcess(args, 128, b"", b"fatal")
        return subprocess.CompletedProcess(args, 0, base[rel].encode(), b"")

    monkeypatch.setattr(script.subprocess, "run", run)
    return calls


def test_base_revision_text_reads_the_parent_commit(script, monkeypatch, tmp_path):
    """``git show HEAD^:path`` gives the text; a missing blob gives None.

    Args:
        script: The loaded check script.
        monkeypatch: Pytest monkeypatch fixture.
        tmp_path: Pytest temporary directory.

    Returns:
        None.

    Raises:
        AssertionError: If the text or the git arguments are wrong.
    """
    calls = _fake_git(script, monkeypatch, True, {"a.yaml": "old\n"})
    assert script._base_revision_text(tmp_path, "a.yaml") == "old\n"
    assert script._base_revision_text(tmp_path, "b.yaml") is None
    assert calls[0] == ["git", "show", "HEAD^:a.yaml"]


def test_check_logic_changes_fails_a_new_list_file(script, project, tmp_path, monkeypatch, capsys):
    """A new list-format logic file exits 1 and names the file.

    Args:
        script: The loaded check script.
        project: Synthetic hipBLASLt project root.
        tmp_path: Pytest temporary directory.
        monkeypatch: Pytest monkeypatch fixture.
        capsys: Pytest output capture.

    Returns:
        None.

    Raises:
        AssertionError: If the new list file passes.
    """
    rel = "projects/hipblaslt" / _LOGIC_REL / "gfx1151/Equality/new.yaml"
    (project.parents[1] / rel).parent.mkdir(parents=True)
    (project.parents[1] / rel).write_text("- [a]\n")
    _fake_git(script, monkeypatch, True, {})
    with pytest.raises(SystemExit) as raised:
        script._check_logic_changes(project, _changed(tmp_path, rel))
    assert raised.value.code == 1
    assert f"{rel.as_posix()}: List-format library logic was added" in capsys.readouterr().err


def test_check_logic_changes_passes_an_unchanged_rule(script, project, tmp_path, monkeypatch):
    """An edited list file that was already a list passes.

    Args:
        script: The loaded check script.
        project: Synthetic hipBLASLt project root.
        tmp_path: Pytest temporary directory.
        monkeypatch: Pytest monkeypatch fixture.

    Returns:
        None.

    Raises:
        AssertionError: If the edit is rejected.
    """
    rel = "projects/hipblaslt" / _LOGIC_REL / "gfx1151/Equality/old.yaml"
    (project.parents[1] / rel).parent.mkdir(parents=True)
    (project.parents[1] / rel).write_text("- [a]\n- [b]\n")
    _fake_git(script, monkeypatch, True, {rel.as_posix(): "- [a]\n"})
    assert script._check_logic_changes(project, _changed(tmp_path, rel)) is None


def test_check_logic_changes_needs_the_parent_commit(script, project, tmp_path, monkeypatch):
    """Without ``HEAD^`` a logic change cannot be compared, so the run stops.

    Args:
        script: The loaded check script.
        project: Synthetic hipBLASLt project root.
        tmp_path: Pytest temporary directory.
        monkeypatch: Pytest monkeypatch fixture.

    Returns:
        None.

    Raises:
        AssertionError: If the run continues.
    """
    rel = _write_logic(project, "gfx1151/Equality/a.yaml", "gfx1151")
    _fake_git(script, monkeypatch, False, {})
    with pytest.raises(SystemExit, match="HEAD\\^ is not available"):
        script._check_logic_changes(project, _changed(tmp_path, rel))


def test_check_logic_changes_skips_git_without_logic_files(script, project, tmp_path, monkeypatch):
    """A change with no logic file does not call git.

    Args:
        script: The loaded check script.
        project: Synthetic hipBLASLt project root.
        tmp_path: Pytest temporary directory.
        monkeypatch: Pytest monkeypatch fixture.

    Returns:
        None.

    Raises:
        AssertionError: If git is called.
    """
    calls = _fake_git(script, monkeypatch, False, {})
    script._check_logic_changes(project, _changed(tmp_path, "README.md"))
    assert calls == []


def test_main_compares_changed_logic_before_scoping(script, monkeypatch, tmp_path, capsys):
    """``main`` runs the base-revision comparison on a ``--changed-files`` run.

    Args:
        script: The loaded check script.
        monkeypatch: Pytest monkeypatch fixture.
        tmp_path: Pytest temporary directory.
        capsys: Pytest output capture.

    Returns:
        None.

    Raises:
        AssertionError: If the comparison is skipped.
    """
    listFile = _changed(tmp_path, "README.md")
    compared = []
    monkeypatch.setattr(sys, "argv", ["run_tensile_logic_check.py", f"--changed-files={listFile}"])
    monkeypatch.setattr(script, "_ensure_paths", lambda *args: None)
    monkeypatch.setattr(script, "_check_logic_changes", lambda root, path: compared.append(path))
    monkeypatch.setattr(script, "_changed_architectures", lambda root, path: set())
    script.main()
    assert compared == [listFile]
    assert "nothing to check" in capsys.readouterr().out
