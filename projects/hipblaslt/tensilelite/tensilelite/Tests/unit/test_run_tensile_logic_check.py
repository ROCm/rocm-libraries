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
        "projects/hipblaslt/tensilelite/tensilelite/Common/Architectures.py",
        "projects/hipblaslt/tensilelite/tensilelite/Common/Capabilities.py",
        "projects/hipblaslt/tensilelite/tensilelite/Common/DataType.py",
        "projects/hipblaslt/tensilelite/tensilelite/Common/GlobalParameters.py",
        "projects/hipblaslt/tensilelite/tensilelite/Common/MatrixInstructionNaming.py",
        "projects/hipblaslt/tensilelite/tensilelite/Common/ValidParameters.py",
        "projects/hipblaslt/tensilelite/tensilelite/CustomKernels.py",
        "projects/hipblaslt/tensilelite/tensilelite/CustomKernels/"
        "RuntimeGroup_Cijk_Alik_Bljk_I4B_BBS_BH_SABBGU8_UserArgs_MT128x128x64_MI16x16x1_SK_gfx1151.s",
        "projects/hipblaslt/tensilelite/tensilelite/LibraryIO.py",
        "projects/hipblaslt/tensilelite/tensilelite/resources.py",
        "projects/hipblaslt/tensilelite/rocisa/rocisa/include/hardware_caps.hpp",
    ],
)
def test_a_changed_validator_checks_everything(script, tmp_path, validator):
    # The real project root: the script compares against its own location.
    root = _SCRIPT.parents[1]
    assert script._changed_architectures(root, _changed(tmp_path, validator)) is None


# Modules logic/ or its validators import that do not decide whether a logic
# entry passes: print and line-number helpers, the re-exports in Common, and the
# compiler lookup.
_NOT_DECIDING = {"Common/__init__.py", "Common/Utilities.py", "Toolchain/Validators.py"}


def _relative_imports(path):
    pkg = path.parent
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.level and node.module:
            base = pkg.parents[node.level - 2] if node.level > 1 else pkg
            target = base.joinpath(*node.module.split("."))
            for candidate in (target.with_suffix(".py"), target / "__init__.py"):
                if candidate.is_file():
                    yield candidate


def test_every_module_logic_decides_with_checks_everything(script, tmp_path):
    # A new import in logic/ or its validators must either check the whole
    # corpus or be named in _NOT_DECIDING. component_ci.py's
    # hipblaslt_logic_corpus paths must list it too, so the lane runs at all.
    root = _SCRIPT.parents[1]
    package = root / "tensilelite" / "tensilelite"
    sources = sorted((package / "logic").glob("*.py")) + [
        package / "SolutionStructs" / "Validators" / "MatrixInstruction.py",
        package / "SolutionStructs" / "Validators" / "WorkGroup.py",
    ]
    imported = {p.relative_to(package).as_posix() for s in sources for p in _relative_imports(s)}
    assert "SolutionStructs/Problem.py" in imported, "the import scan found nothing"
    unchecked = sorted(
        rel
        for rel in imported - _NOT_DECIDING
        if script._changed_architectures(
            root, _changed(tmp_path, f"projects/hipblaslt/tensilelite/tensilelite/{rel}")
        )
        is not None
    )
    assert unchecked == [], f"Imported by logic/ but not checked as validators: {unchecked}"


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
