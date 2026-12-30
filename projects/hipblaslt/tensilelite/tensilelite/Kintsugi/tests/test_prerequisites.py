# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The prerequisite markers follow the skips a test can reach."""

import importlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from . import conftest, prerequisites
from .prerequisites import Sources, missing, needs

PACKAGE_ROOT = Path(__file__).resolve().parents[3]

HELPERS = """
import pytest

def shipped(path):
    if not path.is_file():
        pytest.skip(f"requires the shipped logic file {path.name}")
    return path

def generator():
    pytest.importorskip("rocisa", reason="requires the TensileLite rocisa module")

def first(): return second()
def second(): return first() or shipped(None)
"""
CONFTEST = """
import pytest

@pytest.fixture
def scorer():
    pytest.skip("set KINTSUGI_SCORER or put origami-score on PATH")

@pytest.fixture
def grid():
    from .helpers import shipped
    return shipped(None)
"""
MODULE = """
import pytest
from . import helpers
from .helpers import generator, shipped, first, second
from .helpers import shipped as logic_file

unused = pytest.mark.skip(reason="requires the shipped logic tree")

@pytest.fixture
def document():
    generator()

def test_plain(): assert True
def test_literal(): pytest.skip("requires the shipped gfx942 Equality logic")
def test_helper(): shipped(None)
def test_renamed(): logic_file(None)
def test_module_fixture(document): pass
def test_directory_fixture(scorer): pass
def test_local_import(grid): pass
def test_cycle(): first()
def test_cycle_entered_later(): second()
def test_unnamed_import(): pytest.importorskip("tensilelite.Kintsugi.space.catalog")
def test_expected(): helpers.shipped(None)
def test_shadowed(tmp_path):
    shipped = tmp_path / "logic"
    document = [shipped]
    return document
def test_other_skip(): pytest.skip("needs strace")
def test_nested():
    def inner(): shipped(None)
    return inner
"""


def item(directory, name, fixtures=(), marks=(), module="test_sample.py"):
    """What ``needs`` reads of a collected test."""
    return SimpleNamespace(
        path=directory / module,
        name=name,
        originalname=name.partition("[")[0],
        fixturenames=list(fixtures),
        iter_markers=lambda: iter(marks),
    )


@pytest.fixture
def directory(tmp_path):
    for name, text in (
        ("helpers.py", HELPERS),
        ("conftest.py", CONFTEST),
        ("test_sample.py", MODULE),
        ("test_guarded.py", 'import pytest\npytest.importorskip("rocisa")\ndef test_one(): pass\n'),
    ):
        (tmp_path / name).write_text(text)
    return tmp_path


@pytest.mark.parametrize(
    "reason, names",
    [
        ("requires TensileLite's library loader", ["generator"]),
        ("requires TensileLite", ["generator"]),
        ("requires the TensileLite Python environment", ["generator"]),
        ("requires the TensileLite rocisa module", ["generator"]),
        ("could not import 'tensilelite.Kintsugi.space.catalog': No module", ["generator"]),
        ("set KINTSUGI_SCORER or put origami-score on PATH", ["origami"]),
        ("requires an origami-score built with rank_latency's mi_known", ["origami"]),
        ("requires the native Origami scorer beside origami-score", ["origami"]),
        ("requires the origami Python package (rocm-origami)", ["rocm_origami"]),
        ("could not import 'origami': No module named 'origami'", ["rocm_origami"]),
        ("optional browser test", ["browser"]),
        ("optional browser test: set KINTSUGI_CHROMIUM", ["browser"]),
        ("KINTSUGI_CHROMIUM=1, and Playwright installed no Chromium", ["browser"]),
        ("requires the shipped logic file a.yaml", ["shipped_logic"]),
        ("requires the shipped logic tree", ["shipped_logic"]),
        ("requires Sphinx to build the reference", ["docs"]),
        ("requires the Origami source shared/origami/x.cpp", []),
        ("needs strace", []),
    ],
)
def test_a_skip_reason_names_the_missing_prerequisite(reason, names):
    assert missing(reason) == names


@pytest.mark.parametrize(
    "name, fixtures, names",
    [
        ("test_plain", (), []),
        ("test_literal", (), ["shipped_logic"]),
        ("test_helper", (), ["shipped_logic"]),
        ("test_renamed", (), ["shipped_logic"]),
        ("test_module_fixture", ("document",), ["generator"]),
        ("test_directory_fixture", ("scorer",), ["origami"]),
        ("test_local_import", ("grid",), ["shipped_logic"]),
        ("test_cycle", (), ["shipped_logic"]),
        ("test_cycle_entered_later", (), ["shipped_logic"]),
        ("test_unnamed_import", (), ["generator"]),
        ("test_nested", (), ["shipped_logic"]),
        ("test_helper[case0]", ("tmp_path", "request"), ["shipped_logic"]),
        # A call through a module, a local of the same name and another reason are not followed.
        ("test_expected", (), []),
        ("test_shadowed", ("tmp_path",), []),
        ("test_other_skip", (), []),
    ],
)
def test_a_test_needs_what_it_its_fixtures_and_their_helpers_can_skip_for(
    directory, name, fixtures, names
):
    assert needs(item(directory, name, fixtures), Sources()) == names


def test_a_cycle_of_helpers_gives_each_the_skips_of_all(directory):
    sources = Sources()
    assert needs(item(directory, "test_cycle"), sources) == ["shipped_logic"]
    assert needs(item(directory, "test_cycle_entered_later"), sources) == ["shipped_logic"]


def test_marks_and_module_level_skips_count_too(directory):
    browser = SimpleNamespace(
        name="skipif", args=(False,), kwargs={"reason": "optional browser test"}
    )
    tree = SimpleNamespace(name="skip", args=("requires the shipped logic tree",), kwargs={})
    other = SimpleNamespace(name="parametrize", args=("requires TensileLite",), kwargs={})
    marked = item(directory, "test_plain", marks=[browser, tree, other])
    assert needs(marked, Sources()) == ["browser", "shipped_logic"]
    assert needs(item(directory, "test_one", module="test_guarded.py"), Sources()) == ["generator"]


def test_only_the_tests_of_the_directory_are_marked(directory):
    added = []
    here = item(directory, "test_helper")
    here.add_marker = added.append
    elsewhere = item(directory / "nested", "test_helper")
    elsewhere.add_marker = added.append
    prerequisites.mark([here, elsewhere], directory)
    assert added == ["shipped_logic"]


def test_a_case_that_needs_less_is_spared_the_marker(directory):
    added = []
    cases = [item(directory, f"test_helper[{case}]") for case in ("fixture", "shipped")]
    for case in cases:
        case.add_marker = lambda name, case=case: added.append((case.name, name))
    prerequisites.mark(
        cases, directory, {"test_sample.py::test_helper[fixture]": {"shipped_logic"}}
    )
    assert added == [("test_helper[shipped]", "shipped_logic")]


def test_each_marker_is_declared_once_beside_the_configured_ones():
    lines = ["gpu: Tests requiring GPU hardware"]
    config = SimpleNamespace(
        getini=lambda name: lines, addinivalue_line=lambda name, line: lines.append(line)
    )
    prerequisites.register(config)
    prerequisites.register(config)
    assert [line.split(":")[0] for line in lines] == [
        "gpu",
        *(name for name in prerequisites.MARKERS if name != "gpu"),
    ]


@pytest.mark.parametrize("declared", ["gpu(*archs)", "gpu (*archs)", "gpu "])
def test_a_configured_marker_is_declared_once_with_arguments_or_spaces(declared):
    """pytest reads a marker's name up to its arguments and without the space around it."""
    lines = [f"{declared}: Tests requiring GPU hardware, optionally one of archs"]
    config = SimpleNamespace(
        getini=lambda name: lines, addinivalue_line=lambda name, line: lines.append(line)
    )
    prerequisites.register(config)
    assert [line.split(":")[0] for line in lines] == [
        declared,
        *(name for name in prerequisites.MARKERS if name != "gpu"),
    ]


def test_this_run_declares_each_prerequisite_marker_once(pytestconfig):
    # pytest reads a marker's name up to its arguments.
    names = [line.split(":")[0].split("(")[0].strip() for line in pytestconfig.getini("markers")]
    assert {name: names.count(name) for name in prerequisites.MARKERS} == dict.fromkeys(
        prerequisites.MARKERS, 1
    )


def report(reason, **fields):
    return SimpleNamespace(
        skipped=True, outcome="skipped", longrepr=("test_x.py", 3, f"Skipped: {reason}"), **fields
    )


def test_no_skip_fails_a_test_that_skips_for_a_prerequisite(monkeypatch):
    monkeypatch.delenv(prerequisites.NO_SKIP, raising=False)
    skipped = report("requires the shipped logic tree")
    prerequisites.require(skipped)
    assert skipped.outcome == "skipped"

    monkeypatch.setenv(prerequisites.NO_SKIP, "1")
    prerequisites.require(skipped)
    assert skipped.outcome == "failed"
    assert "requires the shipped logic tree" in skipped.longrepr
    assert "shipped_logic" in skipped.longrepr

    unrelated, expected = report("needs strace"), report("requires TensileLite", wasxfail="")
    passed = SimpleNamespace(skipped=False, outcome="passed", longrepr=None)
    for other in (unrelated, expected, passed):
        before = other.outcome
        prerequisites.require(other)
        assert other.outcome == before

    monkeypatch.setenv(prerequisites.NO_SKIP, "all")
    for other in (unrelated, expected, passed):
        prerequisites.require(other)
    assert unrelated.outcome == "failed" and "needs strace" in unrelated.longrepr
    assert expected.outcome == "skipped" and passed.outcome == "passed"


@pytest.fixture
def only(monkeypatch, tmp_path):
    """Make ``tmp_path`` the only place a rocisa can be imported from."""
    for name in [name for name in sys.modules if name.split(".")[0] == "rocisa"]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "path", [str(tmp_path)])
    importlib.invalidate_caches()
    yield tmp_path
    for name in [name for name in sys.modules if name.split(".")[0] == "rocisa"]:
        del sys.modules[name]


def test_rocisa_sources_are_an_absent_rocisa_until_the_run_ends(only):
    cleanups = []
    config = SimpleNamespace(add_cleanup=cleanups.append)
    (only / "rocisa").mkdir()
    assert importlib.import_module("rocisa").__spec__.origin is None  # an empty namespace
    del sys.modules["rocisa"]
    assert not prerequisites.generator_available()
    prerequisites.hide_unbuilt_rocisa(config)
    with pytest.raises(ModuleNotFoundError) as error:
        importlib.import_module("rocisa")
    assert error.value.name == "rocisa"
    prerequisites.hide_unbuilt_rocisa(config)  # once hidden there is nothing more to hide
    assert len(cleanups) == 1
    cleanups.pop()()
    assert "rocisa" not in sys.modules
    assert importlib.import_module("rocisa").__spec__.origin is None


def test_a_missing_rocisa_is_left_alone(only):
    cleanups = []
    prerequisites.hide_unbuilt_rocisa(SimpleNamespace(add_cleanup=cleanups.append))
    assert not cleanups and "rocisa" not in sys.modules
    assert not prerequisites.generator_available()


@pytest.mark.parametrize("text", ["rocIsa = object\n", 'raise ImportError("incompatible")\n'])
def test_a_built_rocisa_is_present_even_when_it_fails_to_import(only, text):
    cleanups = []
    (only / "rocisa").mkdir()
    (only / "rocisa" / "__init__.py").write_text(text)
    importlib.invalidate_caches()
    prerequisites.hide_unbuilt_rocisa(SimpleNamespace(add_cleanup=cleanups.append))
    assert not cleanups and "rocisa" not in sys.modules
    assert prerequisites.generator_available()
    conftest.requires_generator()  # no skip, so the import that needs rocisa reports the failure


def test_without_the_generator_its_modules_and_fixtures_skip(monkeypatch):
    monkeypatch.setattr(prerequisites, "generator_available", lambda: False)
    with pytest.raises(pytest.skip.Exception, match="requires the TensileLite rocisa module"):
        conftest.requires_generator()


def test_the_generator_modules_are_those_that_do_not_import_without_rocisa():
    script = (
        "import importlib, json, sys\n"
        "sys.modules['rocisa'] = None\n"
        "failed = []\n"
        "for name in json.loads(sys.argv[1]):\n"
        "    try:\n"
        "        importlib.import_module('tensilelite.Kintsugi.tests.' + name)\n"
        "    except ImportError:\n"
        "        failed.append(name)\n"
        "print(json.dumps(failed))\n"
    )
    names = sorted(path.stem for path in Path(__file__).parent.glob("test_*.py"))
    done = subprocess.run(
        [sys.executable, "-B", "-c", script, json.dumps(names)],
        cwd=PACKAGE_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout.splitlines()[-1]) == sorted(conftest.GENERATOR)


# Real runs of this directory ----------------------------------------------------------------

GENERATOR_MODULE = "tensilelite/Kintsugi/tests/test_legality.py"
PLAIN_TEST = (
    "tensilelite/Kintsugi/tests/test_prerequisites.py"
    "::test_each_marker_is_declared_once_beside_the_configured_ones"
)
COUNT = re.compile(r"(\d+) (passed|skipped|deselected|failed|errors?)")


def run_pytest(plugins, *arguments, cwd=PACKAGE_ROOT, **variables):
    """Run pytest from ``cwd`` in a fresh process; return its exit code, counts and text.

    ``plugins`` is a directory put first on the import path. A module there can stand in for
    rocisa, or be loaded with ``-p``.
    """
    environment = {
        name: value
        for name, value in os.environ.items()
        if name not in ("PYTEST_ADDOPTS", prerequisites.NO_SKIP, prerequisites.REQUIRE)
    }
    path = [str(plugins), environment.get("PYTHONPATH", "")]
    environment.update(variables, PYTHONPATH=os.pathsep.join(filter(None, path)))
    done = subprocess.run(
        [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", *arguments],
        cwd=cwd,
        env=environment,
        capture_output=True,
        text=True,
        timeout=300,
    )
    text = done.stdout + done.stderr
    summary = text.strip().splitlines()[-1] if text.strip() else ""
    counts = {word.rstrip("s"): int(number) for number, word in COUNT.findall(summary)}
    return done.returncode, counts, text


@pytest.fixture
def no_rocisa(tmp_path):
    """A plugin directory whose ``-p no_rocisa`` makes rocisa absent in the run."""
    (tmp_path / "no_rocisa.py").write_text("import sys\nsys.modules['rocisa'] = None\n")
    return tmp_path


def test_without_rocisa_a_generator_module_is_one_test_that_markers_select(no_rocisa):
    targets = ("-p", "no_rocisa", GENERATOR_MODULE, PLAIN_TEST)
    code, counts, text = run_pytest(no_rocisa, "-rs", *targets)
    assert (code, counts) == (0, {"passed": 1, "skipped": 1}), text
    assert "test_legality.py: requires the TensileLite rocisa module" in text

    code, counts, text = run_pytest(no_rocisa, "-m", "not generator", *targets)
    assert (code, counts) == (0, {"passed": 1, "deselected": 1}), text


def test_no_skip_fails_a_run_that_selects_a_generator_module_without_rocisa(no_rocisa):
    targets = ("-p", "no_rocisa", GENERATOR_MODULE, PLAIN_TEST)
    code, counts, text = run_pytest(no_rocisa, *targets, **{prerequisites.NO_SKIP: "1"})
    assert code == 1 and counts == {"passed": 1, "error": 1}, text
    assert f"{prerequisites.NO_SKIP} is set: provide generator" in text

    selected = ("-m", "not generator", *targets)
    code, counts, text = run_pytest(no_rocisa, *selected, **{prerequisites.NO_SKIP: "1"})
    assert (code, counts) == (0, {"passed": 1, "deselected": 1}), text


def test_strict_run_reports_an_unrecognized_skip_in_a_required_group(tmp_path):
    (tmp_path / "optional.py").write_text(
        "import pytest\n"
        "def pytest_collection_modifyitems(items):\n"
        "    items[0].add_marker(pytest.mark.slow)\n"
        "    items[0].add_marker(pytest.mark.skip(reason='missing optional tool'))\n"
    )
    policy = {prerequisites.REQUIRE: "slow", prerequisites.NO_SKIP: "all"}
    code, counts, text = run_pytest(
        tmp_path, "--strict-markers", "-p", "optional", PLAIN_TEST, **policy
    )
    assert code == 1 and counts == {"error": 1}, text
    assert "missing optional tool" in text and f"{prerequisites.NO_SKIP}=all" in text

    code, _, text = run_pytest(tmp_path, PLAIN_TEST, **{prerequisites.NO_SKIP: "al"})
    assert code == pytest.ExitCode.USAGE_ERROR and f"{prerequisites.NO_SKIP} expects" in text


def test_a_required_marker_must_survive_the_selection(no_rocisa):
    targets = ("-p", "no_rocisa", GENERATOR_MODULE, PLAIN_TEST)
    required = {prerequisites.REQUIRE: "generator"}
    code, counts, text = run_pytest(no_rocisa, *targets, **required)
    assert (code, counts) == (0, {"passed": 1, "skipped": 1}), text

    code, _, text = run_pytest(no_rocisa, "-m", "not generator", *targets, **required)
    assert code == pytest.ExitCode.USAGE_ERROR, text
    assert f"{prerequisites.REQUIRE}: no selected test carries generator" in text

    code, _, text = run_pytest(no_rocisa, *targets, **{prerequisites.REQUIRE: "generators"})
    assert code == pytest.ExitCode.USAGE_ERROR, text
    assert "names no prerequisite marker: generators" in text


def test_a_rocisa_that_fails_to_import_is_an_error_not_a_skip(tmp_path):
    (tmp_path / "rocisa").mkdir()
    (tmp_path / "rocisa" / "__init__.py").write_text('raise ImportError("incompatible binary")\n')
    code, counts, text = run_pytest(tmp_path, "-rs", GENERATOR_MODULE, PLAIN_TEST)
    assert code == pytest.ExitCode.INTERRUPTED and counts == {"error": 1}, text
    assert "incompatible binary" in text and "SKIPPED" not in text
