# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""This suite's tests carry the markers of what they need beyond Python."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from tensilelite.Kintsugi.tests import prerequisites
from tensilelite.Kintsugi.tests.test_prerequisites import run_pytest

from . import conftest
from .advisor_cases import FILES, SHIPPED

TESTS = Path(__file__).parent
UTILITIES = TESTS.parents[1]
GENERATOR = UTILITIES.parent / "tensilelite"
USAGE_ERRORS = "test_space_config.py::test_unclear_requests_are_usage_errors"
WHOLE_MODULE = "kintsugi/tests/test_real_logic.py"  # skips as a whole without rocisa
# A plugin that writes the prerequisite markers of every collected test, by "file::test".
DUMP = f"""
import json, os
NAMES = {set(prerequisites.MARKERS)!r}
def pytest_collection_finish(session):
    marks = {{
        f"{{item.path.name}}::{{item.name}}": sorted({{m.name for m in item.iter_markers()}} & NAMES)
        for item in session.items
    }}
    with open(os.environ["MARKS_FILE"], "w") as out:
        json.dump(marks, out)
"""
# A plugin that is imported before any conftest and reports, once the other plugins are
# configured, which environment variables differ from those at its import, and whether this
# suite's conftest was among them. (pytest_configure is a historic hook and takes no wrapper.)
ENVIRONMENT = """
import json, os
START = dict(os.environ)
import pytest
@pytest.hookimpl(trylast=True)
def pytest_configure(config):
    now = dict(os.environ)
    conftest = os.path.realpath(os.environ["CONFTEST_FILE"])
    found = {
        "changed": sorted(name for name in set(START) | set(now) if START.get(name) != now.get(name)),
        "conftest": any(
            os.path.realpath(getattr(plugin, "__file__", None) or "") == conftest
            for plugin in config.pluginmanager.get_plugins()
        ),
        "markers": sorted(
            line.split(":")[0].split("(")[0].strip() for line in config.getini("markers")
        ),
    }
    with open(os.environ["ENVIRONMENT_FILE"], "w") as out:
        json.dump(found, out)
"""
# A plugin whose configuration sets a variable, to show that the report above sees one.
SETS = "import os\ndef pytest_configure(config):\n    os.environ['CONFIGURATION_PROBE'] = '1'\n"


def collected(module, name, fixtures=()):
    """What the marker derivation reads of a test of this directory."""
    return SimpleNamespace(
        path=TESTS / module,
        name=name,
        originalname=name,
        fixturenames=list(fixtures),
        iter_markers=lambda: iter(()),
    )


@pytest.fixture(scope="module")
def plugins(tmp_path_factory):
    """A directory of plugins for real runs, among them ``no_rocisa`` and ``dump_marks``."""
    directory = tmp_path_factory.mktemp("plugins")
    (directory / "no_rocisa.py").write_text("import sys\nsys.modules['rocisa'] = None\n")
    (directory / "dump_marks.py").write_text(DUMP)
    (directory / "environment_probe.py").write_text(ENVIRONMENT)
    (directory / "sets_a_variable.py").write_text(SETS)
    return directory


@pytest.fixture(scope="module")
def marks(plugins):
    """The markers pytest's own collection gives the tests of the files the tables name."""
    files = {test.partition("::")[0] for _, test in conftest.UNGATED}
    files |= {"test_space_config.py", "test_graph.py", "test_real_logic.py"}
    files |= {"test_advisor.py", "test_always_on.py"}
    out = plugins / "marks.json"
    targets = [f"kintsugi/tests/{name}" for name in sorted(files)]
    code, _, text = run_pytest(
        plugins, "--collect-only", "-p", "dump_marks", *targets, cwd=UTILITIES, MARKS_FILE=str(out)
    )
    assert code == 0, text
    return json.loads(out.read_text())


def test_the_markers_are_declared(pytestconfig):
    declared = {line.split(":")[0].split("(")[0].strip() for line in pytestconfig.getini("markers")}
    assert set(prerequisites.MARKERS) <= declared


@pytest.mark.parametrize(
    "module, name, fixtures, names",
    [
        # A skip in the test, and one in a module with its own import guard and a fixture.
        (
            "test_graph.py",
            "test_shipped_logic_agrees_with_decoded_solution_names",
            (),
            ["shipped_logic"],
        ),
        (
            "test_real_logic.py",
            "test_gfx1201_list_layout_patches_by_line",
            ("prerequisites", "tmp_path"),
            ["generator", "origami", "shipped_logic"],
        ),
        # A name that no file defines reaches no skip, in a module that holds skips.
        ("test_graph.py", "test_no_such_test", (), []),
    ],
)
def test_real_tests_need_what_their_skips_say(module, name, fixtures, names):
    found = prerequisites.needs(collected(module, name, fixtures), prerequisites.Sources())
    assert found == names


@pytest.mark.parametrize("entry", conftest.UNGATED, ids=lambda entry: entry[1].partition("::")[2])
@pytest.mark.parametrize("lacking", [False, True])
def test_the_hook_marks_an_ungated_test_and_nothing_else(monkeypatch, entry, lacking):
    marker, test = entry
    reason = f"no {marker} here"
    monkeypatch.setattr(conftest, "absent", lambda: {marker: reason} if lacking else {})
    module, _, name = test.partition("::")
    ungated = collected(module, name)
    others = [
        collected(module, "test_no_such_test"),  # another test of the module
        collected(module, f"{name}_and_more"),  # a longer name
        collected(f"nested/{module}", name),  # the same file and test name in another directory
    ]
    added = {id(item): [] for item in (ungated, *others)}
    for item in (ungated, *others):
        item.add_marker = added[id(item)].append
    conftest.pytest_collection_modifyitems([*others, ungated])
    sources = prerequisites.Sources()
    # The ungated test takes what its own skips give it, then the table's marker, and a skip
    # mark only without the prerequisite.
    own = prerequisites.needs(collected(module, name), sources)
    assert marker not in own  # else the test is not ungated
    found = [getattr(mark, "name", mark) for mark in added[id(ungated)]]
    assert found == ([*own, marker, "skip"] if lacking else [*own, marker])
    if lacking:
        assert added[id(ungated)][-1].kwargs == {"reason": reason}
    # Every other test takes its own markers and nothing of the table's. A test of another
    # directory takes none.
    for other in others[:2]:
        assert added[id(other)] == prerequisites.needs(other, sources)
        assert marker not in added[id(other)]
    assert added[id(others[2])] == []


def test_each_ungated_test_is_collected_with_its_marker(marks):
    for marker, test in conftest.UNGATED:
        cases = [name for name in marks if name == test or name.startswith(f"{test}[")]
        assert cases, test
        assert all(marker in marks[name] for name in cases), test
        module = test.partition("::")[0]
        others = [found for name, found in marks.items() if name.startswith(f"{module}::")]
        assert any(marker not in found for found in others), module


def test_one_usage_error_case_needs_the_generator(marks):
    cases = {name: found for name, found in marks.items() if name.startswith(f"{USAGE_ERRORS}[")}
    needing = [name for name, found in cases.items() if "generator" in found]
    assert len(cases) > 1 and len(needing) == 1 and needing[0].endswith("-no 9]"), cases


def test_the_generator_case_of_the_usage_errors_runs_or_skips_alone(plugins, marks):
    cases = [name for name in marks if name.startswith(f"{USAGE_ERRORS}[")]
    target = f"kintsugi/tests/{USAGE_ERRORS}"
    code, counts, text = run_pytest(plugins, "-rs", "-p", "no_rocisa", target, cwd=UTILITIES)
    assert (code, counts) == (0, {"passed": len(cases) - 1, "skipped": 1}), text
    assert "requires TensileLite's library loader" in text
    if prerequisites.generator_available():  # with the generator no case skips
        code, counts, text = run_pytest(plugins, target, cwd=UTILITIES)
        assert (code, counts) == (0, {"passed": len(cases)}), text


CORPUS = "test_advisor.py::test_the_scan_the_exact_match_and_the_cache_need_no_generator"
SETTINGS = "test_always_on.py::test_mcp_build_passes_server_and_call_settings_to_the_driver"


def test_two_tests_run_without_the_generator_and_the_scorer(plugins, marks, tmp_path):
    # Neither is in the table of ungated tests. The first needs the shipped files its fixture
    # copies, and only the live case of the second needs the scorer. Each says so itself.
    assert not any(test in (CORPUS, SETTINGS) for _, test in conftest.UNGATED)
    assert marks[CORPUS] == ["shipped_logic"]  # its fixture copies shipped files
    cases = {name: found for name, found in marks.items() if name.startswith(f"{SETTINGS}[")}
    assert sorted(cases.values()) == [[], ["origami"]] and cases[f"{SETTINGS}[live]"] == ["origami"]

    lacking = {"KINTSUGI_SCORER": str(tmp_path / "missing"), "cwd": UTILITIES}
    corpus = ("-p", "no_rocisa", f"kintsugi/tests/{CORPUS}")
    code, counts, text = run_pytest(plugins, "-rs", *corpus, **lacking)
    shipped = all((SHIPPED / name).is_file() for name in FILES)  # what its fixture copies
    assert (code, counts) == (0, {"passed" if shipped else "skipped": 1}), text
    assert shipped or "requires the shipped logic file" in text

    settings = ("-p", "no_rocisa", f"kintsugi/tests/{SETTINGS}")
    code, counts, text = run_pytest(plugins, "-rs", *settings, **lacking)
    assert (code, counts) == (0, {"passed": 1, "skipped": 1}), text
    assert "set KINTSUGI_SCORER or put origami-score on PATH" in text
    strict = {**lacking, prerequisites.NO_SKIP: "1"}
    code, counts, text = run_pytest(plugins, *settings, **strict)
    assert code == 1 and counts == {"passed": 1, "error": 1}, text
    code, counts, text = run_pytest(plugins, "-m", "not origami", *settings, **strict)
    assert (code, counts) == (0, {"passed": 1, "deselected": 1}), text


def test_the_first_configuration_changes_no_environment(plugins):
    # A fresh interpreter, from before this suite's conftest is imported to after every
    # plugin is configured. Its environment holds only what it needs to start, so a variable
    # this run's own configuration had set would not be there already.
    out = plugins / "environment.json"
    target = f"kintsugi/tests/test_prerequisites.py::{test_the_markers_are_declared.__name__}"
    environment = {
        name: os.environ[name]
        for name in ("PATH", "HOME", "LD_LIBRARY_PATH", "KINTSUGI_ROCISA")
        if name in os.environ
    }
    environment.update(
        PYTHONPATH=os.pathsep.join([str(plugins), os.environ.get("PYTHONPATH", "")]),
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        ENVIRONMENT_FILE=str(out),
        CONFTEST_FILE=str(TESTS / "conftest.py"),
        CONFIGURATION_PROBE="0",
    )

    def configured(*plugin):
        command = [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider"]
        command += ["--collect-only", "-p", "environment_probe", *plugin, target]
        done = subprocess.run(  # nosec B603: this interpreter, fixed arguments
            command, cwd=UTILITIES, env=environment, capture_output=True, text=True, timeout=300
        )
        assert done.returncode == 0, done.stdout + done.stderr
        return json.loads(out.read_text())

    found = configured()
    assert found["conftest"] and set(prerequisites.MARKERS) <= set(found["markers"]), found
    assert found["changed"] == []
    # the same report sees a variable that a configuration hook sets
    assert configured("-p", "sets_a_variable")["changed"] == ["CONFIGURATION_PROBE"]


def test_skips_in_a_test_and_at_the_top_of_a_module_give_their_markers(marks):
    logic = "test_graph.py::test_shipped_logic_agrees_with_decoded_solution_names"
    assert marks[logic] == ["shipped_logic"]
    # a test that skips without the shipped file carries the marker a strict run fails it by
    edits = "test_advisor.py::test_the_real_graph_proposes_runtime_edits_of_an_exact_row"
    assert marks[edits] == ["generator", "origami", "shipped_logic"]
    whole = marks.get("test_real_logic.py::import")
    if whole is None:  # the module imported, so its guard, its fixture and the test's skip count
        listed = "test_real_logic.py::test_gfx1201_list_layout_patches_by_line"
        assert marks[listed] == ["generator", "origami", "shipped_logic"]
    else:
        assert whole == ["generator"]


def test_without_their_prerequisite_the_ungated_tests_skip(plugins, tmp_path):
    targets = [f"kintsugi/tests/{test}" for _, test in conftest.UNGATED]
    lacking = {"KINTSUGI_SCORER": str(tmp_path / "missing"), "cwd": UTILITIES}
    code, counts, text = run_pytest(plugins, "-rs", "-p", "no_rocisa", *targets, **lacking)
    assert (code, counts) == (0, {"skipped": len(targets)}), text
    assert "requires the TensileLite rocisa module" in text
    # The table names the generator alone, so its reason is the only one to find.
    assert {marker for marker, _ in conftest.UNGATED} == {"generator"}

    strict = {**lacking, prerequisites.NO_SKIP: "1"}
    code, counts, text = run_pytest(plugins, "-p", "no_rocisa", *targets, **strict)
    assert code == 1 and counts == {"error": len(targets)}, text


def test_a_module_skipped_as_a_whole_is_one_test_that_markers_select(plugins):
    plain = f"kintsugi/tests/test_prerequisites.py::{test_the_markers_are_declared.__name__}"
    targets = ("-p", "no_rocisa", WHOLE_MODULE, plain)
    code, counts, text = run_pytest(plugins, "-rs", *targets, cwd=UTILITIES)
    assert (code, counts) == (0, {"passed": 1, "skipped": 1}), text
    assert "test_real_logic.py: requires the TensileLite" in text

    strict = {prerequisites.NO_SKIP: "1", "cwd": UTILITIES}
    code, counts, text = run_pytest(plugins, *targets, **strict)
    assert code == 1 and counts == {"passed": 1, "error": 1}, text

    code, counts, text = run_pytest(plugins, "-m", "not generator", *targets, **strict)
    assert (code, counts) == (0, {"passed": 1, "deselected": 1}), text

    required = {**strict, prerequisites.REQUIRE: "generator"}
    code, _, text = run_pytest(plugins, "-m", "not generator", *targets, **required)
    assert code == pytest.ExitCode.USAGE_ERROR, text
    assert "no selected test carries generator" in text


def test_rocisa_imports_again_after_the_run_ends():
    script = (
        "import sys, pytest\n"
        "code = pytest.main(['-q', '-p', 'no:cacheprovider', sys.argv[1]])\n"
        "print('blocked' if sys.modules.get('rocisa', ...) is None else 'free', int(code))\n"
    )
    target = f"kintsugi/tests/test_prerequisites.py::{test_the_markers_are_declared.__name__}"
    # With the two trees alone, rocisa is the sources of the checkout, unless it is installed.
    environment = dict(os.environ, PYTHONPATH=os.pathsep.join([str(UTILITIES), str(GENERATOR)]))
    # This single marker check has its own selection, independent of the outer CI job.
    for name in ("PYTEST_ADDOPTS", prerequisites.REQUIRE, prerequisites.NO_SKIP):
        environment.pop(name, None)
    done = subprocess.run(
        [sys.executable, "-B", "-c", script, target],
        cwd=UTILITIES,
        env=environment,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert done.stdout.strip().splitlines()[-1] == "free 0", done.stdout + done.stderr


def test_absent_names_the_prerequisites_this_run_lacks(monkeypatch, tmp_path):
    scorer = tmp_path / "origami-score"
    scorer.write_text("#!/bin/sh\n")
    scorer.chmod(0o755)
    monkeypatch.setattr(prerequisites, "generator_available", lambda: True)
    monkeypatch.setenv("KINTSUGI_SCORER", str(scorer))
    assert conftest.absent() == {}
    monkeypatch.setattr(prerequisites, "generator_available", lambda: False)
    monkeypatch.setenv("KINTSUGI_SCORER", str(tmp_path / "missing"))
    assert set(conftest.absent()) == {"generator", "origami"}
    assert all(
        prerequisites.missing(reason) == [name] for name, reason in conftest.absent().items()
    )
