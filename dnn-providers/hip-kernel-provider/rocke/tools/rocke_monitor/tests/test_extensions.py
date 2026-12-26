# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""rkmon_lib/extensions.py, the core's extension points, and the rule that the core never imports an optional
feature: each function and constant of its contract; no core file (a Python entry point with no extension included,
the loader exempt) imports a plug-in or names its module or folder; the test runs' plug-in fills the `rk` command and
job kind points, and loading it imports nothing more of the feature; the monitor's command runs with the feature's code
taken out; and a plug-in that fails to load is named on stderr while rk runs.
"""

import ast
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rkmon_lib import extensions, jobs  # noqa: E402

FEATURES = extensions.load()
FEATURE_FOLDER = ROOT / "rkmon_lib" / "testruns"
LOADER = ROOT / "rkmon_lib" / "extensions.py"


def _module_of(path: pathlib.Path) -> str:
    rel = path.relative_to(ROOT).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def feature_imports(path: pathlib.Path, text: str | None = None) -> list[str]:
    """The imports of a plug-in in the Python file PATH (or TEXT, read as if it sat at PATH), each as `line: module`:
    `import`, `from ... import` (a relative one resolved against the file's package) and importlib.import_module or
    __import__ with a literal name."""
    if text is None:
        text = path.read_text(encoding="utf-8")
    tree = ast.parse(text, str(path))
    package = _module_of(path)
    if path.name != "__init__.py":
        package = package.rpartition(".")[0]
    found = []

    def hit(name: str) -> bool:
        return any(
            name == f"rkmon_lib.{f}" or name.startswith(f"rkmon_lib.{f}.")
            for f in FEATURES
        )

    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                up = package.split(".")[: len(package.split(".")) - (node.level - 1)]
                base = ".".join(up + ([base] if base else []))
            names = [base] + [f"{base}.{a.name}" for a in node.names]
        elif (
            isinstance(node, ast.Call)
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
            and (
                (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr == "import_module"
                )
                or (isinstance(node.func, ast.Name) and node.func.id == "__import__")
            )
        ):
            names = [node.args[0].value]
        found += [f"{node.lineno}: {n}" for n in names if hit(n)]
    return found


def feature_strings(path: pathlib.Path, text: str | None = None) -> list[str]:
    """The lines of the file PATH (or TEXT) that name a plug-in's module or folder, each as `line: text`: the plug-in's
    name after `.` or `/` and ending a word (rkmon_lib.NAME, rkmon_lib/NAME, a relative `.NAME`) or alone in quotes (a
    fromlist entry, a name pieced together), for each plug-in `extensions.load()` finds.
    """
    if text is None:
        text = path.read_text(encoding="utf-8")
    names = "|".join(re.escape(f) for f in FEATURES)
    pattern = re.compile(rf"[./](?:{names})\b|'(?:{names})'|\"(?:{names})\"")
    return [
        f"{n}: {line.strip()}"
        for n, line in enumerate(text.splitlines(), 1)
        if pattern.search(line)
    ]


def runs_python(path: pathlib.Path) -> bool:
    """Whether the file PATH's first line starts it with python (`#!` naming python)."""
    first = path.read_bytes()[:200].split(b"\n")[0]
    return first.startswith(b"#!") and b"python" in first


def core_files() -> list[pathlib.Path]:
    """Every Python file of the package, a `.py` one or one with no extension whose first line runs python, outside
    the tests, hidden folders, each plug-in's folder and the loader rkmon_lib/extensions.py.
    """
    folders = [ROOT / "rkmon_lib" / f for f in FEATURES]
    out = []
    for path in sorted(ROOT.rglob("*")):
        rel = path.relative_to(ROOT)
        if rel.parts[0] == "tests" or "__pycache__" in rel.parts:
            continue
        if any(p.startswith(".") for p in rel.parts) or not path.is_file():
            continue
        if path == LOADER or any(path.is_relative_to(f) for f in folders):
            continue
        if path.suffix == ".py" or (not path.suffix and runs_python(path)):
            out.append(path)
    return out


class TestNoCoreImport(unittest.TestCase):
    def test_the_core_files(self):
        self.assertIn("testruns", FEATURES)
        files = core_files()
        for path in ("rkmon.py", "rkmon_lib/jobs.py", "docker/rkmon"):
            self.assertIn(ROOT / path, files)
        for path in ("rkmon_lib/extensions.py", "rkmon_lib/testruns/plugin.py"):
            self.assertNotIn(ROOT / path, files)

    def test_no_core_module_imports_the_feature(self):
        found = {
            str(p.relative_to(ROOT)): feature_imports(p)
            for p in core_files()
            if feature_imports(p)
        }
        self.assertEqual(found, {})

    def test_no_core_file_names_a_plugins_module_or_folder(self):
        found = {
            str(p.relative_to(ROOT)): feature_strings(p)
            for p in core_files()
            if feature_strings(p)
        }
        self.assertEqual(found, {})

    def test_the_text_scan_finds_each_way_to_name_the_feature(self):
        """The text scan sees the forms the import check cannot: a relative name, a fromlist, a name pieced together,
        runpy, a path in a table; and passes names that merely start like the feature.
        """
        where = ROOT / "rkmon_lib" / "probe.py"
        for text, want in (
            (
                "importlib.import_module('.testruns.plugin', package='rkmon_lib')\n",
                True,
            ),
            ("__import__('rkmon_lib', fromlist=['testruns'])\n", True),
            ("name = 'rkmon_lib.' + 'testruns'\n", True),
            ('name = "rkmon_lib" + ".testruns"\n', True),
            ("runpy.run_module('rkmon_lib.testruns.commands')\n", True),
            ("TABLE = {'hooks': 'rkmon_lib/testruns/hooks.json'}\n", True),
            ("from rkmon_lib.testruns import runs\n", True),
            ("HOOKS = 'tools/testruns_hooks'\nsettings['testruns_plan']\n", False),
            ("testruns = 1\nfrom . import jobs\n", False),
        ):
            self.assertEqual(bool(feature_strings(where, text)), want, text)

    def test_the_check_finds_each_form_of_import(self):
        """The scan above would see the feature imported each way a core module could."""
        where = ROOT / "rkmon_lib" / "probe.py"
        for text, want in (
            ("import rkmon_lib.testruns.runs\n", True),
            ("from rkmon_lib.testruns import runs\n", True),
            ("from rkmon_lib import testruns\n", True),
            ("from . import testruns\n", True),
            ("from .testruns.backends import local\n", True),
            (
                "import importlib\nimportlib.import_module('rkmon_lib.testruns.plugin')\n",
                True,
            ),
            ("from . import jobs, gpu\nimport rkmon_lib.gpu\n", False),
        ):
            self.assertEqual(bool(feature_imports(where, text)), want, text)


PROBE = extensions.Command("  probe  a made-up command", None, None)


class TestRegistry(unittest.TestCase):
    def tearDown(self):
        extensions.remove("commands", "probe")

    def test_every_point_names_its_owner(self):
        self.assertEqual(
            sorted(extensions.POINTS),
            sorted(
                [
                    "gates",
                    "rows",
                    "cards",
                    "needs_you",
                    "tick_steps",
                    "commands",
                    "retention",
                    "routes",
                    "write_commands",
                    "job_kinds",
                    "sources",
                ]
            ),
        )
        self.assertTrue(all(extensions.POINTS.values()))

    def test_add_entries_and_remove(self):
        extensions.add("commands", "probe", PROBE)
        self.assertIs(extensions.entries("commands")["probe"], PROBE)
        with self.assertRaisesRegex(ValueError, "already has 'probe'"):
            extensions.add("commands", "probe", PROBE)
        extensions.remove("commands", "probe")
        extensions.remove("commands", "probe")
        self.assertNotIn("probe", extensions.entries("commands"))

    def test_each_point_with_its_reader_has_its_entry_type(self):
        self.assertEqual(
            extensions.TYPES,
            {
                "commands": extensions.Command,
                "job_kinds": extensions.JobKind,
                "sources": extensions.Source,
            },
        )
        self.assertLessEqual(set(extensions.TYPES), set(extensions.POINTS))
        for point in sorted(set(extensions.POINTS) - set(extensions.TYPES)):
            with self.subTest(point):
                with self.assertRaisesRegex(
                    ValueError, f"the extension point {point} has no reader yet"
                ):
                    extensions.add(point, "probe", PROBE)
                self.assertEqual(extensions.entries(point), {})
        for point, wrong in (
            ("commands", "a command"),
            ("job_kinds", PROBE),
            ("sources", extensions.JobKind(pr_code=False)),
        ):
            with self.subTest(point):
                with self.assertRaisesRegex(
                    ValueError, f"an entry of the extension point {point} is a "
                ):
                    extensions.add(point, "probe", wrong)
                self.assertNotIn("probe", extensions.entries(point))

    def test_an_unknown_point_is_refused(self):
        for call in (
            lambda: extensions.add("nowhere", "x", 1),
            lambda: extensions.entries("nowhere"),
            lambda: extensions.remove("nowhere", "x"),
        ):
            with self.assertRaisesRegex(ValueError, "'nowhere' is no extension point"):
                call()

    def test_entries_is_a_copy(self):
        extensions.entries("commands")["probe"] = PROBE
        self.assertNotIn("probe", extensions.entries("commands"))

    def test_load_finds_each_plugin_once(self):
        self.assertEqual(extensions.PLUGIN_MODULE, "plugin")
        self.assertIn("testruns", extensions.load())
        self.assertEqual(extensions.load(), extensions.load())

    def test_help_text(self):
        text = extensions.help_text()
        self.assertTrue(text.startswith("\nTest runs ("))
        self.assertIn("\n  tests repro RUN-ID TEST", text)
        self.assertTrue(text.endswith("\n"))


class TestTestRunsPlugin(unittest.TestCase):
    def test_the_command_and_the_job_kind(self):
        from rkmon_lib.testruns import plugin
        from rkmon_lib.testruns.backends import local

        command = extensions.entries("commands")[plugin.COMMAND]
        self.assertEqual(command.help, plugin.HELP)
        self.assertIs(command.run, plugin.run)
        self.assertEqual(
            extensions.entries("job_kinds")[local.JOB_KIND],
            extensions.JobKind(pr_code=True),
        )
        self.assertTrue(jobs.pr_code(local.JOB_KIND))
        self.assertTrue(jobs.pr_code("checks"))
        self.assertFalse(jobs.pr_code("worker"))

    def test_rk_help_carries_the_command(self):
        import rkmon

        self.assertIn("\n  tests plan --context review|nightly|weekly", rkmon.__doc__)

    def test_loading_imports_nothing_more_of_the_feature(self):
        """Loading the plug-ins, and starting rk, imports the plug-in module alone of the feature."""
        probe = (
            "import json, sys; sys.path.insert(0, sys.argv[1]); {how}; "
            "print(json.dumps(sorted(m for m in sys.modules if m.startswith('rkmon_lib.testruns'))))"
        )
        for how in (
            "from rkmon_lib import extensions; extensions.load()",
            "import rkmon",
        ):
            with self.subTest(how):
                run = subprocess.run(
                    [sys.executable, "-B", "-c", probe.format(how=how), str(ROOT)],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertEqual(
                    json.loads(run.stdout),
                    ["rkmon_lib.testruns", "rkmon_lib.testruns.plugin"],
                )


def package_files(folder: str, names: list) -> set:
    """shutil.copytree's ignore: the package's files but the tests, a configuration of its own, git's file and
    Python's caches."""
    skip = {n for n in names if n == "__pycache__"}
    if pathlib.Path(folder).resolve() == ROOT:
        skip |= {n for n in names if n in ("tests", "config.json", ".git")}
    return skip


class TestABrokenPlugin(unittest.TestCase):
    def test_rk_runs_and_names_each_plugin_that_did_not_load(self):
        """A copy of the package with two made-up broken plug-ins: one whose import fails, one whose register() fails
        after adding a command. rk --help works, carries the test runs' command and not the broken one's, and names
        each broken plug-in in one line on stderr."""
        with tempfile.TemporaryDirectory() as d:
            copy = pathlib.Path(d) / "pkg"
            shutil.copytree(ROOT, copy, ignore=package_files)
            plugins = {
                "aa_missing": "import no_such_module_here\n",
                "zz_broken": (
                    "from .. import extensions\n\n\ndef register():\n"
                    "    extensions.add('commands', 'broken', extensions.Command('  broken  a command', None, None))\n"
                    "    raise RuntimeError('boom')\n"
                ),
            }
            for package, text in plugins.items():
                (copy / "rkmon_lib" / package).mkdir()
                (copy / "rkmon_lib" / package / "__init__.py").write_text("")
                (copy / "rkmon_lib" / package / "plugin.py").write_text(text)
            env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
            env["HOME"] = d
            run = subprocess.run(
                [sys.executable, "-B", str(copy / "rkmon.py"), "--help"],
                capture_output=True,
                text=True,
                env=env,
                cwd=d,
            )
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertIn("\nTest runs (", run.stdout)
            self.assertNotIn("broken  a command", run.stdout)
            self.assertEqual(
                run.stderr.splitlines(),
                [
                    "rk: the plug-in rkmon_lib/aa_missing did not load (ModuleNotFoundError: No module named "
                    "'no_such_module_here'); rk runs without it",
                    "rk: the plug-in rkmon_lib/zz_broken did not load (RuntimeError: boom); rk runs without it",
                ],
            )


def without_the_feature(folder: str, names: list) -> set:
    """shutil.copytree's ignore: the package's files but the feature's folder, the tests, a configuration of its own,
    git's file and Python's caches."""
    here = pathlib.Path(folder).resolve()
    skip = {n for n in names if n == "__pycache__"}
    if here == ROOT:
        skip |= {n for n in names if n in ("tests", "config.json", ".git")}
    if here == FEATURE_FOLDER.parent:
        skip.add(FEATURE_FOLDER.name)
    return skip


class TestWithoutTheFeature(unittest.TestCase):
    def test_rk_runs_with_the_features_code_taken_out(self):
        """A copy of the package without rkmon_lib/testruns/: rk --help works and names no `tests` command, rk tests
        is no command, and no job kind is a test runs one."""
        with tempfile.TemporaryDirectory() as d:
            copy = pathlib.Path(d) / "pkg"
            shutil.copytree(ROOT, copy, ignore=without_the_feature)
            env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
            env["HOME"] = d
            run = subprocess.run(
                [sys.executable, "-B", str(copy / "rkmon.py"), "--help"],
                capture_output=True,
                text=True,
                env=env,
                cwd=d,
            )
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertNotIn("Test runs (", run.stdout)
            self.assertNotIn("\n  tests ", run.stdout)
            run = subprocess.run(
                [sys.executable, "-B", str(copy / "rkmon.py"), "tests", "pins"],
                capture_output=True,
                text=True,
                env=env,
                cwd=d,
            )
            self.assertEqual(run.returncode, 2)
            self.assertIn("invalid choice: 'tests'", run.stderr)
            probe = (
                "import sys; sys.path.insert(0, sys.argv[1]); from rkmon_lib import extensions, jobs; "
                "print(extensions.load(), jobs.pr_code('testruns'))"
            )
            run = subprocess.run(
                [sys.executable, "-B", "-c", probe, str(copy)],
                capture_output=True,
                text=True,
                env=env,
                cwd=d,
            )
            self.assertEqual(run.stdout.strip(), "() False", run.stderr)


if __name__ == "__main__":
    unittest.main()
