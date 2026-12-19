# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Checks that TensileLite, rocisa and libstinkytofu come from the same developer build.

Both check modules are pure Python and are loaded by path from the source layout
(this directory is never installed), so most tests need no compiled rocisa. One
subprocess test per hook goes through the real import.
"""

import importlib.machinery
import importlib.util
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

_PROJECT_ROOT = Path(__file__).resolve().parents[4]
_ENV_VAR = "TENSILELITE_BINDING_CHECK"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tl_check = _load("_tl_binding_check", _PROJECT_ROOT / "tensilelite" / "_binding_check.py")
rocisa_check = _load("_rocisa_binding_check",
                     _PROJECT_ROOT / "rocisa" / "rocisa" / "_binding_check.py")


def _fake_repo(root):
    # Sparse-checkout shape: no shared/stinkytofu.
    project = root / "projects" / "hipblaslt" / "tensilelite"
    (project / "rocisa" / "rocisa").mkdir(parents=True)
    (project / "rocisa" / "CMakeLists.txt").write_text("")
    (project / "tensilelite").mkdir()
    return project


def _build_info(project, build_dir="/b"):
    return (
        "# generated\n"
        f'SOURCE_ROOT = "{project}/rocisa/rocisa"\n'
        'STINKYTOFU_SOURCE_ROOT = "/st"\n'
        f'BUILD_DIR = "{build_dir}"\n'
    )


def _clean_env(**extra):
    env = {k: v for k, v in os.environ.items() if k != _ENV_VAR}
    env.update(extra)
    return env


def _prepend(var, path):
    # Keep what the caller set (tox: ROCm libs on LD_LIBRARY_PATH, the coverage
    # sitecustomize on PYTHONPATH); only put our entry first.
    return os.pathsep.join(p for p in (str(path), os.environ.get(var)) if p)


@pytest.fixture(autouse=True)
def _fresh_warned():
    tl_check._warned.clear()
    rocisa_check._warned.clear()


@pytest.mark.parametrize("module", [tl_check, rocisa_check], ids=["tensilelite", "rocisa"])
class TestMode:
    def test_unset_and_empty_mean_error(self, module):
        assert module.binding_check_mode(None) == "error"
        assert module.binding_check_mode("") == "error"

    @pytest.mark.parametrize("value,mode", [("error", "error"), ("warn", "warn"),
                                            ("off", "off"), (" WARN ", "warn")])
    def test_known_values(self, module, value, mode):
        assert module.binding_check_mode(value) == mode

    def test_unknown_value_is_error_with_warning(self, module, capsys):
        assert module.binding_check_mode("maybe") == "error"
        assert "WARNING" in capsys.readouterr().err

    def test_report_modes(self, module, capsys):
        with pytest.raises(ImportError, match="boom"):
            module.report("boom", "error")
        module.report("boom", "warn")
        module.report("boom", "warn")
        assert capsys.readouterr().err.count("WARNING: boom") == 1
        module.report("boom", "off")
        assert capsys.readouterr().err == ""


class TestRocisaTree:
    def test_same_tree_ok(self, tmp_path):
        project = _fake_repo(tmp_path / "a")
        assert tl_check.check_rocisa_tree(str(project / "tensilelite"), "/x/rocisa/__init__.py",
                                          _build_info(project), "error") is None

    def test_different_tree_errors(self, tmp_path):
        project = _fake_repo(tmp_path / "a")
        other = _fake_repo(tmp_path / "b")
        with pytest.raises(ImportError, match="different source trees") as err:
            tl_check.check_rocisa_tree(str(project / "tensilelite"), "/x/rocisa/__init__.py",
                                       _build_info(other), "error")
        text = str(err.value)
        assert f"tree {project}" in text and f"built from tree {other}" in text
        assert f"cd {project} && python -m invoke rocisa" in text
        assert "TENSILELITE_BINDING_CHECK=warn" in text
        assert "In a hipBLASLt/CMake build: remove that rocisa from the build's Python " \
            "(pip uninstall rocisa)" in text

    def test_recorded_tree_gone_uses_layout(self, tmp_path):
        project = _fake_repo(tmp_path / "a")
        gone = tmp_path / "gone" / "tensilelite"
        with pytest.raises(ImportError, match=f"built from tree {gone}"):
            tl_check.check_rocisa_tree(str(project / "tensilelite"), "/x",
                                       _build_info(gone), "error")

    def test_recorded_tree_gone_inside_other_project(self, tmp_path):
        # A gone tree nested in an existing project dir is still reported as itself.
        project = _fake_repo(tmp_path / "a")
        outer = _fake_repo(tmp_path / "outer")
        gone = outer / "nested" / "tensilelite"
        assert tl_check.built_from_project_dir(f"{gone}/rocisa/rocisa") == str(gone)
        with pytest.raises(ImportError, match=f"built from tree {gone}\\)"):
            tl_check.check_rocisa_tree(str(project / "tensilelite"), "/x",
                                       _build_info(gone), "error")

    @pytest.mark.parametrize("info", [None, "# empty\n", 'BUILD_DIR = "/b"\n'])
    def test_no_build_info_skipped(self, tmp_path, info):
        # Packaged, integrated or tox-wheel rocisa: nothing to compare.
        project = _fake_repo(tmp_path / "a")
        assert tl_check.check_rocisa_tree(str(project / "tensilelite"), "/x", info,
                                          "error") is None

    def test_packaged_tensilelite_skipped(self, tmp_path):
        # Test-artifact install: tensilelite/ and rocisa/ side by side, no CMakeLists.txt.
        root = tmp_path / "share" / "hipblaslt" / "tensilelite"
        (root / "tensilelite").mkdir(parents=True)
        (root / "rocisa").mkdir()
        other = _fake_repo(tmp_path / "b")
        assert tl_check.find_project_dir(str(root / "tensilelite")) is None
        assert tl_check.check_rocisa_tree(str(root / "tensilelite"), "/x",
                                          _build_info(other), "error") is None

    def test_sparse_checkout_detected(self, tmp_path):
        project = _fake_repo(tmp_path / "a")
        assert not (tmp_path / "a" / "shared").exists()
        assert tl_check.find_project_dir(str(project / "tensilelite")) == os.path.realpath(project)

    def test_symlinked_paths_resolve(self, tmp_path):
        project = _fake_repo(tmp_path / "a")
        (tmp_path / "link").symlink_to(tmp_path / "a")
        linked = tmp_path / "link" / project.relative_to(tmp_path / "a")
        assert tl_check.check_rocisa_tree(str(linked / "tensilelite"), "/x",
                                          _build_info(project), "error") is None
        assert tl_check.check_rocisa_tree(str(project / "tensilelite"), "/x",
                                          _build_info(linked), "error") is None

    def test_warn_and_off_continue(self, tmp_path, capsys):
        project = _fake_repo(tmp_path / "a")
        other = _fake_repo(tmp_path / "b")
        pkg = str(project / "tensilelite")
        assert tl_check.check_rocisa_tree(pkg, "/x", _build_info(other), "warn")
        assert "WARNING: TensileLite and rocisa" in capsys.readouterr().err
        tl_check._warned.clear()
        assert tl_check.check_rocisa_tree(pkg, "/x", _build_info(other), "off")
        assert capsys.readouterr().err == ""

    def test_parse_build_info_tolerates_missing_keys(self):
        info = tl_check.parse_build_info('SOURCE_ROOT = "/a"\nnot a key line\n')
        assert info == {"SOURCE_ROOT": "/a"}


class _ServeRocisa:
    """Meta-path finder that serves rocisa from a directory, or raises if dir is None."""

    def __init__(self, directory=None):
        self.directory = directory
        self.calls = 0

    def find_spec(self, fullname, path=None, target=None):
        if fullname != "rocisa":
            return None
        self.calls += 1
        if self.directory is None:
            raise AssertionError("Unexpected generator import: rocisa")
        return importlib.machinery.PathFinder.find_spec("rocisa", [str(self.directory)])


def _fake_rocisa(directory, build_info):
    pkg = directory / "rocisa"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text('MARK = "fake"\n')
    if build_info is not None:
        (pkg / "_build_info.py").write_text(build_info)
    return directory


class TestFinder:
    """RocisaTreeFinder in process, called directly (no real import)."""

    def _setup(self, tmp_path, monkeypatch, info_project):
        project = _fake_repo(tmp_path / "a")
        served = _fake_rocisa(tmp_path / "site", _build_info(info_project(tmp_path, project)))
        finder = tl_check.RocisaTreeFinder(str(project / "tensilelite"))
        server = _ServeRocisa(served)
        monkeypatch.setattr(sys, "meta_path", [finder, server])
        monkeypatch.delenv(_ENV_VAR, raising=False)
        return finder, server

    def test_pass_removes_finder(self, tmp_path, monkeypatch):
        finder, server = self._setup(tmp_path, monkeypatch, lambda t, p: p)
        spec = finder.find_spec("rocisa")
        assert spec.origin == str(tmp_path / "site" / "rocisa" / "__init__.py")
        assert sys.meta_path == [server] and server.calls == 1

    def test_error_keeps_finder(self, tmp_path, monkeypatch):
        finder, _ = self._setup(tmp_path, monkeypatch, lambda t, p: _fake_repo(t / "b"))
        for _ in range(2):
            with pytest.raises(ImportError, match="different source trees"):
                finder.find_spec("rocisa")
        assert finder in sys.meta_path

    def test_warn_removes_finder(self, tmp_path, monkeypatch, capsys):
        finder, server = self._setup(tmp_path, monkeypatch, lambda t, p: _fake_repo(t / "b"))
        monkeypatch.setenv(_ENV_VAR, "warn")
        assert finder.find_spec("rocisa") is not None
        assert sys.meta_path == [server]
        assert "different source trees" in capsys.readouterr().err

    def test_off_skips_comparison(self, tmp_path, monkeypatch):
        finder, server = self._setup(tmp_path, monkeypatch, lambda t, p: _fake_repo(t / "b"))
        monkeypatch.setenv(_ENV_VAR, "off")
        assert finder.find_spec("rocisa") is not None
        assert sys.meta_path == [server]

    def test_rocisa_missing_removes_finder(self, tmp_path, monkeypatch):
        finder, server = self._setup(tmp_path, monkeypatch, lambda t, p: p)
        server.directory = tmp_path / "empty"
        assert finder.find_spec("rocisa") is None
        assert sys.meta_path == [server]

    def test_other_modules_ignored(self, tmp_path, monkeypatch):
        finder, server = self._setup(tmp_path, monkeypatch, lambda t, p: p)
        assert finder.find_spec("rocisa.enum", ["/x"]) is None
        assert finder.find_spec("yaml") is None
        assert server.calls == 0 and finder in sys.meta_path

    @staticmethod
    def _reentering_finder():
        class Reenter:
            # Looks rocisa up again through importlib, as a redirecting finder might;
            # it must stop its own re-entry, or it recurses forever by itself.
            active = False
            calls = 0

            def find_spec(self, fullname, path=None, target=None):
                if fullname != "rocisa" or self.active:
                    return None
                self.active = True
                self.calls += 1
                try:
                    return importlib.util.find_spec("rocisa")  # reaches our finder again
                finally:
                    self.active = False

        return Reenter()

    def test_reentering_finder_gets_checked_spec(self, tmp_path, monkeypatch):
        finder, server = self._setup(tmp_path, monkeypatch, lambda t, p: p)
        reenter = self._reentering_finder()
        monkeypatch.setattr(sys, "meta_path", [finder, reenter, server])
        monkeypatch.delitem(sys.modules, "rocisa", raising=False)
        spec = finder.find_spec("rocisa")
        assert spec.origin == str(tmp_path / "site" / "rocisa" / "__init__.py")
        assert sys.meta_path == [reenter, server] and reenter.calls == 1

    def test_reentering_finder_mismatch_raises(self, tmp_path, monkeypatch):
        finder, server = self._setup(tmp_path, monkeypatch, lambda t, p: _fake_repo(t / "b"))
        monkeypatch.setattr(sys, "meta_path", [finder, self._reentering_finder(), server])
        monkeypatch.delitem(sys.modules, "rocisa", raising=False)
        with pytest.raises(ImportError, match="different source trees"):
            finder.find_spec("rocisa")
        assert finder in sys.meta_path


class TestStinkyTofuLocation:
    @staticmethod
    def _maps(*paths):
        lines = ["7f0000000000-7f0000001000 r--p 00000000 08:01 1 /usr/lib/libc.so.6",
                 "7f0000002000-7f0000003000 rw-p 00000000 00:00 0 [heap]"]
        lines += [f"7f0000004000-7f0000005000 r-xp 00000000 08:01 2 {p}" for p in paths]
        return "\n".join(lines) + "\n"

    def test_next_to_rocisa_ok(self, tmp_path):
        so = tmp_path / "rocisa" / "_rocisa.so"
        lib = tmp_path / "rocisa" / "libstinkytofu.so.0"
        assert rocisa_check._check_stinkytofu_location(self._maps(str(lib)), str(so), "") is None

    def test_inside_build_dir_ok(self, tmp_path):
        so = tmp_path / "install" / "rocisa" / "_rocisa.so"
        lib = tmp_path / "build" / "stinkytofu" / "libstinkytofu.so.0.1.0"
        assert rocisa_check._check_stinkytofu_location(
            self._maps(str(lib)), str(so), str(tmp_path / "build")) is None

    def test_foreign_flagged(self, tmp_path):
        so = tmp_path / "rocisa" / "_rocisa.so"
        foreign = "/opt/rocm/lib/libstinkytofu.so.0"
        assert rocisa_check._check_stinkytofu_location(
            self._maps(foreign), str(so), str(tmp_path / "build")) == foreign
        # A sibling whose name only starts like the build dir is not inside it.
        near = str(tmp_path / "build2" / "libstinkytofu.so.0")
        assert rocisa_check._check_stinkytofu_location(
            self._maps(near), str(so), str(tmp_path / "build")) == near

    def test_symlinked_rocisa_dir_resolves(self, tmp_path):
        real = tmp_path / "real"
        real.mkdir()
        (tmp_path / "link").symlink_to(real)
        so = tmp_path / "link" / "_rocisa.so"
        lib = real / "libstinkytofu.so.0"
        assert rocisa_check._check_stinkytofu_location(self._maps(str(lib)), str(so), "") is None

    def test_message_names_paths(self):
        text = rocisa_check.stinkytofu_location_message(
            "/a/rocisa/_rocisa.so", "/b/libstinkytofu.so.0", "/a/build", None)
        assert "was not built with it" in text and "/b/libstinkytofu.so.0" in text
        assert "LD_LIBRARY_PATH (unset)" in text and "under /a/build" in text


class TestCheckLoadedStinkyTofu:
    """check_loaded_stinkytofu: which builds are checked at all."""

    @pytest.fixture(autouse=True)
    def _linux_with_foreign_maps(self, monkeypatch):
        monkeypatch.delenv(_ENV_VAR, raising=False)
        monkeypatch.setattr(rocisa_check.sys, "platform", "linux")
        maps = "7f0-7f1 r-xp 00000000 08:01 2 /foreign/libstinkytofu.so.0\n"
        real_open = open

        def fake_open(path, *args, **kwargs):
            if path == "/proc/self/maps":
                import io
                return io.StringIO(maps)
            return real_open(path, *args, **kwargs)

        monkeypatch.setattr(rocisa_check, "open", fake_open, raising=False)

    def _pkg(self, tmp_path, build_info=True, shared=True):
        pkg = tmp_path / "rocisa"
        pkg.mkdir()
        (pkg / "_rocisa.so").write_text("")
        if build_info:
            (pkg / "_build_info.py").write_text(_build_info(tmp_path, str(tmp_path / "build")))
        if shared:
            (pkg / "libstinkytofu.so.0").write_text("")
        return pkg

    def test_dev_shared_foreign_flagged(self, tmp_path):
        pkg = self._pkg(tmp_path)
        with pytest.raises(ImportError, match="was not built with it"):
            rocisa_check.check_loaded_stinkytofu(str(pkg / "_rocisa.so"), str(pkg))

    def test_static_build_skipped(self, tmp_path):
        pkg = self._pkg(tmp_path, shared=False)
        rocisa_check.check_loaded_stinkytofu(str(pkg / "_rocisa.so"), str(pkg))

    def test_non_dev_build_skipped(self, tmp_path):
        pkg = self._pkg(tmp_path, build_info=False)
        rocisa_check.check_loaded_stinkytofu(str(pkg / "_rocisa.so"), str(pkg))

    def test_off_and_non_linux_skipped(self, tmp_path, monkeypatch):
        pkg = self._pkg(tmp_path)
        monkeypatch.setenv(_ENV_VAR, "off")
        rocisa_check.check_loaded_stinkytofu(str(pkg / "_rocisa.so"), str(pkg))
        monkeypatch.delenv(_ENV_VAR)
        monkeypatch.setattr(rocisa_check.sys, "platform", "win32")
        rocisa_check.check_loaded_stinkytofu(str(pkg / "_rocisa.so"), str(pkg))


class TestLoadFailureHint:
    def test_undefined_symbol(self):
        err = ("/b/rocisa/_rocisa.cpython-314-x86_64-linux-gnu.so: undefined symbol: "
               "_ZN10stinkytofu17requiredVgprCountERKNS_8FunctionEib")
        hint = rocisa_check.load_failure_hint(err, "/opt/old/lib")
        assert "libstinkytofu from another build" in hint
        assert "LD_LIBRARY_PATH: /opt/old/lib" in hint and "python -m invoke rocisa" in hint

    def test_missing_library(self):
        hint = rocisa_check.load_failure_hint(
            "libstinkytofu.so.0: cannot open shared object file", None)
        assert "LD_LIBRARY_PATH: unset" in hint

    def test_unrelated_error_has_no_hint(self):
        assert rocisa_check.load_failure_hint("No module named 'rocisa._rocisa'", "/x") is None


# The fake rocisa finder is inserted at sys.meta_path[0] before tensilelite is
# imported, so it precedes every finder the environment installed at startup
# (an editable rocisa's finder, PathFinder). tensilelite then puts its own finder
# in front of it; that finder asks the finders behind it (the fake one answers
# first) and returns that same spec, so the fake rocisa is both what the check
# sees and what gets imported.
_TENSILELITE_HOOK_SCRIPT = textwrap.dedent("""
    import importlib.machinery, sys
    fake_dir, project, mode = sys.argv[1], sys.argv[2], sys.argv[3]

    class Serve:
        def find_spec(self, fullname, path=None, target=None):
            if fullname != "rocisa":
                return None
            if fake_dir == "-":
                raise AssertionError("Unexpected generator import: rocisa")
            return importlib.machinery.PathFinder.find_spec("rocisa", [fake_dir])

    sys.meta_path.insert(0, Serve())
    if mode == "rocisa-first":
        import rocisa
        import tensilelite  # checks the rocisa already in sys.modules
        print("imported", rocisa.MARK)
        sys.exit(0)
    import tensilelite
    assert tensilelite.__file__.startswith(project), tensilelite.__file__
    assert "rocisa" not in sys.modules
    if mode == "tensilelite-only":
        sys.exit(0)
    try:
        import rocisa
    except ImportError:
        try:
            import rocisa  # a caller that catches the error must not get it on retry
        except ImportError:
            raise
        raise AssertionError("second import of a mismatched rocisa succeeded")
    print("imported", rocisa.MARK)
""")


class TestTensileLiteHook:
    """The hook in tensilelite/__init__.py, through the real import in a fresh interpreter."""

    def _run(self, tmp_path, fake_dir, mode="import"):
        return subprocess.run(
            [sys.executable, "-c", _TENSILELITE_HOOK_SCRIPT, str(fake_dir),
             os.path.realpath(_PROJECT_ROOT), mode],
            env=_clean_env(PYTHONPATH=_prepend("PYTHONPATH", _PROJECT_ROOT)),
            cwd=tmp_path, capture_output=True, text=True, timeout=120,
        )

    def test_other_tree_rocisa_fails_import(self, tmp_path):
        other = _fake_repo(tmp_path / "other")
        fake = _fake_rocisa(tmp_path / "site", _build_info(other))
        result = self._run(tmp_path, fake)
        assert result.returncode != 0, result.stdout + result.stderr
        assert "different source trees" in result.stderr
        assert "second import of a mismatched rocisa succeeded" not in result.stderr

    def test_rocisa_imported_first_fails_tensilelite(self, tmp_path):
        other = _fake_repo(tmp_path / "other")
        fake = _fake_rocisa(tmp_path / "site", _build_info(other))
        result = self._run(tmp_path, fake, mode="rocisa-first")
        assert result.returncode != 0, result.stdout + result.stderr
        assert "ImportError: TensileLite and rocisa come from different source trees" \
            in result.stderr
        assert "imported fake" not in result.stdout

    def test_rocisa_imported_first_same_tree_ok(self, tmp_path):
        fake = _fake_rocisa(tmp_path / "site", _build_info(os.path.realpath(_PROJECT_ROOT)))
        result = self._run(tmp_path, fake, mode="rocisa-first")
        assert result.returncode == 0, result.stderr
        assert "imported fake" in result.stdout

    def test_same_tree_rocisa_imports(self, tmp_path):
        fake = _fake_rocisa(tmp_path / "site", _build_info(os.path.realpath(_PROJECT_ROOT)))
        result = self._run(tmp_path, fake)
        assert result.returncode == 0, result.stderr
        assert "imported fake" in result.stdout

    def test_import_tensilelite_looks_nothing_up(self, tmp_path):
        result = self._run(tmp_path, "-", mode="tensilelite-only")
        assert result.returncode == 0, result.stderr


def _developer_shared_rocisa():
    """(package dir, libstinkytofu path) of an importable developer shared rocisa, or a
    skip reason string."""
    if not sys.platform.startswith("linux"):
        return "the libstinkytofu location check is Linux only"
    module = sys.modules.get("rocisa")
    try:
        spec = module.__spec__ if module is not None else importlib.util.find_spec("rocisa")
    except ImportError as e:
        return f"rocisa cannot be located here: {str(e).splitlines()[0]}"
    if spec is None or not spec.origin:
        return "rocisa is not importable in this environment"
    pkg = Path(spec.origin).parent
    if not (pkg / "_build_info.py").is_file():
        return f"rocisa at {pkg} is not a developer build (no _build_info.py)"
    if not (pkg / "_binding_check.py").is_file():
        return f"rocisa at {pkg} predates the libstinkytofu check (rerun invoke rocisa)"
    if not any(pkg.glob("_rocisa*")):
        return f"no compiled _rocisa next to {spec.origin}"
    libs = sorted(pkg.glob("libstinkytofu.so*"))
    if not libs:
        return f"rocisa at {pkg} is a static build (no libstinkytofu.so* next to _rocisa)"
    return pkg, libs[0]


class TestRocisaHook:
    """The hook in rocisa/__init__.py, through the real import of a real developer build."""

    @pytest.fixture
    def foreign(self, tmp_path):
        found = _developer_shared_rocisa()
        if isinstance(found, str):
            pytest.skip(found)
        pkg, lib = found
        foreign_dir = tmp_path / "foreign"
        foreign_dir.mkdir()
        shutil.copy2(os.path.realpath(lib), foreign_dir / "libstinkytofu.so.0")
        return pkg, foreign_dir

    def _run(self, pkg, foreign_dir, **extra):
        # PYTHONPATH puts the same rocisa first. The loader searches LD_LIBRARY_PATH
        # before _rocisa's RUNPATH ($ORIGIN), so foreign_dir's libstinkytofu wins.
        env = _clean_env(PYTHONPATH=_prepend("PYTHONPATH", pkg.parent),
                         LD_LIBRARY_PATH=_prepend("LD_LIBRARY_PATH", foreign_dir), **extra)
        return subprocess.run([sys.executable, "-c", "import rocisa"], env=env,
                              cwd=foreign_dir, capture_output=True, text=True, timeout=300)

    def test_foreign_libstinkytofu_fails_import(self, foreign):
        result = self._run(*foreign)
        assert result.returncode != 0, result.stderr
        assert "was not built with it" in result.stderr

    def test_warn_continues(self, foreign):
        result = self._run(*foreign, **{_ENV_VAR: "warn"})
        assert result.returncode == 0, result.stderr
        assert "WARNING: rocisa loaded a libstinkytofu" in result.stderr

    def test_load_failure_gets_hint(self, foreign):
        # The loader rejects an empty file with ".../libstinkytofu.so.0: file too short",
        # which names libstinkytofu, so the hint is appended.
        pkg, foreign_dir = foreign
        (foreign_dir / "libstinkytofu.so.0").write_bytes(b"")
        result = self._run(pkg, foreign_dir)
        assert result.returncode != 0, result.stderr
        assert "libstinkytofu.so.0: file too short" in result.stderr
        assert "Likely cause: a libstinkytofu from another build was loaded" in result.stderr
        assert f"LD_LIBRARY_PATH: {foreign_dir}" in result.stderr
