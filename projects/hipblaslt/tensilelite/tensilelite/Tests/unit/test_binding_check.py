# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Build-identity checks between TensileLite, rocisa and libstinkytofu.

Both check modules are pure Python and are loaded by path, so these tests need
no compiled rocisa and do not depend on which rocisa the environment holds.
"""

import importlib.machinery
import importlib.util
import os
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

_TENSILELITE_ROOT = Path(__file__).resolve().parents[3]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tl_check = _load("_tl_binding_check", _TENSILELITE_ROOT / "tensilelite" / "_binding_check.py")
rocisa_check = _load("_rocisa_binding_check",
                     _TENSILELITE_ROOT / "rocisa" / "rocisa" / "_binding_check.py")


def _fake_repo(root):
    # Sparse-checkout shape: no shared/stinkytofu.
    rocisa = root / "projects" / "hipblaslt" / "tensilelite" / "rocisa"
    rocisa.mkdir(parents=True)
    (rocisa / "CMakeLists.txt").write_text("")
    pkg = root / "projects" / "hipblaslt" / "tensilelite" / "tensilelite"
    pkg.mkdir()
    return pkg, rocisa


def _ident(source_root, version="0.1.0-abc", lib_dir="", flavor="dev"):
    return (
        "# generated\n"
        f'SOURCE_ROOT = "{source_root}"\n'
        f'STINKYTOFU_LIB_DIR = "{lib_dir}"\n'
        f'STINKYTOFU_FULL_VERSION = "{version}"\n'
        f'BUILD_FLAVOR = "{flavor}"\n'
    )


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
        pkg, rocisa = _fake_repo(tmp_path / "a")
        origin = rocisa / "rocisa" / "__init__.py"
        assert tl_check.check_rocisa_tree(str(pkg), str(origin), _ident(rocisa), "error") is None

    def test_different_tree_errors(self, tmp_path):
        pkg, _ = _fake_repo(tmp_path / "a")
        _, other = _fake_repo(tmp_path / "b")
        with pytest.raises(ImportError, match="different source trees") as err:
            tl_check.check_rocisa_tree(str(pkg), "/x/rocisa/__init__.py", _ident(other), "error")
        text = str(err.value)
        assert str(tmp_path / "a") in text and str(tmp_path / "b") in text
        assert "0.1.0-abc" in text and "TENSILELITE_BINDING_CHECK=warn" in text

    def test_source_root_outside_any_tree_errors(self, tmp_path):
        pkg, _ = _fake_repo(tmp_path / "a")
        with pytest.raises(ImportError, match="different source trees"):
            tl_check.check_rocisa_tree(str(pkg), "/x", _ident("/gone/rocisa"), "error")

    @pytest.mark.parametrize("ident", [None, "# empty\n", 'BUILD_FLAVOR = "dev"\n'])
    def test_no_identity_errors(self, tmp_path, ident):
        pkg, _ = _fake_repo(tmp_path / "a")
        with pytest.raises(ImportError, match="carries no build identity"):
            tl_check.check_rocisa_tree(str(pkg), "/sdk/rocisa/__init__.py", ident, "error")

    def test_packaged_tensilelite_skipped(self, tmp_path):
        pkg = tmp_path / "share" / "hipblaslt" / "tensilelite" / "tensilelite"
        pkg.mkdir(parents=True)
        assert tl_check.check_rocisa_tree(str(pkg), "/x", None, "error") is None

    def test_symlinked_paths_resolve(self, tmp_path):
        pkg, rocisa = _fake_repo(tmp_path / "a")
        link = tmp_path / "link"
        link.symlink_to(tmp_path / "a")
        linked_pkg = link / pkg.relative_to(tmp_path / "a")
        assert tl_check.check_rocisa_tree(str(linked_pkg), "/x", _ident(rocisa), "error") is None

    def test_warn_and_off_continue(self, tmp_path, capsys):
        pkg, _ = _fake_repo(tmp_path / "a")
        _, other = _fake_repo(tmp_path / "b")
        assert tl_check.check_rocisa_tree(str(pkg), "/x", _ident(other), "warn")
        assert "WARNING: TensileLite and rocisa" in capsys.readouterr().err
        tl_check._warned.clear()
        assert tl_check.check_rocisa_tree(str(pkg), "/x", _ident(other), "off")
        assert capsys.readouterr().err == ""

    def test_packaged_side_by_side_layout_skipped(self, tmp_path):
        # Test-artifact install: tensilelite/ and rocisa/ side by side, no CMakeLists.txt.
        root = tmp_path / "share" / "hipblaslt" / "tensilelite"
        (root / "tensilelite").mkdir(parents=True)
        (root / "rocisa").mkdir()
        (root / "rocisa" / "__init__.py").write_text("")
        assert tl_check.find_project_dir(str(root / "tensilelite")) is None
        assert tl_check.check_rocisa_tree(str(root / "tensilelite"), "/x", None, "error") is None

    def test_sparse_checkout_detected(self, tmp_path):
        pkg, _ = _fake_repo(tmp_path / "a")
        assert not (tmp_path / "a" / "shared").exists()
        assert tl_check.find_project_dir(str(pkg)) == os.path.realpath(pkg.parent)
        with pytest.raises(ImportError, match="carries no build identity"):
            tl_check.check_rocisa_tree(str(pkg), "/x", None, "error")

    def test_parse_build_id_tolerates_missing_keys(self):
        ident = tl_check.parse_build_id('SOURCE_ROOT = "/a"\nnot a key line\n')
        assert ident == {"SOURCE_ROOT": "/a"}


class TestExpectedRocisa:
    def test_matching_dir_falls_through_to_tree_check(self, tmp_path):
        pkg, rocisa = _fake_repo(tmp_path / "a")
        built = tmp_path / "build" / "tensilelite" / "rocisa" / "rocisa"
        built.mkdir(parents=True)
        assert tl_check.check_rocisa_tree(str(pkg), str(built / "__init__.py"), _ident(rocisa),
                                          "error", expected_rocisa_dir=str(built)) is None

    def test_other_rocisa_errors(self, tmp_path):
        pkg, rocisa = _fake_repo(tmp_path / "a")
        built = tmp_path / "build" / "rocisa"
        venv = tmp_path / "venv" / "site-packages" / "rocisa" / "__init__.py"
        with pytest.raises(ImportError, match="expects the rocisa it just built") as err:
            tl_check.check_rocisa_tree(str(pkg), str(venv), _ident(rocisa), "error",
                                       expected_rocisa_dir=str(built))
        text = str(err.value)
        assert f"expected: {built}" in text and f"found:    {venv}" in text
        assert "pip uninstall rocisa" in text and "TENSILELITE_BINDING_CHECK=warn" in text

    def test_applies_to_packaged_tensilelite(self, tmp_path):
        pkg = tmp_path / "share" / "hipblaslt" / "tensilelite" / "tensilelite"
        pkg.mkdir(parents=True)
        with pytest.raises(ImportError, match="expects the rocisa it just built"):
            tl_check.check_rocisa_tree(str(pkg), "/venv/rocisa/__init__.py", None, "error",
                                       expected_rocisa_dir="/build/rocisa")

    def test_symlinked_expected_dir_resolves(self, tmp_path):
        real = tmp_path / "real"
        real.mkdir()
        (tmp_path / "link").symlink_to(real)
        pkg = tmp_path / "share" / "tensilelite"
        assert tl_check.check_rocisa_tree(str(pkg), str(real / "__init__.py"), None, "error",
                                          expected_rocisa_dir=str(tmp_path / "link")) is None

    def test_warn_continues(self, tmp_path, capsys):
        pkg = tmp_path / "pkg"
        assert tl_check.check_rocisa_tree(str(pkg), "/venv/rocisa/__init__.py", None, "warn",
                                          expected_rocisa_dir="/build/rocisa")
        assert "WARNING: This build expects" in capsys.readouterr().err

    @pytest.mark.parametrize("expected", [None, ""])
    def test_unset_is_ignored(self, tmp_path, expected):
        pkg = tmp_path / "pkg"
        assert tl_check.check_rocisa_tree(str(pkg), "/venv/rocisa/__init__.py", None, "error",
                                          expected_rocisa_dir=expected) is None


class _Finder:
    """Meta-path finder for rocisa: raises, or returns a spec at a given origin."""

    def __init__(self, origin=None):
        self.origin = origin

    def find_spec(self, fullname, path=None, target=None):
        if fullname != "rocisa":
            return None
        if self.origin is None:
            raise AssertionError("Unexpected generator import: rocisa")
        return importlib.machinery.ModuleSpec("rocisa", None, origin=str(self.origin),
                                              is_package=True)


class TestCheckBindingTree:
    """check_binding_tree() as tensilelite/__init__.py runs it (this file is a source tree)."""

    @pytest.fixture(autouse=True)
    def _env(self, monkeypatch):
        monkeypatch.delenv("TENSILELITE_BINDING_CHECK", raising=False)
        monkeypatch.delenv("TENSILELITE_EXPECTED_ROCISA_DIR", raising=False)
        monkeypatch.delitem(sys.modules, "rocisa", raising=False)

    def test_raising_finder_skips_check(self, monkeypatch):
        monkeypatch.setattr(sys, "meta_path", [_Finder()] + sys.meta_path)
        tl_check.check_binding_tree()

    def test_other_tree_still_errors(self, tmp_path, monkeypatch):
        _, other = _fake_repo(tmp_path / "b")
        (other / "rocisa").mkdir()
        origin = other / "rocisa" / "__init__.py"
        origin.write_text("")
        (other / "rocisa" / "_build_id.py").write_text(_ident(other))
        monkeypatch.setattr(sys, "meta_path", [_Finder(origin)] + sys.meta_path)
        with pytest.raises(ImportError, match="different source trees"):
            tl_check.check_binding_tree()


def _maps(*paths):
    lines = ["7f0000000000-7f0000001000 r--p 00000000 08:01 1 /usr/lib/libc.so.6",
             "7f0000002000-7f0000003000 rw-p 00000000 00:00 0 [heap]"]
    lines += [f"7f0000004000-7f0000005000 r-xp 00000000 08:01 2 {p}" for p in paths]
    return "\n".join(lines) + "\n"


class TestStinkyTofuLocation:
    def test_static_no_mapping_ok(self, tmp_path):
        so = tmp_path / "rocisa" / "_rocisa.so"
        assert rocisa_check._check_stinkytofu_location(_maps(), str(so), "") is None

    def test_next_to_rocisa_ok(self, tmp_path):
        so = tmp_path / "rocisa" / "_rocisa.so"
        lib = tmp_path / "rocisa" / "libstinkytofu.so.0"
        assert rocisa_check._check_stinkytofu_location(_maps(str(lib)), str(so), "") is None

    def test_recorded_lib_dir_ok(self, tmp_path):
        so = tmp_path / "rocisa" / "_rocisa.so"
        lib = tmp_path / "build" / "stinkytofu" / "libstinkytofu.so.0.1.0"
        assert rocisa_check._check_stinkytofu_location(
            _maps(str(lib)), str(so), str(lib.parent)) is None

    def test_foreign_flagged(self, tmp_path):
        so = tmp_path / "rocisa" / "_rocisa.so"
        foreign = "/opt/rocm/lib/hipblaslt/rocisa/libstinkytofu.so.0"
        assert rocisa_check._check_stinkytofu_location(
            _maps(foreign), str(so), str(tmp_path / "build")) == foreign

    def test_symlinked_rocisa_dir_resolves(self, tmp_path):
        real = tmp_path / "real"
        real.mkdir()
        (tmp_path / "link").symlink_to(real)
        so = tmp_path / "link" / "_rocisa.so"
        lib = real / "libstinkytofu.so.0"
        assert rocisa_check._check_stinkytofu_location(_maps(str(lib)), str(so), "") is None

    def test_ancestor_lib_dir_only_when_allowed(self, tmp_path):
        so = tmp_path / "lib" / "hipblaslt" / "rocisa" / "_rocisa.so"
        lib = str(tmp_path / "lib" / "libstinkytofu.so.0")
        assert rocisa_check._check_stinkytofu_location(_maps(lib), str(so), "") == lib
        assert rocisa_check._check_stinkytofu_location(
            _maps(lib), str(so), "", allow_ancestor_dirs=True) is None

    def test_message_names_paths_and_ld_library_path(self):
        text = rocisa_check.stinkytofu_location_message(
            "/a/rocisa/_rocisa.so", "/b/libstinkytofu.so.0", "/a/build", None)
        assert "/a/rocisa" in text and "/b/libstinkytofu.so.0" in text
        assert "LD_LIBRARY_PATH (unset)" in text and "/a/build" in text

    def test_wrapper_skips_without_identity(self, tmp_path, monkeypatch):
        monkeypatch.delenv("TENSILELITE_BINDING_CHECK", raising=False)
        rocisa_check.check_loaded_stinkytofu(str(tmp_path / "_rocisa.so"), str(tmp_path))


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
