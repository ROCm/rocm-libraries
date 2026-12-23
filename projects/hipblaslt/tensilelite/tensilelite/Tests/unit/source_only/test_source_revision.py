# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""How TensileLite builds find, stamp and label the rocm-libraries commit.

The build tests use a small copy of the project: the real build inputs
(setup.py, release_metadata.py, pyproject.toml, ...) and the package files
the build needs, committed to a throwaway git repository.
"""

from importlib import metadata
import os
from pathlib import Path
import runpy
import shutil
import stat
import subprocess
import sys
import tarfile
import zipfile

import pytest

from common.artifact_helpers import _safe_extractall

pytestmark = pytest.mark.unit

_PROJECT_ROOT = Path(__file__).resolve().parents[4]
_RESOLVER = runpy.run_path(str(_PROJECT_ROOT / "tensilelite" / "_source_revision.py"))
_SourceRevisionError = _RESOLVER["SourceRevisionError"]
_SHA = "0123456789abcdef0123456789abcdef01234567"


def _git(cwd, *args):
    return subprocess.run(
        [
            "git",
            "-c", "user.name=TensileLite Tests",
            "-c", "user.email=tests@example.invalid",
            "-c", "commit.gpgsign=false",
            "-c", "init.defaultBranch=main",
            *args,
        ],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _copy_project(dest):
    dest.mkdir(parents=True)
    for name in ("setup.py", "release_metadata.py", "VERSION", "pyproject.toml", "MANIFEST.in",
                 "requirements.txt", ".gitignore"):
        shutil.copyfile(_PROJECT_ROOT / name, dest / name)
    (dest / "packaging_backend").mkdir()
    shutil.copyfile(
        _PROJECT_ROOT / "packaging_backend" / "_tensilelite_build_backend.py",
        dest / "packaging_backend" / "_tensilelite_build_backend.py",
    )
    (dest / "tensilelite").mkdir()
    for name in ("__init__.py", "_build_rocm.py", "_source_revision.py"):
        shutil.copyfile(_PROJECT_ROOT / "tensilelite" / name, dest / "tensilelite" / name)
    return dest


@pytest.fixture
def project(tmp_path):
    """A committed copy of the project at the root of its own repository."""
    root = _copy_project(tmp_path / "repo")
    _git(root, "init", "-q")
    # In rocm-libraries these come from projects/hipblaslt/.gitignore. Without
    # them, pip's own build outputs would make the tree dirty mid-build.
    with open(root / ".git" / "info" / "exclude", "a") as stream:
        stream.write("build*/\n*.egg-info/\n__pycache__/\n")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "initial")
    return root


@pytest.fixture
def nested_project(tmp_path):
    """A committed copy of the project inside a larger repository, as in rocm-libraries."""
    repo = tmp_path / "monorepo"
    root = _copy_project(repo / "projects" / "hipblaslt" / "tensilelite")
    (repo / "shared").mkdir()
    (repo / "shared" / "library.cpp").write_text("int library();\n")
    _git(repo, "init", "-q")
    with open(repo / ".git" / "info" / "exclude", "a") as stream:
        stream.write("build*/\n*.egg-info/\n__pycache__/\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "initial")
    return repo, root


def _build_env(**extra):
    env = {k: v for k, v in os.environ.items()
           if k not in ("ROCM_PATH", "ROCM_VERSION", "TENSILELITE_SOURCE_REVISION")}
    env.update(extra)
    return env


def _pip_wheel(source, out, **env):
    """Build like a plain ``pip install <path>``: pip runs setup.py three times."""
    subprocess.run(
        [sys.executable, "-m", "pip", "wheel", "--no-build-isolation", "--no-deps",
         "--disable-pip-version-check", "-q", "--wheel-dir", str(out), str(source)],
        env=_build_env(**env),
        check=True,
        capture_output=True,
        text=True,
    )
    (wheel,) = Path(out).glob("*.whl")
    return wheel


def _pip_editable(source, installed, mode=None, **env):
    command = [
        sys.executable, "-m", "pip", "install", "--no-build-isolation", "--no-deps",
        "--disable-pip-version-check", "--target", str(installed),
    ]
    if mode:
        command.extend(["--config-settings", f"editable_mode={mode}"])
    command.extend(["-e", str(source)])
    return subprocess.run(command, env=_build_env(**env), capture_output=True, text=True)


def _backend(source, hook, out, **env):
    out.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        [sys.executable, "-c",
         f"import sys; sys.path.insert(0, 'packaging_backend'); "
         f"import _tensilelite_build_backend as backend; "
         f"print(backend.{hook}(sys.argv[1]))",
         str(out)],
        cwd=source,
        env=_build_env(**env),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return out / result.stdout.strip().splitlines()[-1]


def _wheel_stamp(wheel):
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        stamp = archive.read("tensilelite/_build_info.py").decode() if (
            "tensilelite/_build_info.py" in names) else None
        record = archive.read(next(n for n in names if n.endswith(".dist-info/RECORD"))).decode()
    return stamp, record


def _stamped_revision(text):
    namespace = {}
    exec(text, namespace)  # noqa: S102 - generated by setup.py in this test
    return namespace["SOURCE_REVISION"]


def _version_of(wheel):
    return Path(wheel).name.split("-")[1]


def _assert_tree_unchanged(root):
    assert _git(root, "status", "--porcelain", "--untracked-files=all") == ""
    assert not (root / "tensilelite" / "_build_info.py").exists()


# Labels and parsing.


@pytest.mark.parametrize(
    "revision, label, version",
    [
        (None, None, "5.0.0"),
        (_SHA, f"g{_SHA}", f"5.0.0+g{_SHA}"),
        (f"{_SHA}.dirty.00a1b2c3d4e5", f"g{_SHA}.dirty", f"5.0.0+g{_SHA}.dirty"),
    ],
)
def test_version_label_never_contains_the_dirty_digest(revision, label, version):
    assert _RESOLVER["version_label"](revision) == label
    assert _RESOLVER["distribution_version"]("5.0.0", revision) == version


@pytest.mark.parametrize(
    "value",
    ["", "abc", _SHA.upper(), _SHA[:39], f"{_SHA}.dirty", f"{_SHA}.dirty.123", f"{_SHA}+x"],
)
def test_malformed_revisions_are_rejected(value):
    with pytest.raises(_SourceRevisionError):
        _RESOLVER["parse_revision"](value)


def test_build_info_round_trips(tmp_path):
    for revision in (None, _SHA, f"{_SHA}.dirty.00a1b2c3d4e5"):
        path = tmp_path / "_build_info.py"
        path.write_text(_RESOLVER["render_build_info"](revision))
        assert _RESOLVER["read_build_info"](path) == revision


# Resolution.


def test_clean_checkout_resolves_to_head(project):
    assert _RESOLVER["resolve"](project, {}) == _git(project, "rev-parse", "HEAD")


def test_tracked_change_marks_the_tree_dirty_with_a_stable_digest(project):
    head = _git(project, "rev-parse", "HEAD")
    with open(project / "tensilelite" / "__init__.py", "a") as stream:
        stream.write("# local change\n")
    first = _RESOLVER["resolve"](project, {})
    assert first.startswith(f"{head}.dirty.")
    assert _RESOLVER["resolve"](project, {}) == first

    with open(project / "tensilelite" / "__init__.py", "a") as stream:
        stream.write("# another change\n")
    assert _RESOLVER["resolve"](project, {}) not in (first, head)


def test_untracked_file_marks_the_tree_dirty_but_ignored_files_do_not(project):
    head = _git(project, "rev-parse", "HEAD")
    (project / "build").mkdir()
    (project / "build" / "output.txt").write_text("ignored build output\n")
    (project / "dist").mkdir()
    (project / "dist" / "tensilelite.whl").write_text("ignored build output\n")
    assert _RESOLVER["resolve"](project, {}) == head

    (project / "tensilelite" / "new_module.py").write_text("VALUE = 1\n")
    assert _RESOLVER["resolve"](project, {}).startswith(f"{head}.dirty.")


def test_touching_a_file_is_not_a_change(project):
    head = _git(project, "rev-parse", "HEAD")
    os.utime(project / "setup.py", (1, 1))
    assert _RESOLVER["resolve"](project, {}) == head


@pytest.mark.parametrize("helper_kind", ["external", "textconv", "fsmonitor"])
@pytest.mark.parametrize("owned", [True, False])
def test_git_helpers_cannot_run_during_resolution(project, helper_kind, owned):
    marker = project / ".git" / "helper-ran"
    helper = project / ".git" / "helper.py"
    helper.write_text(f"from pathlib import Path\nPath({str(marker)!r}).touch()\n")
    command = f'"{sys.executable}" "{helper}"'
    if helper_kind == "external":
        _git(project, "config", "diff.external", command)
    elif helper_kind == "textconv":
        (project / ".gitattributes").write_text("*.py diff=hidden\n")
        _git(project, "add", ".gitattributes")
        _git(project, "commit", "-qm", "attributes")
        _git(project, "config", "diff.hidden.textconv", command)
    else:
        _git(project, "config", "core.fsmonitor", command)
    head = _git(project, "rev-parse", "HEAD")
    target = project / "tensilelite" / "__init__.py"
    with target.open("a") as stream:
        stream.write("# changed\n")
    root = project if owned else _copy_project(project / "copied")

    revision = _RESOLVER["resolve"](root, {})

    assert not marker.exists()
    if owned:
        assert revision.startswith(f"{head}.dirty.")
        with target.open("a") as stream:
            stream.write("# changed again\n")
        assert _RESOLVER["resolve"](root, {}) != revision
    else:
        assert revision is None


def test_diff_presentation_does_not_change_the_revision(project):
    (project / "tensilelite" / "__init__.py").write_bytes(b"one\n\x00two\n")
    expected = _RESOLVER["resolve"](project, {})
    for key, value in [("diff.noprefix", "true"), ("diff.mnemonicprefix", "true"),
                       ("diff.algorithm", "histogram"), ("diff.context", "20"),
                       ("color.ui", "always"), ("core.quotePath", "false")]:
        _git(project, "config", key, value)
        assert _RESOLVER["resolve"](project, {}) == expected


@pytest.mark.parametrize("change", ["size", "mtime"])
def test_untracked_metadata_changes_the_revision_without_reading_contents(project, monkeypatch, change):
    path = project / "new.py"
    path.write_bytes(b"first")
    first_stat = path.lstat()
    first = _RESOLVER["resolve"](project, {})
    if change == "size":
        path.write_bytes(b"longer contents")
        os.utime(path, ns=(first_stat.st_atime_ns, first_stat.st_mtime_ns))
    else:
        # Two seconds also works on filesystems with coarse mtime resolution.
        os.utime(path, ns=(first_stat.st_atime_ns, first_stat.st_mtime_ns + 2_000_000_000))
        assert path.lstat().st_mtime_ns != first_stat.st_mtime_ns

    original_open = Path.open

    def no_untracked_reads(self, *args, **kwargs):
        if self == path:
            pytest.fail("resolver read untracked contents")
        return original_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", no_untracked_reads)
    second = _RESOLVER["resolve"](project, {})
    assert second != first
    assert _RESOLVER["resolve"](project, {}) == second


def test_untracked_same_size_and_mtime_is_an_accepted_collision(project):
    path = project / "new.py"
    path.write_bytes(b"first")
    before = path.lstat()
    first = _RESOLVER["resolve"](project, {})
    path.write_bytes(b"other")
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert path.lstat().st_mtime_ns == before.st_mtime_ns
    assert _RESOLVER["resolve"](project, {}) == first


def test_untracked_mtime_uses_integer_nanoseconds(project, monkeypatch):
    path = project / "new.py"
    path.write_bytes(b"first")
    original_lstat = Path.lstat
    timestamp = 1_700_000_000_123_456_789

    class Metadata:
        st_mode = stat.S_IFREG | 0o644
        st_size = 5

        @property
        def st_mtime_ns(self):
            return timestamp

        @property
        def st_mtime(self):
            pytest.fail("resolver used floating-point mtime")

    monkeypatch.setattr(Path, "lstat", lambda self: Metadata() if self == path else original_lstat(self))
    first = _RESOLVER["resolve"](project, {})
    timestamp += 1
    assert _RESOLVER["resolve"](project, {}) != first


@pytest.mark.parametrize("change", ["content", "addition", "deletion", "mode", "symlink"])
def test_tracked_change_records_are_stable_across_staging(project, change):
    head = _git(project, "rev-parse", "HEAD")
    path = project / "tensilelite" / "__init__.py"
    if change == "content":
        path.write_bytes(b"binary\0change\n")
    elif change == "addition":
        path = project / "new tracked file.py"
        path.write_text("NEW = True\n")
        _git(project, "add", str(path))
    elif change == "deletion":
        path.unlink()
    elif change == "mode":
        if _git(project, "config", "core.filemode") != "true":
            pytest.skip("filesystem does not track executable modes")
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
    else:
        path.unlink()
        try:
            path.symlink_to("_source_revision.py")
        except OSError as error:
            pytest.skip(f"filesystem does not support symlinks: {error}")

    first = _RESOLVER["resolve"](project, {})
    assert first.startswith(f"{head}.dirty.")
    assert _RESOLVER["resolve"](project, {}) == first
    _git(project, "add", "-A")
    assert _RESOLVER["resolve"](project, {}) == first


def test_untracked_symlink_does_not_follow_its_target(project, tmp_path):
    target = tmp_path / "outside"
    target.write_text("original\n")
    alias = project / "untracked-link"
    try:
        alias.symlink_to(target)
    except OSError as error:
        pytest.skip(f"filesystem does not support symlinks: {error}")
    first = _RESOLVER["resolve"](project, {})
    target.write_text("different target contents\n")
    assert _RESOLVER["resolve"](project, {}) == first
    target.unlink()
    assert _RESOLVER["resolve"](project, {}) == first


def test_gitlink_fingerprint_includes_nested_changes(project):
    nested = project / "nested"
    nested.mkdir()
    _git(nested, "init", "-q")
    source = nested / "source.cpp"
    source.write_text("int original;\n")
    _git(nested, "add", "-A")
    _git(nested, "commit", "-qm", "nested initial")
    _git(project, "add", "nested")
    _git(project, "commit", "-qm", "gitlink")
    head = _git(project, "rev-parse", "HEAD")
    assert _RESOLVER["resolve"](project, {}) == head
    source.write_text("int first_change;\n")
    first = _RESOLVER["resolve"](project, {})
    assert first.startswith(f"{head}.dirty.")
    source.write_text("int second_change;\n")
    second = _RESOLVER["resolve"](project, {})
    assert second != first
    _git(nested, "commit", "-qam", "nested next")
    third = _RESOLVER["resolve"](project, {})
    assert third != second
    _git(project, "add", "nested")
    assert _RESOLVER["resolve"](project, {}) == third


def test_uninitialized_gitlink_uses_the_index_object(project):
    (project / "missing-submodule").mkdir()
    _git(project, "update-index", "--add", "--cacheinfo", f"160000,{_SHA},missing-submodule")
    first = _RESOLVER["resolve"](project, {})
    assert first.startswith(_git(project, "rev-parse", "HEAD") + ".dirty.")
    assert _RESOLVER["resolve"](project, {}) == first
    _git(project, "update-index", "--cacheinfo", f"160000,{'f' * 40},missing-submodule")
    assert _RESOLVER["resolve"](project, {}) != first


def test_dirty_scope_is_the_whole_repository(nested_project):
    """The commit names the whole repository, so changes anywhere in it count."""
    repo, root = nested_project
    head = _git(repo, "rev-parse", "HEAD")
    assert _RESOLVER["resolve"](root, {}) == head

    (root / "tensilelite" / "new_module.py").write_text("VALUE = 1\n")
    inside = _RESOLVER["resolve"](root, {})
    assert inside.startswith(f"{head}.dirty.")
    (root / "tensilelite" / "new_module.py").unlink()

    (repo / "shared" / "untracked.cpp").write_text("int untracked();\n")
    outside = _RESOLVER["resolve"](root, {})
    assert outside.startswith(f"{head}.dirty.")
    assert outside != inside
    (repo / "shared" / "untracked.cpp").unlink()
    assert _RESOLVER["resolve"](root, {}) == head

    with open(repo / "shared" / "library.cpp", "a") as stream:
        stream.write("int changed();\n")
    assert _RESOLVER["resolve"](root, {}).startswith(f"{head}.dirty.")


def test_change_outside_the_project_marks_the_wheel_dirty(nested_project, tmp_path):
    repo, root = nested_project
    head = _git(repo, "rev-parse", "HEAD")
    (repo / "shared" / "untracked.cpp").write_text("int untracked();\n")

    wheel = _pip_wheel(root, tmp_path / "out")

    assert _version_of(wheel) == f"5.0.0+g{head}.dirty"
    assert _stamped_revision(_wheel_stamp(wheel)[0]) == _RESOLVER["resolve"](root, {})


def test_tree_inside_another_checkout_has_no_revision(tmp_path):
    outer = tmp_path / "outer"
    outer.mkdir()
    _git(outer, "init", "-q")
    (outer / "README").write_text("unrelated repository\n")
    _git(outer, "add", "README")
    _git(outer, "commit", "-q", "-m", "outer")
    inner = _copy_project(outer / "vendored" / "tensilelite")

    assert _RESOLVER["resolve"](inner, {}) is None
    assert _RESOLVER["resolve"](inner, {"TENSILELITE_SOURCE_REVISION": _SHA}) == _SHA


def test_tree_without_git_uses_the_explicit_revision(tmp_path):
    root = _copy_project(tmp_path / "plain")
    assert _RESOLVER["resolve"](root, {}) is None
    assert _RESOLVER["resolve"](root, {"TENSILELITE_SOURCE_REVISION": _SHA}) == _SHA
    with pytest.raises(_SourceRevisionError):
        _RESOLVER["resolve"](root, {"TENSILELITE_SOURCE_REVISION": "not-a-sha"})


def test_explicit_revision_must_agree_with_git(project):
    head = _git(project, "rev-parse", "HEAD")
    assert _RESOLVER["resolve"](project, {"TENSILELITE_SOURCE_REVISION": head}) == head

    (project / "tensilelite" / "new_module.py").write_text("VALUE = 1\n")
    # Agreeing on the commit is enough; git still supplies the dirty value.
    dirty = _RESOLVER["resolve"](project, {"TENSILELITE_SOURCE_REVISION": head})
    assert dirty.startswith(f"{head}.dirty.")

    with pytest.raises(_SourceRevisionError, match="different commit"):
        _RESOLVER["resolve"](project, {"TENSILELITE_SOURCE_REVISION": _SHA})


def test_unpacked_sdist_uses_only_its_saved_revision(tmp_path):
    root = _copy_project(tmp_path / "unpacked")
    (root / "PKG-INFO").write_text("Metadata-Version: 2.1\n")
    (root / "tensilelite" / "_build_info.py").write_text(_RESOLVER["render_build_info"](_SHA))

    assert _RESOLVER["resolve"](root, {}) == _SHA
    assert _RESOLVER["resolve"](root, {"TENSILELITE_SOURCE_REVISION": _SHA}) == _SHA
    with pytest.raises(_SourceRevisionError, match="sdist"):
        _RESOLVER["resolve"](root, {"TENSILELITE_SOURCE_REVISION": "f" * 40})


# Builds.


def test_plain_pip_build_ignores_the_rocm_environment(project, tmp_path):
    """A build reads no ROCm installation, whatever the frontend passes or hides."""
    head = _git(project, "rev-parse", "HEAD")
    wheel = _pip_wheel(
        project, tmp_path / "out",
        ROCM_PATH=str(tmp_path / "no-rocm-here"), ROCM_VERSION="not-a-version",
    )

    assert _version_of(wheel) == f"5.0.0+g{head}"
    stamp, record = _wheel_stamp(wheel)
    assert _stamped_revision(stamp) == head
    assert "tensilelite/_build_info.py," in record
    _assert_tree_unchanged(project)


def test_dirty_pip_build_agrees_across_setup_runs(project, tmp_path):
    """pip rejects the wheel if its setup.py runs disagree on the version."""
    head = _git(project, "rev-parse", "HEAD")
    (project / "tensilelite" / "new_module.py").write_text("VALUE = 1\n")
    expected = _RESOLVER["resolve"](project, {})

    wheel = _pip_wheel(project, tmp_path / "out")

    assert _version_of(wheel) == f"5.0.0+g{head}.dirty"
    assert _stamped_revision(_wheel_stamp(wheel)[0]) == expected
    assert _RESOLVER["resolve"](project, {}) == expected


@pytest.mark.parametrize("source_link", [None, "symlink", "hardlink"])
@pytest.mark.parametrize("legacy_tarfile", [False, True], ids=["native", "python-3.10.8"])
def test_wheel_built_from_sdist_keeps_the_revision(project, tmp_path, monkeypatch, legacy_tarfile, source_link):
    if legacy_tarfile:
        # Math CI's Python 3.10.8 has neither data_filter nor the filter keyword.
        # Exercise that interface on newer interpreters while still extracting
        # the real sdist and building a wheel from it.
        extractall = tarfile.TarFile.extractall

        def extractall_without_filter(self, path=".", members=None, *, numeric_owner=False):
            return extractall(self, path=path, members=members, numeric_owner=numeric_owner)

        trusted = getattr(tarfile, "fully_trusted_filter", None)
        if trusted is not None:
            # Python 3.14 defaults to the data_filter that this fixture removes.
            monkeypatch.setattr(tarfile.TarFile, "extraction_filter", staticmethod(trusted))
        monkeypatch.delattr(tarfile, "data_filter", raising=False)
        monkeypatch.setattr(tarfile.TarFile, "extractall", extractall_without_filter)

    alias = project / "tensilelite" / "revision_alias.py"
    original = project / "tensilelite" / "_source_revision.py"
    if source_link:
        try:
            if source_link == "symlink":
                alias.symlink_to(original.name)
            else:
                os.link(original, alias)
        except OSError as error:
            pytest.skip(f"filesystem does not support {source_link}: {error}")
        _git(project, "add", str(alias))
        _git(project, "commit", "-qm", "source link")
    head = _git(project, "rev-parse", "HEAD")
    sdist = _backend(project, "build_sdist", tmp_path / "sdist")
    _assert_tree_unchanged(project)

    with tarfile.open(sdist) as archive:
        # setuptools must dereference source links in the release tree. Keep
        # archives link-free so extraction is equally safe on older Python.
        assert not any(member.issym() or member.islnk() for member in archive.getmembers())
        if source_link:
            member = next(m for m in archive.getmembers() if m.name.endswith("/tensilelite/revision_alias.py"))
            assert member.isfile()
            assert archive.extractfile(member).read() == original.read_bytes()
        _safe_extractall(archive, tmp_path / "unpacked")
    (unpacked,) = (tmp_path / "unpacked").iterdir()
    assert (unpacked / "packaging_backend" / "_tensilelite_build_backend.py").is_file()
    assert _RESOLVER["read_build_info"](unpacked / "tensilelite" / "_build_info.py") == head

    wheel = _backend(unpacked, "build_wheel", tmp_path / "wheel")
    assert _version_of(wheel) == f"5.0.0+g{head}"
    assert _stamped_revision(_wheel_stamp(wheel)[0]) == head


def test_new_commit_after_an_sdist_build_uses_the_new_commit(project, tmp_path):
    _backend(project, "build_sdist", tmp_path / "sdist")
    with open(project / "tensilelite" / "__init__.py", "a") as stream:
        stream.write("# next commit\n")
    _git(project, "commit", "-q", "-am", "next")
    head = _git(project, "rev-parse", "HEAD")

    wheel = _pip_wheel(project, tmp_path / "out")

    assert _version_of(wheel) == f"5.0.0+g{head}"
    assert _stamped_revision(_wheel_stamp(wheel)[0]) == head


def test_editable_build_carries_no_stamp(project, tmp_path):
    wheel = _backend(project, "build_editable", tmp_path / "editable")

    assert _wheel_stamp(wheel)[0] is None
    _assert_tree_unchanged(project)


@pytest.mark.parametrize("git_source", [False, True], ids=["archive", "git"])
@pytest.mark.parametrize("mode", [None, "strict"], ids=["default", "strict"])
def test_pip_editable_install_rejects_manual_source_revision(project, tmp_path, git_source, mode):
    source = project if git_source else _copy_project(tmp_path / "archive")
    # Even a revision agreeing with Git must be rejected for an editable install.
    revision = _git(source, "rev-parse", "HEAD") if git_source else _SHA
    installed = tmp_path / "installed"
    result = _pip_editable(source, installed, mode, TENSILELITE_SOURCE_REVISION=revision)

    assert result.returncode != 0, result.stdout + result.stderr
    assert "TENSILELITE_SOURCE_REVISION is not supported for editable installs" in (
        result.stdout + result.stderr
    )
    assert not list(installed.glob("*.dist-info"))


@pytest.mark.parametrize("git_source", [False, True], ids=["archive", "git"])
@pytest.mark.parametrize("mode", [None, "strict"], ids=["default", "strict"])
@pytest.mark.parametrize("override", [None, ""], ids=["unset", "empty"])
def test_pip_editable_install_without_override_preserves_identity(
    project, tmp_path, git_source, mode, override
):
    source = project if git_source else _copy_project(tmp_path / "archive")
    expected = "5.0.0"
    if git_source:
        expected += "+g" + _git(source, "rev-parse", "HEAD")
    installed = tmp_path / "installed"
    environment = {} if override is None else {"TENSILELITE_SOURCE_REVISION": override}
    result = _pip_editable(source, installed, mode, **environment)

    assert result.returncode == 0, result.stdout + result.stderr
    (dist_info,) = installed.glob("*.dist-info")
    distribution = metadata.Distribution.at(dist_info)
    assert distribution.version == expected
    assert not (source / "tensilelite" / "_build_info.py").exists()
    assert not (installed / "tensilelite" / "_build_info.py").exists()
    if git_source:
        _assert_tree_unchanged(source)


@pytest.mark.parametrize("revision", [_SHA, "invalid"], ids=["valid", "malformed"])
@pytest.mark.parametrize("hook", [
    "get_requires_for_build_editable", "prepare_metadata_for_build_editable", "build_editable",
])
def test_editable_hooks_reject_manual_revision_before_creating_metadata(tmp_path, hook, revision):
    source = _copy_project(tmp_path / "archive")
    output = tmp_path / "output"
    output.mkdir()
    result = subprocess.run(
        [sys.executable, "-c",
         "import sys; sys.path.insert(0, 'packaging_backend'); "
         "import _tensilelite_build_backend as backend; "
         "getattr(backend, sys.argv[1])(None if sys.argv[1].startswith('get_requires') "
         "else sys.argv[2])", hook, str(output)],
        cwd=source, env=_build_env(TENSILELITE_SOURCE_REVISION=revision),
        capture_output=True, text=True,
    )

    assert result.returncode != 0
    assert "TENSILELITE_SOURCE_REVISION is not supported for editable installs" in result.stderr
    assert not list(output.iterdir())
    assert not list(source.glob("*.egg-info"))


def test_source_wheel_without_git_preserves_manual_revision(tmp_path):
    source = _copy_project(tmp_path / "archive")
    wheel = _pip_wheel(source, tmp_path / "wheel", TENSILELITE_SOURCE_REVISION=_SHA)

    assert _version_of(wheel) == f"5.0.0+g{_SHA}"
    assert _stamped_revision(_wheel_stamp(wheel)[0]) == _SHA
    with zipfile.ZipFile(wheel) as archive:
        assert not any("_tensilelite_build_backend" in name for name in archive.namelist())


def test_wheels_are_byte_identical_with_source_date_epoch(project, tmp_path):
    epoch = _git(project, "log", "-1", "--format=%ct")
    first = _pip_wheel(project, tmp_path / "first", SOURCE_DATE_EPOCH=epoch)
    second = _pip_wheel(project, tmp_path / "second", SOURCE_DATE_EPOCH=epoch)

    assert first.read_bytes() == second.read_bytes()
