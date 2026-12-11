# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Regression checks for TensileLite's distributable package metadata."""

import configparser
import os
import re
import runpy
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

from common.artifact_helpers import _safe_extractall
from packaging.requirements import Requirement

pytestmark = pytest.mark.unit

_PROJECT_ROOT = Path(__file__).resolve().parents[4]
_STAGER = _PROJECT_ROOT / "scripts/stage_release_source.py"


def test_ci_bootstrap_requirements_include_invoke():
    """Math CI installs requirements.txt before calling invoke build-client."""
    requirements = [
        Requirement(line)
        for line in (_PROJECT_ROOT / "requirements.txt")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    assert any(
        requirement.name.lower() == "invoke" and requirement.marker is None
        for requirement in requirements
    ), "Math CI's source-build bootstrap must install Invoke unconditionally"


def _isolated_source(tmp_path):
    destination = tmp_path / "source"
    runpy.run_path(str(_STAGER))["stage_source"](_PROJECT_ROOT, destination)
    return destination


def test_wheel_metadata_does_not_require_unpublished_rocisa(tmp_path, monkeypatch):
    """rocisa is currently provisioned from source, not resolved by pip."""
    source_root = _isolated_source(tmp_path)
    # The build reads no ROCm installation; these must not change the version.
    monkeypatch.setenv("ROCM_VERSION", "7.2.4")
    monkeypatch.setenv("ROCM_PATH", str(tmp_path / "no-rocm-here"))
    monkeypatch.delenv("TENSILELITE_SOURCE_REVISION", raising=False)

    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "--no-build-isolation",
            "--no-deps",
            "--wheel-dir",
            str(tmp_path),
            ".",
        ],
        cwd=source_root,
        check=True,
        capture_output=True,
        text=True,
    )

    wheel = next(tmp_path.glob("*.whl"))
    with zipfile.ZipFile(wheel) as archive:
        archived_names = set(archive.namelist())
        metadata = archive.read(
            next(
                name
                for name in archive.namelist()
                if name.endswith(".dist-info/METADATA")
            )
        ).decode("utf-8")
        entry_points = archive.read(
            next(
                name
                for name in archive.namelist()
                if name.endswith(".dist-info/entry_points.txt")
            )
        ).decode("utf-8")

    component_version = (source_root / "VERSION").read_text(encoding="utf-8").strip()
    version = re.search(r"^Version: (.+)$", metadata, re.MULTILINE).group(1)
    # A source build is a development build: labelled with the commit when git
    # knows it, unlabelled otherwise. It never claims a ROCm release.
    assert re.fullmatch(
        re.escape(component_version) + r"(\+g[0-9a-f]{40}(\.dirty)?)?", version
    ), version
    runtime_requirements = {
        Requirement(line.removeprefix("Requires-Dist: ")).name.lower()
        for line in metadata.splitlines()
        if line.startswith("Requires-Dist: ")
    }
    assert "rocisa" not in runtime_requirements
    assert "invoke" not in runtime_requirements

    parsed_entry_points = configparser.ConfigParser()
    parsed_entry_points.optionxform = str
    parsed_entry_points.read_string(entry_points)
    assert dict(parsed_entry_points["console_scripts"]) == {
        "tensilelite": "tensilelite_cli:main",
        "Tensile": "tensilelite.run:main",
        "TensileCreateLibrary": "tensilelite.create_library:main",
        "TensileGetPath": "tensilelite:PrintTensileRoot",
        "TensileBenchmarkCluster": "tensilelite.benchmark_cluster:main",
        "TensileRetuneLibrary": "tensilelite.retune_library:main",
        "tensilelite-configure-client": "tensilelite_configure_client:main",
    }
    assert "_tensilelite_client_binding.py" in archived_names
    assert "tensilelite_cli.py" in archived_names
    assert "tensilelite_configure_client.py" in archived_names
    assert "tensilelite_verify_stinky_elf_text.py" in archived_names
    _check_installed_elf_verifier(wheel, tmp_path)


def _check_installed_elf_verifier(wheel, tmp_path):
    # An ELF host with a compiler and GNU readelf can exercise the packaged
    # command on a real object. The wheel metadata is still checked everywhere.
    cc, readelf = shutil.which("cc"), shutil.which("readelf")
    if sys.platform != "linux" or cc is None or readelf is None:
        return
    env_dir = tmp_path / "venv"
    python = env_dir / "bin/python"
    subprocess.run([sys.executable, "-m", "venv", str(env_dir)], check=True)
    subprocess.run(
        [str(python), "-m", "pip", "install", "--no-deps", "--no-index", str(wheel)],
        check=True,
        capture_output=True,
        text=True,
    )
    asm, obj = tmp_path / "host.s", tmp_path / "host.o"
    subprocess.run(
        [cc, "-c", "-x", "assembler", "-o", str(obj), "-"],
        input=".text\n.byte 0\n",
        text=True,
        check=True,
    )
    host_bin = tmp_path / "host-bin"
    host_bin.mkdir()
    (host_bin / "readelf").symlink_to(Path(readelf).resolve())
    env = {
        "PATH": str(host_bin),
        "ROCM_PATH": str(tmp_path / "not-a-rocm-install"),
    }

    cli = str(env_dir / "bin/tensilelite")
    assert not (env_dir / "bin/TensileVerifyStinkyElfText").exists()

    def run(*command):
        return subprocess.run(
            command, cwd=tmp_path, env=env, capture_output=True, text=True
        )

    command = (cli, "verify-stinky-elf-text")
    help_result = run(*command, "--help")
    assert help_result.returncode == 0, help_result.stderr
    assert "usage: tensilelite verify-stinky-elf-text" in help_result.stdout

    for marker, expected_status, expected_message in (
        (1, 0, "OK STINKY_TOTAL_INST_BYTES=1"),
        (2, 1, "MISMATCH STINKY_TOTAL_INST_BYTES=2"),
    ):
        asm.write_text(f"# STINKY_TOTAL_INST_BYTES: {marker}\n", encoding="utf-8")
        result = run(*command, str(asm), str(obj))
        assert result.returncode == expected_status, result.stderr
        assert expected_message in result.stdout + result.stderr

    missing = run(*command, str(asm), str(tmp_path / "missing.o"))
    assert missing.returncode == 2, missing.stderr
    assert "missing file" in missing.stderr

    generator = run(cli, "create-library", "--help")
    assert generator.returncode != 0
    assert "ROCm installation not found" in generator.stderr
    assert "explicit ROCM_PATH" in generator.stderr


def _pip_wheel(source, out, env):
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "--no-build-isolation",
            "--no-deps",
            "--disable-pip-version-check",
            "--wheel-dir",
            str(out),
            str(source),
        ],
        cwd=source,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    (wheel,) = Path(out).glob("*.whl")
    return wheel


def _clean_env(**extra):
    env = {
        key: value
        for key, value in os.environ.items()
        if key
        not in ("TENSILELITE_ROCM_VERSION", "ROCM_PATH", "TENSILELITE_SOURCE_REVISION")
    }
    env.update(extra)
    return env


def test_explicit_rocm_identity_labels_the_wheel_and_keeps_the_source_root_clean(
    tmp_path,
):
    source_root = _isolated_source(tmp_path)
    sha = "0123456789abcdef0123456789abcdef01234567"

    wheel = _pip_wheel(
        source_root,
        tmp_path / "out",
        _clean_env(
            TENSILELITE_ROCM_VERSION="7.12.0rc1", TENSILELITE_SOURCE_REVISION=sha
        ),
    )

    assert wheel.name == "tensilelite-5.0.0+rocm7.12.0rc1-py3-none-any.whl"
    with zipfile.ZipFile(wheel) as archive:
        assert (
            f"SOURCE_REVISION = {sha!r}"
            in archive.read("tensilelite/_build_info.py").decode()
        )
    assert not (source_root / "tensilelite.egg-info").exists()


def test_sdist_keeps_its_rocm_identity_when_built_into_a_wheel(tmp_path):
    source_root = _isolated_source(tmp_path)
    sha = "0123456789abcdef0123456789abcdef01234567"
    sdist_dir = tmp_path / "sdist"
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from setuptools import build_meta; build_meta.build_sdist(sys.argv[1])",
            str(sdist_dir),
        ],
        cwd=source_root,
        env=_clean_env(
            TENSILELITE_ROCM_VERSION="7.12.0", TENSILELITE_SOURCE_REVISION=sha
        ),
        check=True,
        capture_output=True,
        text=True,
    )
    (sdist,) = sdist_dir.glob("*.tar.gz")
    assert sdist.name == "tensilelite-5.0.0+rocm7.12.0.tar.gz"
    with tarfile.open(sdist) as archive:
        _safe_extractall(archive, tmp_path / "unpacked")
    (unpacked,) = (tmp_path / "unpacked").iterdir()

    wheel = _pip_wheel(unpacked, tmp_path / "wheel", _clean_env())
    assert wheel.name == "tensilelite-5.0.0+rocm7.12.0-py3-none-any.whl"

    mismatch = subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "--no-build-isolation",
            "--no-deps",
            "--wheel-dir",
            str(tmp_path / "other"),
            str(unpacked),
        ],
        env=_clean_env(TENSILELITE_ROCM_VERSION="7.13.0"),
        capture_output=True,
        text=True,
    )
    assert mismatch.returncode != 0
    assert (
        "this sdist was made as 5.0.0+rocm7.12.0" in mismatch.stdout + mismatch.stderr
    )


def test_removed_source_autobuild_option_is_not_referenced():
    paths = (
        _PROJECT_ROOT.parent / "CMakeLists.txt",
        _PROJECT_ROOT.parent / "README.md",
        _PROJECT_ROOT / "README.md",
        _PROJECT_ROOT / "AGENTS_reference.md",
    )

    for path in paths:
        text = path.read_text(encoding="utf-8")
        assert "TENSILELITE_ENABLE_AUTOBUILD" not in text, path
        assert "--rebuild-rocisa" not in text, path

    launcher_docs = (_PROJECT_ROOT / "README.md", _PROJECT_ROOT / "AGENTS_reference.md")
    for path in launcher_docs:
        text = path.read_text(encoding="utf-8")
        for retired_name in (
            "TENSILE_BIN",
            "DEVELOP_MODE",
            "Tensile.sh",
            "Tensile.bat",
        ):
            assert retired_name not in text, path

    rocisa_docs = (
        _PROJECT_ROOT / "rocisa/README.md",
        _PROJECT_ROOT / "rocisa/pyproject.toml",
    )
    for path in rocisa_docs:
        text = path.read_text(encoding="utf-8")
        assert "--no-rebuild-on-import" not in text, path
        assert "--rebuild-on-import" not in text, path
        assert "SKBUILD_EDITABLE_REBUILD" not in text, path
        assert "editable.rebuild" not in text, path
