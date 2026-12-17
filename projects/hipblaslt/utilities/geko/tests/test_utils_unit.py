# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from geko import utils


def test_get_utc_timestamp_and_sha256(tmp_path: Path) -> None:
    p = tmp_path / "f.txt"
    p.write_text("abc")
    ts = utils.get_utc_timestamp()
    assert "T" in ts
    assert utils.compute_file_sha256(p) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_run_silent_command_raises_on_nonzero(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Proc:
        returncode = 1

        def communicate(self):
            return "", "bad"

    monkeypatch.setattr(utils.subprocess, "Popen", lambda *_a, **_k: _Proc())
    with pytest.raises(ValueError, match="bad"):
        utils.run_silent_command(["x"])


def test_rocm_subprocess_env_adds_rocm_bins_to_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    root = tmp_path / "rocm-custom"
    original_bin = str(Path("/usr/bin"))
    monkeypatch.setenv("ROCM_PATH", str(root))
    monkeypatch.setenv("PATH", original_bin)

    env = utils._rocm_subprocess_env()

    assert env["ROCM_PATH"] == str(root)
    assert env["PATH"].split(os.pathsep) == [
        *(str(root / entry) for entry in ("bin", "hip/bin", "llvm/bin")),
        original_bin,
    ]


def test_rocm_subprocess_env_defaults_rocm_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ROCM_PATH", raising=False)

    env = utils._rocm_subprocess_env()

    assert env["ROCM_PATH"] == "/opt/rocm"
    assert str(Path("/opt/rocm") / "bin") in env["PATH"].split(os.pathsep)


def test_rocm_subprocess_env_resolves_relative_root_before_changing_cwd(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ROCM_PATH", "custom")
    assert utils._rocm_subprocess_env()["ROCM_PATH"] == str(tmp_path / "custom")


def test_run_silent_command_uses_rocm_env_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = {}

    class _Proc:
        returncode = 0

        def communicate(self):
            return "", ""

    def _fake_popen(cmd, stdout=None, stderr=None, cwd=None, text=None, env=None):
        captured["env"] = env
        return _Proc()

    monkeypatch.setattr(utils.subprocess, "Popen", _fake_popen)
    monkeypatch.setattr(utils, "_rocm_subprocess_env", lambda: {"SENTINEL": "1"})

    utils.run_silent_command(["x"])

    assert captured["env"] == {"SENTINEL": "1"}


def test_run_silent_command_uses_explicit_env_when_given(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = {}

    class _Proc:
        returncode = 0

        def communicate(self):
            return "", ""

    def _fake_popen(cmd, stdout=None, stderr=None, cwd=None, text=None, env=None):
        captured["env"] = env
        return _Proc()

    monkeypatch.setattr(utils.subprocess, "Popen", _fake_popen)

    utils.run_silent_command(["x"], env={"CUSTOM": "1"})

    assert captured["env"] == {"CUSTOM": "1"}


def test_parse_devices_variants_and_errors() -> None:
    out = utils.parse_devices("0,1,1")
    assert set(out) == {0, 1}

    out2 = utils.parse_devices([2, 3])
    assert out2 == [2, 3]

    with pytest.raises(ValueError, match="Error parsing devices"):
        utils.parse_devices("x,y")

    with pytest.raises(ValueError, match="not supported"):
        utils.parse_devices(1.5)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Need at least 1 device"):
        utils.parse_devices([])


def test_build_tensilelite_client_missing_hip_path_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        utils.build_tensilelite_client(tmp_path / "missing")


def test_require_tensilelite_checkout_needs_installed_package(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "_tensilelite_client_binding", None)
    with pytest.raises(ImportError, match="pip install -e") as exc:
        utils.require_tensilelite_checkout(tmp_path)
    assert str(tmp_path / "tensilelite") in str(exc.value)


@pytest.mark.parametrize("editable,other_checkout", [(True, False), (True, True), (False, False)])
def test_require_tensilelite_checkout_checks_package_identity(monkeypatch, tmp_path, editable, other_checkout):
    root = tmp_path / "tensilelite"
    actual = tmp_path / "other" / "tensilelite" if other_checkout else root
    installation = SimpleNamespace(editable=editable, source_root=actual, package_dir=actual / "tensilelite")
    binding = SimpleNamespace(ClientBindingError=RuntimeError, current_installation=lambda: installation)
    monkeypatch.setitem(sys.modules, "_tensilelite_client_binding", binding)

    if editable and not other_checkout:
        assert utils.require_tensilelite_checkout(tmp_path) is installation
    else:
        with pytest.raises(ImportError, match="selected hipBLASLt checkout"):
            utils.require_tensilelite_checkout(tmp_path)


@pytest.mark.parametrize("origin", ["local editable", "local wheel", "published", "other checkout", "shadow"])
def test_require_tuning_checkout_checks_known_rocisa_source(monkeypatch, tmp_path, origin):
    monkeypatch.setattr(utils, "require_tensilelite_checkout", lambda _: None)
    source = tmp_path / "tensilelite" / "rocisa"
    installed = tmp_path / "site-packages" / "rocisa" / "__init__.py"
    active = installed
    files = ("rocisa/__init__.py",)
    if origin == "published":
        direct_url = None
    else:
        if origin == "other checkout":
            source = tmp_path / "other" / "tensilelite" / "rocisa"
        elif origin == "local editable":
            files = ()
            active = source / "rocisa" / "__init__.py"
        elif origin == "shadow":
            active = tmp_path / "other" / "rocisa" / "__init__.py"
        direct_url = json.dumps({
            "url": source.as_uri(), "dir_info": {"editable": True} if origin == "local editable" else {}
        })
    monkeypatch.setattr(utils, "find_spec", lambda _: SimpleNamespace(origin=str(active)))
    monkeypatch.setattr(
        utils.metadata, "distribution", lambda _: SimpleNamespace(
            read_text=lambda _: direct_url, files=files, locate_file=lambda _: installed
        )
    )
    if origin == "other checkout":
        with pytest.raises(ImportError, match="using rocisa installed from"):
            utils.require_tuning_checkout(tmp_path)
    elif origin == "shadow":
        with pytest.raises(ImportError, match="does not match the installed package"):
            utils.require_tuning_checkout(tmp_path)
    else:
        utils.require_tuning_checkout(tmp_path)


def test_client_cache_distinguishes_therock_nightlies(tmp_path):
    source = Path(utils.__file__).resolve().parents[3] / "tensilelite"
    if not (source / "tensilelite" / "_build_rocm.py").is_file():
        pytest.skip("requires a TensileLite checkout next to GEKO")
    (tmp_path / ".info").mkdir()
    (tmp_path / ".info" / "version").write_text("7.12.0")
    manifest = tmp_path / "share" / "therock" / "therock_manifest.json"
    manifest.parent.mkdir(parents=True)
    env = {**os.environ, "ROCM_PATH": str(tmp_path)}
    manifest.write_text(json.dumps({"rocm_package_version": "7.12.0a20261216"}))
    one = utils._client_build_rocm(source, env)
    manifest.write_text(json.dumps({"rocm_package_version": "7.12.0a20261217"}))
    two = utils._client_build_rocm(source, env)
    assert one == "7.12.0a20261216 full"
    assert two == "7.12.0a20261217 full"


def test_build_tensilelite_client_raises_without_invoke(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    hip = tmp_path / "hip"
    (hip / "tensilelite").mkdir(parents=True)

    monkeypatch.setattr(utils, "find_spec", lambda _n: None)
    monkeypatch.setattr(utils, "run_silent_command", lambda *_a, **_k: None)

    with pytest.raises(RuntimeError, match="invoke"):
        utils.build_tensilelite_client(hip, build_dir=tmp_path / "b")


@pytest.fixture(params=["tensilelite-client", "tensilelite-client.exe"])
def client_filename(request, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Model the path returned by the checkout's Linux and Windows build tasks."""
    name = request.param

    def _client_path(cmd, *, cwd, env, text):
        assert cmd[:-1] == [utils.sys.executable, "-m", "invoke", "client-path", "--build-dir"]
        assert Path(cwd).name == "tensilelite"
        assert env["ROCM_PATH"]
        assert text is True
        return str(Path(cmd[-1]) / "tensilelite" / "client" / name) + "\n"

    monkeypatch.setattr(utils.subprocess, "check_output", _client_path)

    def rocm_identity(cmd, **_):
        assert Path(cmd[1]).name == "_build_rocm.py"
        version = (Path(cmd[2]) / ".info" / "version").read_text()
        return SimpleNamespace(returncode=0, stdout=f"{version} base\n")

    monkeypatch.setattr(utils.subprocess, "run", rocm_identity)
    monkeypatch.setattr(
        utils, "require_tensilelite_checkout", lambda _: SimpleNamespace(source_revision="revision")
    )
    rocm = tmp_path / "rocm"
    (rocm / ".info").mkdir(parents=True)
    (rocm / ".info" / "version").write_text("1")
    monkeypatch.setenv("ROCM_PATH", str(rocm))
    return name


def test_build_tensilelite_client_build_and_cached_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, client_filename: str
) -> None:
    hip = tmp_path / "hip"
    tensile = hip / "tensilelite"
    tensile.mkdir(parents=True)

    build_dir = tmp_path / "build with spaces"
    client = build_dir / "tensilelite" / "client" / client_filename
    hash_file = build_dir / "hash.txt"
    client.parent.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(utils, "find_spec", lambda _n: object())

    calls = []

    def _fake_run(cmd, cwd=None, env=None):
        calls.append((cmd, cwd, env))
        if cmd[2:4] == ["invoke", "build-client"]:
            client.parent.mkdir(parents=True, exist_ok=True)
            client.write_text("bin\n")
        elif cmd[2] == "tensilelite_configure_client":
            assert client.is_file()

    monkeypatch.setattr(utils, "run_silent_command", _fake_run)

    out1 = utils.build_tensilelite_client(hip, build_dir=build_dir, gpu_targets="gfx942")
    assert out1 == client
    assert hash_file.is_file()

    out2 = utils.build_tensilelite_client(hip, build_dir=build_dir, gpu_targets="gfx942")
    assert out2 == client
    build = [
        sys.executable, "-m", "invoke", "build-client", "--build-dir", str(build_dir), "--gpu-targets", "gfx942"
    ]
    bind = [
        utils.sys.executable,
        "-m",
        "tensilelite_configure_client",
        "--check-client",
        str(client),
        "--expect-build-rocm",
        "1 base",
    ]
    assert [cmd for cmd, _, _ in calls] == [build, bind, bind]
    assert calls[0][1] == tensile
    assert calls[0][2] == calls[1][2] == calls[2][2]
    assert calls[0][2]["ROCM_PATH"]


@pytest.mark.parametrize("change", ["revision", "unknown revision", "target", "ROCm root", "ROCm version"])
def test_client_cache_rebuilds_after_build_inputs_change(monkeypatch, tmp_path, client_filename, change):
    hip = tmp_path / "hip"
    (hip / "tensilelite").mkdir(parents=True)
    build = tmp_path / "build"
    client = build / "tensilelite" / "client" / client_filename
    installation = SimpleNamespace(source_revision="rev1")
    monkeypatch.setattr(utils, "require_tensilelite_checkout", lambda _: installation)
    monkeypatch.setattr(utils, "find_spec", lambda _: object())

    builds = []

    def run(cmd, **_):
        if cmd[2:4] == ["invoke", "build-client"]:
            builds.append(cmd)
            client.parent.mkdir(parents=True)
            client.touch()

    monkeypatch.setattr(utils, "run_silent_command", run)
    utils.build_tensilelite_client(hip, build, "gfx942")

    target = "gfx942"
    if change == "revision":
        installation.source_revision = "rev2"
    elif change == "unknown revision":
        installation.source_revision = None
    elif change == "target":
        target = "gfx950"
    elif change == "ROCm root":
        new_root = tmp_path / "new-rocm"
        (new_root / ".info").mkdir(parents=True)
        (new_root / ".info" / "version").write_text("1")
        monkeypatch.setenv("ROCM_PATH", str(new_root))
    else:
        (Path(os.environ["ROCM_PATH"]) / ".info" / "version").write_text("2")

    utils.build_tensilelite_client(hip, build, target)
    assert len(builds) == 2
    assert (build / "hash.txt").is_file() == (change != "unknown revision")


def test_client_cache_invalidated_until_binding_succeeds(monkeypatch, tmp_path, client_filename):
    hip = tmp_path / "hip"
    (hip / "tensilelite").mkdir(parents=True)
    build = tmp_path / "build"
    client = build / "tensilelite" / "client" / client_filename
    monkeypatch.setattr(utils, "find_spec", lambda _: object())
    calls = []
    fail_binding = False

    def run(cmd, **_):
        if cmd[2:4] == ["invoke", "build-client"]:
            calls.append("build")
            client.parent.mkdir(parents=True)
            client.touch()
        else:
            calls.append("bind")
            if fail_binding:
                raise ValueError("invalid client")

    monkeypatch.setattr(utils, "run_silent_command", run)
    utils.build_tensilelite_client(hip, build, "gfx942")
    fail_binding = True
    with pytest.raises(ValueError, match="invalid client"):
        utils.build_tensilelite_client(hip, build, "gfx942")
    assert calls == ["build", "bind", "bind", "build", "bind"]
    assert not (build / "hash.txt").exists()

    fail_binding = False
    utils.build_tensilelite_client(hip, build, "gfx942")
    assert calls[-2:] == ["build", "bind"]
    assert (build / "hash.txt").is_file()


def test_build_tensilelite_client_passes_gpu_targets(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, client_filename: str
) -> None:
    hip = tmp_path / "hip"
    tensile = hip / "tensilelite"
    tensile.mkdir(parents=True)

    build_dir = tmp_path / "build"
    client = build_dir / "tensilelite" / "client" / client_filename

    monkeypatch.setattr(utils, "find_spec", lambda _n: object())

    captured = {}

    def _fake_run(cmd, cwd=None, env=None):
        if cmd[2:4] == ["invoke", "build-client"]:
            captured["cmd"] = cmd
        client.parent.mkdir(parents=True, exist_ok=True)
        client.write_text("bin\n")

    monkeypatch.setattr(utils, "run_silent_command", _fake_run)

    utils.build_tensilelite_client(hip, build_dir=build_dir, gpu_targets="gfx950")

    assert "--gpu-targets" in captured["cmd"]
    assert "gfx950" in captured["cmd"]


def test_build_tensilelite_client_omits_gpu_targets_when_not_given(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, client_filename: str
) -> None:
    hip = tmp_path / "hip"
    tensile = hip / "tensilelite"
    tensile.mkdir(parents=True)

    build_dir = tmp_path / "build"
    client = build_dir / "tensilelite" / "client" / client_filename

    monkeypatch.setattr(utils, "find_spec", lambda _n: object())

    captured = {}

    def _fake_run(cmd, cwd=None, env=None):
        if cmd[2:4] == ["invoke", "build-client"]:
            captured["cmd"] = cmd
        client.parent.mkdir(parents=True, exist_ok=True)
        client.write_text("bin\n")

    monkeypatch.setattr(utils, "run_silent_command", _fake_run)

    utils.build_tensilelite_client(hip, build_dir=build_dir)

    assert "--gpu-targets" not in captured["cmd"]
    assert not (build_dir / "hash.txt").exists()
