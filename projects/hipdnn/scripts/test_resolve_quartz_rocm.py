# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Unit tests for projects/hipdnn/scripts/resolve_quartz_rocm.py."""

from __future__ import annotations

import http.client
import importlib.util
import json
from pathlib import Path
import sys
import urllib.error
import pytest

_SCRIPT_PATH = Path(__file__).resolve().parent / "resolve_quartz_rocm.py"
_SPEC = importlib.util.spec_from_file_location("resolve_quartz_rocm", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
resolve_quartz_rocm = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = resolve_quartz_rocm
_SPEC.loader.exec_module(resolve_quartz_rocm)

import read_status_json  # noqa: E402


def _status_doc(
    day: str,
    *,
    platform: str = "linux",
    arch: str = "gfx94X-dcgpu",
    architectures: list[str] | None = None,
    build_status: str = "success",
    test_status: str | None = "success",
    wheels_url: str | None = "https://nightly.repo.amd.com/rocm/whl-next/",
    tarballs_url: str | None = "https://nightly.repo.amd.com/rocm/core/tarball/",
    schema_version: str = "2.3",
    rocm_version: str | None = None,
    therock_commit: str = "abcdef1234567890abcdef1234567890abcdef12",
) -> read_status_json.StatusDocument:
    urls: dict[str, str] = {}
    if wheels_url is not None:
        urls["wheels"] = wheels_url
    if tarballs_url is not None:
        urls["tarballs"] = tarballs_url
    doc = {
        "schema_version": schema_version,
        "build_date": day,
        "rocm_version": rocm_version or f"10.3.0a{day}",
        "therock_commit": therock_commit,
        "summary": {
            platform: {
                "architectures": (
                    architectures if architectures is not None else [arch]
                ),
                "rocm": {"build": {"status": build_status}},
                "urls": urls,
            }
        },
        "pipelines": {"rocm": {"test": {platform: {}}}},
    }
    if test_status is not None:
        doc["pipelines"]["rocm"]["test"][platform][arch] = {"status": test_status}
    return read_status_json.StatusDocument(doc)


def _fake_loader(
    docs: dict[str, read_status_json.StatusDocument | None | Exception],
):
    def load(url: str) -> read_status_json.StatusDocument | None:
        for suffix, val in docs.items():
            if url.endswith(suffix):
                if isinstance(val, Exception):
                    raise val
                return val
        return None

    return load


def test_gpu_target_to_quartz_arch_mappings() -> None:
    assert resolve_quartz_rocm.gpu_target_to_quartz_arch("gfx942") == "gfx94X-dcgpu"
    assert resolve_quartz_rocm.gpu_target_to_quartz_arch("gfx950") == "gfx950-dcgpu"
    assert resolve_quartz_rocm.gpu_target_to_quartz_arch("gfx1151") == "gfx1151"
    assert resolve_quartz_rocm.gpu_target_to_quartz_arch("gfx1151-all") == "gfx1151"
    assert resolve_quartz_rocm.gpu_target_to_quartz_arch("gfx90a") == "gfx90a"
    assert resolve_quartz_rocm.gpu_target_to_quartz_arch("gfx1100-all") == "gfx110X-all"
    assert resolve_quartz_rocm.gpu_target_to_quartz_arch("gfx110X-all") == "gfx110X-all"
    assert resolve_quartz_rocm.gpu_target_to_quartz_arch("gfx1200") == "gfx120X-all"
    assert resolve_quartz_rocm.gpu_target_to_quartz_arch("gfx1201") == "gfx120X-all"
    assert resolve_quartz_rocm.gpu_target_to_quartz_arch("gfx1250") == "gfx125X-dcgpu"
    assert resolve_quartz_rocm.gpu_target_to_quartz_arch("gfx1030") == "gfx103X-all"
    assert resolve_quartz_rocm.gpu_target_to_quartz_arch("gfx1170") == "gfx117X-all"
    # Non-TheRock targets are not mapped into Quartz families.
    assert resolve_quartz_rocm.gpu_target_to_quartz_arch("gfx940") == "gfx940"
    assert resolve_quartz_rocm.gpu_target_to_quartz_arch("gfx941") == "gfx941"
    assert resolve_quartz_rocm.gpu_target_to_quartz_arch("gfx1251") == "gfx1251"


def test_selects_newest_build_passing_nightly_regardless_of_test_status() -> None:
    docs = {
        "latest.json": _status_doc("20261127", build_status="in_progress"),
        "20261126/status.json": _status_doc("20261126", build_status="failure"),
        "20261125/status.json": _status_doc(
            "20261125", build_status="success", test_status="failure"
        ),
    }
    sel = resolve_quartz_rocm.resolve_quartz_rocm(
        platform_name="linux",
        gpu_target="gfx942",
        max_age_days=7,
        loader=_fake_loader(docs),
    )
    assert sel.rocm_version == "10.3.0a20261125"
    assert sel.wheels_url == "https://nightly.repo.amd.com/rocm/whl-next/"
    assert sel.quartz_arch == "gfx94X-dcgpu"
    assert sel.test_status == "failure"
    assert sel.warnings == ()


def test_selects_latest_immediately_when_build_passed() -> None:
    docs = {
        "latest.json": _status_doc("20261127", arch="gfx950-dcgpu", test_status=None),
    }
    sel = resolve_quartz_rocm.resolve_quartz_rocm(
        platform_name="linux",
        gpu_target="gfx950",
        max_age_days=2,
        loader=_fake_loader(docs),
    )
    assert sel.rocm_version == "10.3.0a20261127"
    assert sel.test_status == "untested"


def test_tarballs_and_multiarch_artifact_selection() -> None:
    docs = {
        "latest.json": _status_doc("20261127", wheels_url=None, tarballs_url=None),
        "20261126/status.json": _status_doc(
            "20261126", wheels_url=None, test_status="failure"
        ),
    }
    sel = resolve_quartz_rocm.resolve_quartz_rocm(
        platform_name="linux",
        gpu_target="multiarch",
        artifact="tarballs",
        max_age_days=3,
        loader=_fake_loader(docs),
    )
    assert sel.rocm_version == "10.3.0a20261126"
    assert sel.tarballs_url == "https://nightly.repo.amd.com/rocm/core/tarball/"
    assert sel.quartz_arch == "multiarch"


def test_rejects_nightly_when_arch_absent_from_architectures() -> None:
    docs = {
        "latest.json": _status_doc("20261127", architectures=["gfx90a"]),
    }
    with pytest.raises(resolve_quartz_rocm.QuartzResolutionError):
        resolve_quartz_rocm.resolve_quartz_rocm(
            platform_name="linux",
            gpu_target="gfx942",
            max_age_days=1,
            loader=_fake_loader(docs),
        )


def test_respects_exact_lookback_window_boundary() -> None:
    docs = {
        "latest.json": _status_doc("20261127", build_status="in_progress"),
        "20261126/status.json": None,
        "20261125/status.json": _status_doc("20261125", build_status="success"),
    }
    with pytest.raises(resolve_quartz_rocm.QuartzResolutionError):
        resolve_quartz_rocm.resolve_quartz_rocm(
            platform_name="linux",
            gpu_target="gfx942",
            max_age_days=2,
            loader=_fake_loader(docs),
        )
    sel = resolve_quartz_rocm.resolve_quartz_rocm(
        platform_name="linux",
        gpu_target="gfx942",
        max_age_days=3,
        loader=_fake_loader(docs),
    )
    assert sel.rocm_version == "10.3.0a20261125"


def test_rejects_disallowed_host_and_bad_metadata() -> None:
    docs = {
        "latest.json": _status_doc(
            "20261127", wheels_url="https://evil.example.com/whl/"
        ),
        "20261126/status.json": _status_doc("20261126", rocm_version="10.3.0; rm -rf"),
        "20261125/status.json": _status_doc("20261125", therock_commit="not-a-sha"),
        "20261124/status.json": _status_doc("20261124"),
    }
    sel = resolve_quartz_rocm.resolve_quartz_rocm(
        platform_name="linux",
        gpu_target="gfx942",
        max_age_days=5,
        loader=_fake_loader(docs),
    )
    assert sel.rocm_version == "10.3.0a20261124"


def test_warns_when_newer_day_hits_fetch_error_and_falls_back() -> None:
    docs = {
        "latest.json": _status_doc("20261127", build_status="in_progress"),
        "20261126/status.json": resolve_quartz_rocm.QuartzResolutionError("HTTP 503"),
        "20261125/status.json": _status_doc("20261125"),
    }
    sel = resolve_quartz_rocm.resolve_quartz_rocm(
        platform_name="linux",
        gpu_target="gfx942",
        max_age_days=4,
        loader=_fake_loader(docs),
    )
    assert sel.rocm_version == "10.3.0a20261125"
    assert len(sel.warnings) == 1
    assert "20261126" in sel.warnings[0]


def test_unsupported_schema_fails_fast_without_walking_older_days() -> None:
    docs = {
        "latest.json": read_status_json.UnsupportedSchemaError("major 3 unsupported"),
        "20261126/status.json": _status_doc("20261126"),
    }
    with pytest.raises(resolve_quartz_rocm.QuartzResolutionError, match="major 3"):
        resolve_quartz_rocm.resolve_quartz_rocm(
            platform_name="linux",
            gpu_target="gfx942",
            max_age_days=3,
            loader=_fake_loader(docs),
        )


def test_load_status_with_retries_handles_404_503_and_schema_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(resolve_quartz_rocm.time, "sleep", sleeps.append)

    def raise_404(url: str, timeout: float = 20):
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)

    monkeypatch.setattr(read_status_json, "load_status", raise_404)
    assert resolve_quartz_rocm._load_status_with_retries("https://x", retries=2) is None
    assert sleeps == []

    attempts = 0
    expected = _status_doc("20261127")

    def flaky_503(url: str, timeout: float = 20):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise urllib.error.HTTPError(url, 503, "Unavailable", {}, None)
        return expected

    monkeypatch.setattr(read_status_json, "load_status", flaky_503)
    assert (
        resolve_quartz_rocm._load_status_with_retries("https://x", retries=1)
        is expected
    )
    assert len(sleeps) == 1

    def raise_incomplete(url: str, timeout: float = 20):
        raise http.client.IncompleteRead(b"partial")

    monkeypatch.setattr(read_status_json, "load_status", raise_incomplete)
    with pytest.raises(resolve_quartz_rocm.QuartzResolutionError):
        resolve_quartz_rocm._load_status_with_retries("https://x", retries=0)

    def raise_schema(url: str, timeout: float = 20):
        raise read_status_json.UnsupportedSchemaError("major 99")

    monkeypatch.setattr(read_status_json, "load_status", raise_schema)
    with pytest.raises(read_status_json.UnsupportedSchemaError):
        resolve_quartz_rocm._load_status_with_retries("https://x", retries=2)


def test_write_github_env_rejects_multiline_values(tmp_path: Path) -> None:
    sel = resolve_quartz_rocm.QuartzSelection(
        rocm_version="10.3.0\nINJECT=1",
        wheels_url="https://nightly.repo.amd.com/rocm/whl-next/",
        tarballs_url="",
        build_date="20261127",
        therock_commit="a" * 40,
        quartz_arch="gfx94X-dcgpu",
        test_status="success",
    )
    with pytest.raises(resolve_quartz_rocm.QuartzResolutionError):
        resolve_quartz_rocm._write_github_env(tmp_path / "env", sel)


def test_cli_outputs_github_env_version_only_and_warnings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    docs = {
        "latest.json": _status_doc("20261127", build_status="in_progress"),
        "20261126/status.json": resolve_quartz_rocm.QuartzResolutionError("HTTP 503"),
        "20261125/status.json": _status_doc(
            "20261125", platform="windows", arch="gfx1151", test_status="failure"
        ),
    }
    monkeypatch.setattr(
        resolve_quartz_rocm, "_load_status_with_retries", _fake_loader(docs)
    )
    monkeypatch.setenv("GITHUB_ACTIONS", "true")

    env_file = tmp_path / "github_env"
    rc = resolve_quartz_rocm.main(
        [
            "--platform",
            "windows",
            "--gpu-target",
            "gfx1151",
            "--github-env",
            str(env_file),
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert "ROCM_VERSION=10.3.0a20261125" in captured.out
    assert "ROCM_WHEELS_URL=https://nightly.repo.amd.com/rocm/whl-next/" in captured.out
    assert "::warning::" in captured.err
    assert "ROCM_VERSION=10.3.0a20261125" in env_file.read_text(encoding="utf-8")

    rc2 = resolve_quartz_rocm.main(
        ["--platform", "windows", "--gpu-target", "gfx1151", "--version-only"]
    )
    assert rc2 == 0
    assert capsys.readouterr().out.strip() == "10.3.0a20261125"
