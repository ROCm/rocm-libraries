# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Unit tests for artifact compression and extraction fallbacks in artifact_helpers.py."""

import gzip
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))

import artifact_helpers as AH  # noqa: E402

pytestmark = pytest.mark.unit


def _make_sample_output(root: Path) -> Path:
    out = root / "build_out"
    lib_dir = out / "1_BenchmarkProblems" / "Step0" / "00_Final" / "caches" / "abc123" / "source" / "library"
    lib_dir.mkdir(parents=True)
    (lib_dir.parent.parent / "cache.yaml").write_text("cache: ok\n")
    (lib_dir / "TensileLibrary.co").write_bytes(b"ELF_CODE_OBJECT" * 64)
    (lib_dir / "TensileLibrary.dat.zlib").write_bytes(b"COMPRESSED_LIB" * 32)
    data_dir = out / "1_BenchmarkProblems" / "Step0" / "Data"
    data_dir.mkdir(parents=True)
    (data_dir / "00_Final.yaml").write_text("solutions: [1, 2, 3]\n")
    # Non-whitelisted build-only intermediate that must be excluded.
    (out / "build_tmp.s").write_text("excluded asm\n")
    return out


def _assert_extracted_matches(extracted: Path):
    base = extracted / "1_BenchmarkProblems" / "Step0"
    assert (base / "00_Final" / "caches" / "abc123" / "cache.yaml").read_text() == "cache: ok\n"
    assert (base / "00_Final" / "caches" / "abc123" / "source" / "library" / "TensileLibrary.co").read_bytes() == b"ELF_CODE_OBJECT" * 64
    assert (base / "Data" / "00_Final.yaml").read_text() == "solutions: [1, 2, 3]\n"
    assert not (extracted / "build_tmp.s").exists()


def test_stdlib_gzip_fallback_roundtrip(tmp_path, monkeypatch):
    src = _make_sample_output(tmp_path)
    dest = tmp_path / "artifacts"
    monkeypatch.setattr(AH, "_import_pyzstd", lambda: None)
    monkeypatch.setattr(AH.shutil, "which", lambda cmd: None)

    archive = AH.compress_output(str(src), dest_dir=str(dest), name="cfg")
    assert archive.endswith(".tar.gz")
    assert AH.find_artifact(str(dest), "cfg") == archive

    extracted = tmp_path / "extracted" / "cfg"
    AH.extract_artifact(archive, str(extracted))
    _assert_extracted_matches(extracted)


def test_pigz_fallback_roundtrip(tmp_path, monkeypatch):
    pigz = shutil.which("pigz")
    if pigz is None:
        pytest.skip("pigz CLI not installed")
    src = _make_sample_output(tmp_path)
    dest = tmp_path / "artifacts"
    monkeypatch.setattr(AH, "_import_pyzstd", lambda: None)
    monkeypatch.setattr(AH.shutil, "which", lambda cmd: pigz if cmd == "pigz" else None)

    archive = AH.compress_output(str(src), dest_dir=str(dest), name="cfg")
    assert archive.endswith(".tar.gz")
    assert AH.find_artifact(str(dest), "cfg") == archive

    extracted = tmp_path / "extracted" / "cfg"
    AH.extract_artifact(archive, str(extracted))
    _assert_extracted_matches(extracted)


def test_zstd_cli_fallback_roundtrip(tmp_path, monkeypatch):
    zstd = shutil.which("zstd")
    if zstd is None:
        pytest.skip("zstd CLI not installed")
    src = _make_sample_output(tmp_path)
    dest = tmp_path / "artifacts"
    monkeypatch.setattr(AH, "_import_pyzstd", lambda: None)
    monkeypatch.setattr(AH.shutil, "which", lambda cmd: zstd if cmd == "zstd" else None)

    archive = AH.compress_output(str(src), dest_dir=str(dest), name="cfg")
    assert archive.endswith(".tar.zst")
    assert AH.find_artifact(str(dest), "cfg") == archive

    extracted = tmp_path / "extracted" / "cfg"
    AH.extract_artifact(archive, str(extracted))
    _assert_extracted_matches(extracted)


def test_pyzstd_backend_selected_first_and_removes_stale_sibling(tmp_path, monkeypatch):
    src = _make_sample_output(tmp_path)
    dest = tmp_path / "artifacts"
    dest.mkdir()
    stale_gz = dest / "cfg.tar.gz"
    stale_gz.write_bytes(b"stale")

    seen_options = []

    class _FakeCParam:
        compressionLevel = "compressionLevel"
        nbWorkers = "nbWorkers"

    def _fake_zstd_file(path, mode="rb", level_or_option=None):
        if "w" in mode:
            seen_options.append(level_or_option)
            return gzip.open(path, "wb", compresslevel=1)
        return gzip.open(path, "rb")

    fake_pyzstd = SimpleNamespace(CParameter=_FakeCParam, ZstdFile=_fake_zstd_file)
    monkeypatch.setattr(AH, "_import_pyzstd", lambda: fake_pyzstd)
    monkeypatch.setattr(AH.shutil, "which", lambda cmd: None)

    archive = AH.compress_output(str(src), dest_dir=str(dest), name="cfg")
    assert archive.endswith(".tar.zst")
    assert not stale_gz.exists()
    assert len(seen_options) == 1
    assert seen_options[0]["compressionLevel"] == AH.ARTIFACT_ZSTD_LEVEL
    assert 1 <= seen_options[0]["nbWorkers"] <= AH.ARTIFACT_MAX_THREADS
    assert AH.find_artifact(str(dest), "cfg") == archive

    extracted = tmp_path / "extracted" / "cfg"
    AH.extract_artifact(archive, str(extracted))
    _assert_extracted_matches(extracted)


def test_extract_zst_without_pyzstd_or_zstd_raises(tmp_path, monkeypatch):
    archive = tmp_path / "cfg.tar.zst"
    archive.write_bytes(b"not extracted")
    monkeypatch.setattr(AH, "_import_pyzstd", lambda: None)
    monkeypatch.setattr(AH.shutil, "which", lambda cmd: None)
    with pytest.raises(RuntimeError, match="neither pyzstd nor zstd CLI"):
        AH.extract_artifact(str(archive), str(tmp_path / "out" / "cfg"))


def test_find_artifact_returns_none_when_missing(tmp_path):
    assert AH.find_artifact(str(tmp_path), "missing") is None
