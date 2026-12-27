# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Vendor sync filtering and lock verification (CPU only, synthetic source trees)."""

import json

import pytest
import sync


def _make_source(root):
    files = {
        "LICENSE": "MIT\n",
        "modules/flash/tests/aotriton_flash.py": "# replaced\n",
        "modules/flash/tests/test_lazy_tensor.py": "# excluded lazy\n",
        "modules/flash/tests/test_pyaotriton_binding.py": "# excluded binding\n",
        "modules/flash/tests/test_forward.py": "# kept test\n",
        "python/pytest-gpu-lease/pytest_gpu_lease/__init__.py": "# kept plugin\n",
    }
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    return root


def _patch_sync(monkeypatch, tmp_path):
    vendor = tmp_path / "vendor"
    lock = tmp_path / "vendor.lock.json"
    monkeypatch.setattr(sync, "VENDOR", vendor)
    monkeypatch.setattr(sync, "LOCK", lock)
    monkeypatch.setattr(
        sync,
        "_git",
        lambda source, *args: "" if args[0] == "status" else "4285e50f1c\n",
    )
    monkeypatch.setattr(
        sync,
        "collection_counts",
        lambda: {"0": {"default": 10, "forward": 20}},
    )
    return vendor, lock


def test_source_files_filters_replaced_and_excluded(tmp_path):
    source = _make_source(tmp_path / "src")
    rels = sync.source_files(source)
    assert sync.REPLACED not in rels
    for excluded in sync.EXCLUDED:
        assert excluded not in rels
    assert rels == [
        "modules/flash/tests/test_forward.py",
        "python/pytest-gpu-lease/pytest_gpu_lease/__init__.py",
        "LICENSE",
    ]


def test_copy_omits_excluded_and_records_lock(monkeypatch, tmp_path):
    source = _make_source(tmp_path / "src")
    vendor, lock = _patch_sync(monkeypatch, tmp_path)

    sync.copy(source)

    assert not (vendor / sync.REPLACED).exists()
    for excluded in sync.EXCLUDED:
        assert not (vendor / excluded).exists()
    assert (vendor / "modules/flash/tests/test_forward.py").exists()

    data = json.loads(lock.read_text())
    assert data["pin"] == "4285e50f1c"
    assert data["replaced"] == sync.REPLACED
    assert data["excluded"] == list(sync.EXCLUDED)
    assert sorted(data["files"]) == [
        "LICENSE",
        "modules/flash/tests/test_forward.py",
        "python/pytest-gpu-lease/pytest_gpu_lease/__init__.py",
    ]
    assert sync.check(collect=False) == 0


@pytest.mark.parametrize("excluded_rel", sync.EXCLUDED)
def test_check_fails_when_excluded_file_is_present(
    monkeypatch, tmp_path, capsys, excluded_rel
):
    source = _make_source(tmp_path / "src")
    vendor, _ = _patch_sync(monkeypatch, tmp_path)
    sync.copy(source)

    bad = vendor / excluded_rel
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_text("# should not be here\n")

    assert sync.check(collect=False) == 1
    out = capsys.readouterr().out
    assert f"FAIL excluded file present: {excluded_rel}" in out
