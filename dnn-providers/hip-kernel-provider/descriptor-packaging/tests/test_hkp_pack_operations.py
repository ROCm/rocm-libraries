# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The UED `operations` and `operations_match` keys (RFC 0028 § 2) at pack time.

The loader (`DescriptorLoader.hpp` parseEngineDescriptor, `OperationFamily.hpp`) is the
authority. The packer refuses what the loader drops, with the same first message and in
the same check order (`operations`: version, type, empty, unknown, duplicate; then
`operations_match`: version, `operations` present, type, empty, value), so the shared
corpus under `projects/hipdnn/plugin_sdk/tests/ingestor/ued_fixtures/operations_*.json`,
which the loader's tests also run, is read from the source tree and decided here as
well.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pytest

from hkp_pack.descriptors import (
    Descriptor,
    _OPERATIONS,
    _validate_shape,
    load_flat_input,
)
from hkp_pack.errors import HkpPackError
from pack_helpers import GENERIC_TARGETS, run_pipeline

pytestmark = pytest.mark.quick

_REPO_ROOT = Path(__file__).resolve().parents[4]
_PLUGIN_SDK = _REPO_ROOT / "projects/hipdnn/plugin_sdk"
_OPERATION_FAMILY_HEADER = (
    _PLUGIN_SDK / "include/hipdnn_plugin_sdk/ingestor/OperationFamily.hpp"
)
_SHARED_CORPUS = _PLUGIN_SDK / "tests/ingestor/ued_fixtures"
_SLOTTED_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "slotted"
#: The checks against the shared corpus and OperationFamily.hpp need the hipDNN plugin
#: SDK source tree beside the provider; a checkout without it skips them. A tree that
#: has the SDK but lost the corpus or the header still fails.
_needs_plugin_sdk = pytest.mark.skipif(
    not _PLUGIN_SDK.is_dir(),
    reason="projects/hipdnn/plugin_sdk is not in this checkout",
)


def _corpus_names():
    return sorted(path.stem for path in _SHARED_CORPUS.glob("operations_*.json"))


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, doc: dict) -> None:
    path.write_bytes((json.dumps(doc, indent=2) + "\n").encode("utf-8"))


def _validate_ued_alone(tmp_path: Path, doc: dict) -> None:
    """The per-file checks of one UED, the stage the loader's parseEngineDescriptor
    runs: references to other descriptors are not resolved, as the shared corpus
    names KMDs that exist nowhere."""
    path = tmp_path / "fixture.ued.json"
    _write(path, doc)
    _validate_shape(Descriptor(path=path, doc=doc), tmp_path)


def _main_root_with_ued(tmp_path: Path, main_fixture: Path, edit) -> Path:
    root = tmp_path / "src"
    shutil.copytree(main_fixture, root)
    ued_path = root / "pointwise.ued.json"
    ued = _read(ued_path)
    edit(ued)
    _write(ued_path, ued)
    return root


def _load(root: Path):
    return load_flat_input(root, GENERIC_TARGETS, log=lambda *_: None)


def _ued_named(flat, file_name: str):
    """The UED loaded from `file_name`: the main fixture holds more than one UED."""
    (ued,) = [d for d in flat.by_type("ued") if d.path.name == file_name]
    return ued


# --- The shared loader/packer corpus ---------------------------------------------
@_needs_plugin_sdk
def test_the_shared_corpus_holds_both_verdicts():
    """A corpus that moved, or lost every case of one verdict, would let the
    parameterized check below pass on what remains."""
    names = _corpus_names()
    assert names, f"no operations_*.json under {_SHARED_CORPUS}"
    verdicts = {_read(_SHARED_CORPUS / f"{name}.json")["valid"] for name in names}
    assert verdicts == {True, False}


@_needs_plugin_sdk
@pytest.mark.parametrize("name", _corpus_names())
def test_the_packer_gives_the_loaders_verdict_and_first_message(tmp_path, name):
    fixture = _read(_SHARED_CORPUS / f"{name}.json")
    assert ("error" in fixture) == (not fixture["valid"])

    if fixture["valid"]:
        _validate_ued_alone(tmp_path, fixture["ued"])
        return
    with pytest.raises(HkpPackError) as raised:
        _validate_ued_alone(tmp_path, fixture["ued"])
    assert fixture["error"] in str(raised.value)


# --- The packer's opcode copy ------------------------------------------------------
def _sdk_operation_families() -> list:
    """`OPERATION_FAMILIES` of OperationFamily.hpp as (opcode, NodeAttributes arm) rows,
    in table order."""
    text = _OPERATION_FAMILY_HEADER.read_text(encoding="utf-8")
    body = text[text.index("OPERATION_FAMILIES{{") :]
    body = body[: body.index("}};")]
    return re.findall(
        r'\{"([a-z_0-9]+)",\s*hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::'
        r"([A-Za-z_0-9]+)\}",
        body,
    )


@_needs_plugin_sdk
def test_the_header_table_parses():
    """The parse below would compare an empty list with an empty copy and pass."""
    rows = _sdk_operation_families()
    assert rows
    assert len({opcode for opcode, _ in rows}) == len(rows)


@_needs_plugin_sdk
def test_the_packer_opcodes_equal_the_sdk_table():
    """The packer and OperationFamily.hpp accept the same opcodes, in table order."""
    assert list(_OPERATIONS) == [opcode for opcode, _ in _sdk_operation_families()]


# --- Version rule (RFC 0028 § 2.2) and the rest of the bundle -------------------------
def test_a_1_2_ued_with_operations_loads(tmp_path, main_fixture):
    root = _main_root_with_ued(
        tmp_path,
        main_fixture,
        lambda ued: ued.update(version="1.2", operations=["pointwise"]),
    )

    assert _ued_named(_load(root), "pointwise.ued.json").doc["operations"] == [
        "pointwise"
    ]


def test_a_1_2_ued_without_operations_loads(tmp_path, main_fixture):
    """1.2 admits the key; it does not require it."""
    _load(
        _main_root_with_ued(
            tmp_path, main_fixture, lambda ued: ued.update(version="1.2")
        )
    )


@pytest.mark.parametrize("version", ["1.0", "1.1"])
def test_an_untagged_ued_below_1_2_still_loads(tmp_path, main_fixture, version):
    _load(
        _main_root_with_ued(
            tmp_path, main_fixture, lambda ued: ued.update(version=version)
        )
    )


@pytest.mark.parametrize("version", ["1.0", "1.1"])
def test_a_ued_below_1_2_using_operations_is_refused(tmp_path, main_fixture, version):
    root = _main_root_with_ued(
        tmp_path,
        main_fixture,
        lambda ued: ued.update(version=version, operations=["pointwise"]),
    )

    with pytest.raises(
        HkpPackError,
        match=rf"UED pointwise.ued.json declares version {re.escape(version)} but uses "
        r"'operations'; 'operations' requires version 1.2",
    ):
        _load(root)


@pytest.mark.parametrize(
    "key, value, version",
    [
        ("operations", ["pointwise"], "1.3"),
        ("operations", ["pointwise"], "2.2"),
        ("operations_match", "only", "2.0"),
    ],
)
def test_a_ued_above_the_newest_minor_using_the_keys_is_refused(
    tmp_path, key, value, version
):
    """The loader's versionIsSupported skips a UED above its newest minor, so a tagged
    file declaring more is refused rather than packed and silently dropped at load.
    `operations_match` alone reaches its version check before the `operations`
    presence check."""
    doc = {
        "version": version,
        "id": "0e0e5a7c-3b1d-4e6f-9a2b-7c8d9e0f1a2b",
        "name": "ued_fixture:operations_newer_version",
        "metadata": "0f0e5a7c-3b1d-4e6f-9a2b-7c8d9e0f1a2b",
        key: value,
    }

    with pytest.raises(
        HkpPackError,
        match=rf"UED fixture.ued.json declares version {re.escape(version)} but uses "
        rf"'{key}'; this packer supports '{key}' only at version 1.2",
    ):
        _validate_ued_alone(tmp_path, doc)


@pytest.mark.parametrize(
    "value", ["pointwise", {"pointwise": True}, ["pointwise", 7], [None]]
)
def test_operations_must_be_an_array_of_strings(tmp_path, value):
    """The loader's optionalStringArray, checked after the version and before the
    empty list."""
    doc = {
        "version": "1.2",
        "id": "0a0e5a7c-3b1d-4e6f-9a2b-7c8d9e0f1a2b",
        "name": "ued_fixture:operations_type",
        "metadata": "0b0e5a7c-3b1d-4e6f-9a2b-7c8d9e0f1a2b",
        "operations": value,
    }

    with pytest.raises(
        HkpPackError,
        match=r"key 'operations' in UED fixture.ued.json must be an array of strings",
    ):
        _validate_ued_alone(tmp_path, doc)


def test_every_opcode_of_the_vocabulary_is_admitted(tmp_path, main_fixture):
    """No tag/pattern consistency check (RFC 0028 § 2.4 is not built): any opcode of
    the vocabulary packs on any engine."""
    assert _OPERATIONS
    _load(
        _main_root_with_ued(
            tmp_path,
            main_fixture,
            lambda ued: ued.update(version="1.2", operations=list(_OPERATIONS)),
        )
    )


# --- operations_match (#17371 PW-ONLY) -----------------------------------------------
@pytest.mark.parametrize("value", [True, ["only"], {"only": True}])
def test_operations_match_must_be_a_string(tmp_path, value):
    """The shared corpus pins a number (`operations_match_not_string.json`); a boolean,
    an array and an object take the same type check and the same message."""
    doc = {
        "version": "1.2",
        "id": "0c0e5a7c-3b1d-4e6f-9a2b-7c8d9e0f1a2b",
        "name": "ued_fixture:operations_match_type",
        "metadata": "0d0e5a7c-3b1d-4e6f-9a2b-7c8d9e0f1a2b",
        "operations": ["pointwise"],
        "operations_match": value,
    }

    with pytest.raises(
        HkpPackError,
        match=r"key 'operations_match' in UED fixture.ued.json must be a string",
    ):
        _validate_ued_alone(tmp_path, doc)


@pytest.mark.parametrize("match", ["any", "only"])
def test_a_1_2_ued_with_operations_match_loads(tmp_path, main_fixture, match):
    root = _main_root_with_ued(
        tmp_path,
        main_fixture,
        lambda ued: ued.update(
            version="1.2", operations=["pointwise"], operations_match=match
        ),
    )

    ued = _ued_named(_load(root), "pointwise.ued.json")
    assert ued.doc["operations_match"] == match


def test_operations_and_operations_match_ship_unchanged(tmp_path, rocm_kpack_dir):
    """A UED is copied into the shard byte for byte, so both keys reach the loader
    as authored."""
    root = tmp_path / "src"
    shutil.copytree(_SLOTTED_FIXTURE, root)
    ued_path = root / "fixture.ued.json"
    ued = _read(ued_path)
    ued.update(version="1.2", operations=["sdpa_bwd"], operations_match="only")
    _write(ued_path, ued)

    run_pipeline(
        source_root=root,
        arches=["gfx942"],
        out_root=tmp_path / "out",
        hip_compiler="hip-compiler-not-invoked",
        rocm_kpack_dir=rocm_kpack_dir,
        inter_root=tmp_path / "inter",
        source_label="operations-test",
    )

    shipped = tmp_path / "out" / "gfx942" / "fixture.ued.json"
    assert shipped.read_bytes() == ued_path.read_bytes()
    packed = _read(shipped)
    assert (packed["operations"], packed["operations_match"]) == (["sdpa_bwd"], "only")
