################################################################################
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
################################################################################

import sys
import types
from pathlib import Path

import pytest


def _install_rocisa_stub(monkeypatch):
    # When the rocisa C-extension is not importable (e.g. CI lint job), install
    # a minimal fixture-scoped stub so this module does not pollute sys.modules
    # for the rest of the pytest session.
    try:  # pragma: no cover - environment-dependent
        import rocisa  # noqa: F401
        return
    except ImportError:  # pragma: no cover
        _rocisa_stub = types.ModuleType("rocisa")

        class _RocIsaStub:  # noqa: D401 - test helper
            @staticmethod
            def getInstance():
                return None

        _rocisa_stub.rocIsa = _RocIsaStub
        monkeypatch.setitem(sys.modules, "rocisa", _rocisa_stub)


@pytest.fixture
def validchipid_mod(monkeypatch):
    _install_rocisa_stub(monkeypatch)
    from tensilelite.logic import valid_chip_id

    return valid_chip_id


@pytest.fixture
def validate_chip_id(validchipid_mod):
    return validchipid_mod._validateChipId


@pytest.fixture
def fallback_family(validchipid_mod):
    return validchipid_mod._fallbackFamily


@pytest.fixture
def arch_mod(monkeypatch):
    # Architectures.py uses package-relative imports, so spec_from_file_location
    # is not viable here. The fixture-scoped rocisa stub is sufficient to import
    # it normally without the C-extension.
    _install_rocisa_stub(monkeypatch)
    from tensilelite.Common import Architectures

    return Architectures


def _writeLogicFile(
    path: Path,
    *,
    gfx: str = "gfx950",
    name: str = "gfx950",
    devices: str = "Device 75a0",
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(
            [
                "- MinimumRequiredVersion: 4.33.0",
                f"- {name}",
                f"- {gfx}",
                f"- [{devices}]",
                "",
            ]
        )
    )
    return path


def _baseGfx950Path(tmp_path: Path) -> Path:
    return tmp_path / "gfx950" / "gfx950" / "Equality" / "logic.yaml"


def _variantGfx950Path(tmp_path: Path, chip_id: str = "75a3") -> Path:
    return tmp_path / "gfx950" / f"gfx950_id{chip_id}" / "Equality" / "logic.yaml"


def _malformedVariantGfx950Path(tmp_path: Path, chip_id: str = "75a3") -> Path:
    return tmp_path / "gfx950" / f"gfx950_{chip_id}" / "Equality" / "logic.yaml"


def test_validateChipIdAcceptsBaseDefaultChipId(tmp_path, validate_chip_id):
    logic_file = _writeLogicFile(_baseGfx950Path(tmp_path), devices="Device 75a0")

    assert validate_chip_id(logic_file)


def test_validateChipIdAcceptsVariantChipIdWithFallbackFamily(tmp_path, validate_chip_id):
    logic_file = _writeLogicFile(
        _variantGfx950Path(tmp_path, "75a3"),
        devices="Device 75a3, Device 75a2",
    )

    assert validate_chip_id(logic_file)


def test_validateChipIdRejectsDefaultFallbackChipIdInVariantDirectory(
    tmp_path,
    capsys,
    validate_chip_id,
):
    logic_file = _writeLogicFile(
        _variantGfx950Path(tmp_path, "75a3"),
        devices="Device 75a3, Device 75a2, Device 75a0",
    )

    assert not validate_chip_id(logic_file)
    err = capsys.readouterr().err
    assert "may not declare default fallback chip IDs" in err


def test_validateChipIdRejectsEmptyDeviceList(tmp_path, capsys, validate_chip_id):
    # `- [Device]` (no chip after the keyword) is the only form that yields
    # an empty DeviceIds set without raising in the parser. ValidChipId must
    # surface the specific "must declare at least one Device chip ID" branch.
    logic_file = _baseGfx950Path(tmp_path)
    logic_file.parent.mkdir(parents=True, exist_ok=True)
    logic_file.write_text(
        "\n".join(
            [
                "- MinimumRequiredVersion: 4.33.0",
                "- gfx950",
                "- gfx950",
                "- [Device]",
                "",
            ]
        )
    )

    assert not validate_chip_id(logic_file)
    err = capsys.readouterr().err
    assert "must declare at least one Device chip ID" in err


def test_validateChipIdRejectsMissingDeviceLine(tmp_path, capsys, validate_chip_id):
    # File with no Device line raises LogicFileError in the parser, which
    # ValidChipId must surface via the "Chip ID validation failed" path.
    logic_file = _baseGfx950Path(tmp_path)
    logic_file.parent.mkdir(parents=True, exist_ok=True)
    logic_file.write_text(
        "\n".join(
            [
                "- {MinimumRequiredVersion: 4.33.0}",
                "- gfx950",
                "- gfx950",
                "",
            ]
        )
    )

    assert not validate_chip_id(logic_file)
    err = capsys.readouterr().err
    assert "Chip ID validation failed" in err


def test_validateChipIdRejectsMismatchedChipIdReportsPredicateError(
    tmp_path,
    capsys,
    validate_chip_id,
):
    # 74a0 belongs to gfx942, not gfx950 — _verifyPredicate must reject it.
    logic_file = _writeLogicFile(_baseGfx950Path(tmp_path), devices="Device 74a0")

    assert not validate_chip_id(logic_file)
    err = capsys.readouterr().err
    assert "not associated with gfx950" in err


def test_validateChipIdRejectsUnsupportedChipIdReportsPredicateError(
    tmp_path,
    capsys,
    validate_chip_id,
):
    logic_file = _writeLogicFile(_baseGfx950Path(tmp_path), devices="Device ffff")

    assert not validate_chip_id(logic_file)
    err = capsys.readouterr().err
    assert "device ID not supported" in err


def test_validateChipIdAcceptsSourceChipIdInBaseDirectory(tmp_path, validate_chip_id):
    logic_file = _writeLogicFile(_baseGfx950Path(tmp_path), devices="Device 75a3")

    assert validate_chip_id(logic_file)


def test_validateChipIdAcceptsMixedSourceAndDefaultChipIdsInPlainArchDirectory(
    tmp_path,
    validate_chip_id,
):
    logic_file = _writeLogicFile(
        tmp_path / "gfx950" / "GridBased" / "logic.yaml",
        devices="Device 75a3, Device 75a0",
    )

    assert validate_chip_id(logic_file)


def test_validateChipIdRejectsVariantDirectoryWithoutMatchingChipId(
    tmp_path,
    capsys,
    validate_chip_id,
):
    logic_file = _writeLogicFile(
        _variantGfx950Path(tmp_path, "75a3"),
        devices="Device 75a8",
    )

    assert not validate_chip_id(logic_file)
    err = capsys.readouterr().err
    assert "directory must contain id=75a3" in err


def test_validateChipIdRejectsDefaultChipIdInVariantDirectory(
    tmp_path,
    capsys,
    validate_chip_id,
):
    logic_file = _writeLogicFile(
        _variantGfx950Path(tmp_path, "75a0"),
        devices="Device 75a0",
    )

    assert not validate_chip_id(logic_file)
    err = capsys.readouterr().err
    assert "non-source chip ID" in err


def test_validateChipIdRejectsFallbackChipIdInMalformedVariantDirectory(
    tmp_path,
    capsys,
    validate_chip_id,
):
    logic_file = _writeLogicFile(
        _malformedVariantGfx950Path(tmp_path, "75a3"),
        devices="Device 75a0",
    )

    assert not validate_chip_id(logic_file)
    err = capsys.readouterr().err
    assert "must use gfx950_id<chip> format" in err
    # Offending directory name must be reported so the user can act on it.
    assert "gfx950_75a3" in err


def test_validateChipIdDoesNotRequireChipIdDirectoryForNonGatedArch(tmp_path, validate_chip_id):
    logic_file = _writeLogicFile(
        tmp_path / "aquavanjaram" / "gfx942" / "Equality" / "logic.yaml",
        gfx="gfx942",
        name="aquavanjaram",
        devices="Device 74a0",
    )

    assert validate_chip_id(logic_file)


def test_validateChipIdIgnoresUnsupportedChipIdForNonGatedArch(tmp_path, validate_chip_id):
    logic_file = _writeLogicFile(
        tmp_path / "aquavanjaram" / "gfx942_20cu" / "GridBased" / "logic.yaml",
        gfx="gfx942",
        name="aquavanjaram",
        devices="Device 0050",
    )

    assert validate_chip_id(logic_file)


# ---------------------------------------------------------------------------
# Path-walk: chip-ID directory nearest the file wins, regardless of unrelated
# 'gfx950' segments earlier in the path. Regression coverage for the
# last-match-wins bug in _chipIdDirFromPath.
# ---------------------------------------------------------------------------

def test_validateChipIdResolvesNearestChipIdDirWithEnclosingGfxAncestor(
    tmp_path,
    validate_chip_id,
):
    # Layout: <tmp>/gfx950/checkout/gfx950/gfx950_id75a3/Equality/logic.yaml
    # The inner 'gfx950' must NOT reset the chip-ID dir state and cause the
    # variant directory to be missed.
    logic_file = _writeLogicFile(
        tmp_path / "gfx950" / "checkout" / "gfx950" / "gfx950_id75a3" / "Equality" / "logic.yaml",
        devices="Device 75a3",
    )

    assert validate_chip_id(logic_file, logic_relative_path=logic_file.relative_to(tmp_path))


def test_validateChipIdAcceptsUppercaseHexInYaml(tmp_path, validate_chip_id):
    # Regression: uppercase hex in YAML must canonicalize before predicate
    # check; otherwise gets falsely reported as "device ID not supported".
    logic_file = _writeLogicFile(
        _variantGfx950Path(tmp_path, "75a3"),
        devices="Device 75A3",
    )

    assert validate_chip_id(logic_file)


# ---------------------------------------------------------------------------
# "Test 5" parametrized matrix: every chip-ID-aware arch in the production
# registries must validate cleanly when placed in a representative directory.
# Derived directly from GFX_CHIP_IDS / SUPPORTED_CHIP_ID_FALLBACKS so this
# test stays in sync with the registry.
# ---------------------------------------------------------------------------

def _gated_archs(arch_mod):
    """Archs currently gated by supportsChipIdPredicate (only gfx950 today)."""
    return [
        gfx
        for gfx in arch_mod.GFX_CHIP_IDS
        if arch_mod.supportsChipIdPredicate(gfx)
    ]


def _source_chip_ids(arch_mod, gfx):
    arch_keys = {f"id={cid.lower()}" for cid in arch_mod.GFX_CHIP_IDS[gfx]}
    return [
        cid for cid in arch_mod.GFX_CHIP_IDS[gfx]
        if f"id={cid.lower()}" in arch_mod.SUPPORTED_CHIP_ID_FALLBACKS
        and f"id={cid.lower()}" in arch_keys
    ]


def test_validateChipIdAcceptsAllArchChipIdsInBaseDir(
    tmp_path,
    validate_chip_id,
    arch_mod,
):
    for gfx in _gated_archs(arch_mod):
        for chip_id in arch_mod.GFX_CHIP_IDS[gfx]:
            logic_file = _writeLogicFile(
                tmp_path / gfx / gfx / "Equality" / f"{chip_id}.yaml",
                gfx=gfx,
                name=gfx,
                devices=f"Device {chip_id}",
            )

            assert validate_chip_id(logic_file), (
                f"chip ID {chip_id} should validate in base {gfx} directory"
            )


def test_validateChipIdAcceptsEverySourceChipIdInItsVariantDir(
    tmp_path,
    validate_chip_id,
    arch_mod,
):
    for gfx in _gated_archs(arch_mod):
        for chip_id in _source_chip_ids(arch_mod, gfx):
            logic_file = _writeLogicFile(
                tmp_path / gfx / f"{gfx}_id{chip_id}" / "Equality" / "logic.yaml",
                gfx=gfx,
                name=gfx,
                devices=f"Device {chip_id}",
            )

            assert validate_chip_id(logic_file), (
                f"source chip ID {chip_id} should validate in {gfx}_id{chip_id} directory"
            )


def test_validateChipIdSkipsAllNonGatedArchs(tmp_path, validate_chip_id, arch_mod):
    non_gated_archs = [
        gfx
        for gfx in arch_mod.GFX_CHIP_IDS
        if not arch_mod.supportsChipIdPredicate(gfx)
    ]
    assert non_gated_archs

    for gfx in non_gated_archs:
        # Pick any chip ID for the arch — placement rules don't apply to
        # non-gated archs, so the validator must short-circuit to True.
        chip_id = arch_mod.GFX_CHIP_IDS[gfx][0]
        logic_file = _writeLogicFile(
            tmp_path / gfx / gfx / "Equality" / f"{chip_id}.yaml",
            gfx=gfx,
            name=gfx,
            devices=f"Device {chip_id}",
        )

        assert validate_chip_id(logic_file)


# ---------------------------------------------------------------------------
# Direct unit tests for _fallbackFamily — pin the documented behaviour so
# changes to SUPPORTED_CHIP_ID_FALLBACKS or the family-expansion algorithm
# fail loudly here, not silently in placement validation.
# ---------------------------------------------------------------------------

def test_fallbackFamilyForDefaultChipIdIsSingleton(fallback_family):
    # A default chip ID has no entry in SUPPORTED_CHIP_ID_FALLBACKS; its
    # family must be just itself.
    assert fallback_family("id=75a0", "gfx950") == {"id=75a0"}


def test_fallbackFamilyForSourceChipIdIncludesSiblingsAndFallback(
    fallback_family,
    arch_mod,
):
    # All gfx950 source IDs share id=75a0 as their direct fallback. The
    # family expansion is intentionally permissive so a single variant
    # directory can host logic for siblings sharing a fallback root.
    family = fallback_family("id=75a3", "gfx950")
    assert "id=75a3" in family           # the chip itself
    assert "id=75a0" in family           # its direct fallback
    # All other source IDs whose direct fallback is also id=75a0 are siblings.
    expected_siblings = {
        src
        for src, fallbacks in arch_mod.SUPPORTED_CHIP_ID_FALLBACKS.items()
        if "id=75a0" in fallbacks
        and src in {f"id={c.lower()}" for c in arch_mod.GFX_CHIP_IDS["gfx950"]}
    }
    assert expected_siblings.issubset(family)


# ---------------------------------------------------------------------------
# DeviceNames change checks for non-chip-ID architectures (e.g. gfx942).
# ---------------------------------------------------------------------------

def _device_names_doc(arch: str, names: object) -> dict:
    """Build a minimal dict-format logic document.

    Args:
        arch: ``ArchitectureName``.
        names: ``DeviceNames`` value.

    Returns:
        The document mapping.

    Raises:
        None.
    """
    return {"ArchitectureName": arch, "DeviceNames": names}


def _gfx942_doc(*ids: str) -> dict:
    """Build a gfx942 dict document declaring the given device IDs.

    Args:
        *ids: Hex device IDs.

    Returns:
        The document mapping.

    Raises:
        None.
    """
    return _device_names_doc("gfx942", [f"Device {i}" for i in ids])


@pytest.mark.parametrize("ids", [("0049", "0050"), ("0049",), ("74a1",), ("0050", "74A1", "74a0")])
def test_logicDeviceNamesErrors_accepts_listed_ids_in_new_file(
    validchipid_mod: types.ModuleType, ids: tuple[str, ...]
) -> None:
    """Every ID of a new gfx942 file in ``GFX_CHIP_IDS`` or ``GFX_LOGIC_DEVICE_IDS`` passes.

    Args:
        validchipid_mod: ``valid_chip_id`` module fixture.
        ids: Device IDs of the new file.

    Returns:
        None.

    Raises:
        AssertionError: If a listed ID is rejected.
    """
    assert validchipid_mod.logicDeviceNamesErrors(_gfx942_doc(*ids)) == []


def test_logicDeviceNamesErrors_rejects_unlisted_id_in_new_file(
    validchipid_mod: types.ModuleType,
) -> None:
    """An ID that neither list has is an error in a new file.

    Args:
        validchipid_mod: ``valid_chip_id`` module fixture.

    Returns:
        None.

    Raises:
        AssertionError: If the unlisted ID passes or the message is wrong.
    """
    errors = validchipid_mod.logicDeviceNamesErrors(_gfx942_doc("0049", "1234"))
    assert len(errors) == 1
    assert "['1234']" in errors[0] and "GFX_CHIP_IDS" in errors[0]


def test_logicDeviceNamesErrors_rejects_removing_an_id(
    validchipid_mod: types.ModuleType,
) -> None:
    """An edit that drops an ID without replacing it fails.

    Args:
        validchipid_mod: ``valid_chip_id`` module fixture.

    Returns:
        None.

    Raises:
        AssertionError: If the removal passes or the message is wrong.
    """
    base = _gfx942_doc("0049", "0050")
    assert validchipid_mod.logicDeviceNamesErrors(_gfx942_doc("0049"), base) == [
        "gfx942 logic removed DeviceNames ['0050']."
    ]
    assert validchipid_mod.logicDeviceNamesErrors(_device_names_doc("gfx942", None), base)


def test_logicDeviceNamesErrors_checks_replaced_and_added_ids(
    validchipid_mod: types.ModuleType,
) -> None:
    """Replaced or added IDs must be listed; base IDs are not rechecked.

    Args:
        validchipid_mod: ``valid_chip_id`` module fixture.

    Returns:
        None.

    Raises:
        AssertionError: If the verdicts are wrong.
    """
    base = _gfx942_doc("0049", "0050")
    assert validchipid_mod.logicDeviceNamesErrors(_gfx942_doc("74a1", "0050"), base) == []
    errors = validchipid_mod.logicDeviceNamesErrors(_gfx942_doc("1234", "0050"), base)
    assert len(errors) == 1 and "['1234']" in errors[0]

    one = _gfx942_doc("0049")
    assert validchipid_mod.logicDeviceNamesErrors(_gfx942_doc("0049", "74a1"), one) == []
    assert validchipid_mod.logicDeviceNamesErrors(_gfx942_doc("0049", "1234"), one)
    legacy = _gfx942_doc("0049", "1234")
    assert validchipid_mod.logicDeviceNamesErrors(legacy, legacy) == []
    assert validchipid_mod.logicDeviceNamesErrors(_gfx942_doc("0049", "1234", "0050"), legacy) == []


def test_logicDeviceNamesErrors_reads_list_format_and_skips_other_archs(
    validchipid_mod: types.ModuleType,
) -> None:
    """List headers (string or CU dict) are read; chip-ID-aware and unlisted archs pass.

    Args:
        validchipid_mod: ``valid_chip_id`` module fixture.

    Returns:
        None.

    Raises:
        AssertionError: If list headers or skipped archs are mishandled.
    """
    names = ["Device 0049", "Device 0050"]
    assert validchipid_mod.logicDeviceNamesErrors([{}, "aquavanjaram", "gfx942", names]) == []
    cu = {"Architecture": "gfx942", "CUCount": 80}
    assert validchipid_mod.logicDeviceNamesErrors([{}, "aquavanjaram", cu, ["Device 1234"]])
    base = [{}, "aquavanjaram", cu, names]
    assert validchipid_mod.logicDeviceNamesErrors([{}, "aquavanjaram", cu, ["Device 0049"]], base)
    assert validchipid_mod.logicDeviceNamesErrors(_device_names_doc("gfx950", ["Device 1234"])) == []
    assert validchipid_mod.logicDeviceNamesErrors(_device_names_doc("gfx1250", [])) == []
    assert validchipid_mod.logicDeviceNamesErrors(["short"]) == []


def test_logic_change_errors_reports_device_name_errors(
    validchipid_mod: types.ModuleType,
) -> None:
    """``logic_change_errors`` runs ``logicDeviceNamesErrors`` with the base revision.

    Args:
        validchipid_mod: ``valid_chip_id`` module fixture.

    Returns:
        None.

    Raises:
        AssertionError: If an error is missed or an old gap is reported.
    """
    import tensilelite.logic.valid_logic_change as change

    rel = f"projects/hipblaslt/library/{change._LOGIC_MARK}aquavanjaram/gfx942/Equality/x.yaml"
    both = _gfx942_doc("0049", "0050")
    one = _gfx942_doc("0049")
    removed = "gfx942 logic removed DeviceNames ['0050']."
    assert removed in change.logic_change_errors(rel, one, both, False)
    assert removed not in change.logic_change_errors(rel, one, one, False)
    bad = _gfx942_doc("1234")
    assert any("['1234']" in e for e in change.logic_change_errors(rel, bad, None, True))
    assert change.file_errors(rel, both) == change.library_shape_errors(both, rel)
