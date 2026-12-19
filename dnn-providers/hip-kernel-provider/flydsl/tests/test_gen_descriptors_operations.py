# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""The `operations` and `operations_match` tags of the FlyDSL engines' UEDs (RFC 0028
§ 2, § 6).

Each engine's UED lists the operation family its graph matcher anchors on
(`OPERATIONS_BY_OP`), states `operations_match` when its matcher accepts only a single
node of that family (`OPERATIONS_MATCH_BY_OP`), and is labelled with the lowest UED
version its members need: 1.2 with `operations`, else 1.1 when slotted, else 1.0. The
emitter runs on synthetic rows, as in test_gen_descriptors_split.py.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

FLYDSL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FLYDSL))
import gen_descriptors as gd  # noqa: E402
from hkp_pack.descriptors import _OPERATIONS, _OPERATIONS_MATCH  # noqa: E402

ARCH = "gfx950"
SHIPPED = FLYDSL.parent / "src/engines/kernel_ingestor_engine/descriptors/FlyDSL"
SLOT_OPS = ("sdpa_bwd_prep", "sdpa_bwd_dkdv", "sdpa_bwd_dq")


@pytest.fixture(autouse=True)
def _no_installed_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Synthetic rows give engine ids no installed model was trained against.
    monkeypatch.setattr(gd, "CONTENT_DIR", tmp_path)


def _entry(op: str, name: str, **knobs) -> gd.KernelEntry:
    record = {
        "name": name,
        "file": f"{name}.hsaco",
        "symbol": f"sym_{name}",
        "dtype": "bf16",
        "priority": 100,
        "knobs": {"head_dim": 64, "block_m": 64, "waves_per_eu": 1, **knobs},
    }
    return gd.KernelEntry(op=op, path=Path("unused"), data=b"", record=record)


def _rdna_ued() -> dict:
    folders = gd.build_documents([_entry("sdpa_rdna", "r0")], ARCH)
    return folders[Path("sdpa_rdna")]["flydsl_sdpa_rdna.ued.json"]


def _split_ued() -> dict:
    rows = [
        _entry(op, f"{op}_a", **({"reduce_symbol": ""} if op == "sdpa_bwd_dq" else {}))
        for op in SLOT_OPS
    ]
    folders = gd.build_documents(rows, ARCH)
    return folders[Path("sdpa_bwd_split")]["flydsl_sdpa_bwd_split.ued.json"]


def _shipped_engine_ops() -> list:
    """Every FlyDSL op the shipped tree holds a UED for, named by its folder."""
    return sorted({path.parent.name for path in SHIPPED.rglob("*.ued.json")})


def test_the_shipped_tree_holds_flydsl_engines():
    assert _shipped_engine_ops(), f"no *.ued.json under {SHIPPED}"


@pytest.mark.parametrize("op", _shipped_engine_ops())
def test_every_shipped_flydsl_engine_has_a_tag(op):
    assert op in gd.OPERATIONS_BY_OP, f"{op} has no OPERATIONS_BY_OP row"


def test_every_tag_is_in_the_vocabulary():
    assert gd.OPERATIONS_BY_OP
    for op, operations in gd.OPERATIONS_BY_OP.items():
        assert operations, op
        assert len(set(operations)) == len(operations), op
        assert set(operations) <= set(_OPERATIONS), op


def test_every_match_row_names_a_tagged_op_and_a_known_value():
    """`operations_match` requires `operations`, so a row for an untagged op would be
    dropped by the loader."""
    assert gd.OPERATIONS_MATCH_BY_OP
    for op, match in gd.OPERATIONS_MATCH_BY_OP.items():
        assert op in gd.OPERATIONS_BY_OP, op
        assert match in _OPERATIONS_MATCH, op


@pytest.mark.parametrize("op", _shipped_engine_ops())
def test_every_shipped_flydsl_engine_states_its_match(op):
    """A regeneration writes what ships: the table's value, or no key."""
    (path,) = [p for p in SHIPPED.rglob("*.ued.json") if p.parent.name == op]
    ued = json.loads(path.read_text(encoding="utf-8"))
    assert ued.get("operations_match") == gd.OPERATIONS_MATCH_BY_OP.get(op)


def test_tag_operations_appends_the_match_after_the_tag():
    ued = {"version": "1.0", "id": "x"}
    gd.tag_operations(ued, "rmsnorm")
    assert ued == {
        "version": "1.2",
        "id": "x",
        "operations": ["rmsnorm"],
        "operations_match": "only",
    }
    assert list(ued)[-2:] == ["operations", "operations_match"]


def test_tag_operations_omits_an_unset_match():
    ued = {"version": "1.0"}
    gd.tag_operations(ued, "sdpa_rdna")
    assert "operations_match" not in ued


def test_a_tagged_unslotted_engine_is_1_2_and_lists_its_tag_last():
    ued = _rdna_ued()
    assert ued["version"] == "1.2"
    assert ued["operations"] == list(gd.OPERATIONS_BY_OP["sdpa_rdna"])
    # Last, after the notes: an edit that appends a role keeps the key where it is.
    assert list(ued)[-1] == "operations"


def test_a_tagged_slotted_engine_is_1_2_and_lists_its_tag_last():
    ued = _split_ued()
    assert ued["version"] == "1.2"
    assert ued["operations"] == list(gd.OPERATIONS_BY_OP["sdpa_bwd_split"])
    assert list(ued)[-1] == "operations"


def test_an_untagged_unslotted_engine_stays_1_0(monkeypatch):
    monkeypatch.setattr(
        gd,
        "OPERATIONS_BY_OP",
        {k: v for k, v in gd.OPERATIONS_BY_OP.items() if k != "sdpa_rdna"},
    )
    ued = _rdna_ued()
    assert ued["version"] == "1.0" and "operations" not in ued


def test_an_untagged_slotted_engine_stays_1_1(monkeypatch):
    monkeypatch.setattr(
        gd,
        "OPERATIONS_BY_OP",
        {k: v for k, v in gd.OPERATIONS_BY_OP.items() if k != "sdpa_bwd_split"},
    )
    ued = _split_ued()
    assert ued["version"] == "1.1" and "operations" not in ued


def test_slot_packs_stay_kdp_1_1():
    rows = [
        _entry(op, f"{op}_a", **({"reduce_symbol": ""} if op == "sdpa_bwd_dq" else {}))
        for op in SLOT_OPS
    ]
    folders = gd.build_documents(rows, ARCH)
    for op in SLOT_OPS:
        kdp = folders[Path(op) / ARCH][f"flydsl_{op}.kdp.json"]
        assert kdp["version"] == "1.1"
