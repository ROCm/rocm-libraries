# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""An engine exposes as knobs only performance alternatives, never feature fields.

A UED's ``knobs`` are what a caller may pin and what autotune and the UHD tooling treat
as the variant space. A field the graph fixes (``has_bias``, ``dtype``) is no choice: offering it
would have a caller pin, and a model rank on, a value the graph already decided. The exception is
a graph-determined field that alone tells apart two kernels serving one graph (``head_dim_max``
on the generic tiers of ``sdpa_aiw`` and ``sdpa_rdna``), which ``FORWARD_ALTERNATIVE_KNOBS``
enrols.
``gen_descriptors.py`` classifies every metadata field into one of three sets and
exposes ``TUNING_FIELDS`` plus, for an SDPA op, the graph-determined fields its kernels
differ in while serving the same graph (``ALTERNATIVE_KNOBS``, ``FORWARD_ALTERNATIVE_KNOBS``); these tests hold
the shipped UEDs to that and require the generator to refuse a field it cannot classify. A slotted engine (the SDPA backward
split) is descriptor-only and keeps its knobs per slot, against each slot's own KMD. They
read only the op-level descriptors in git, so they need no ``dvc pull``. They also hold the
``supports_graph_capture`` note to the engines verified capture-safe.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

FLYDSL = Path(__file__).resolve().parents[1]
DESCRIPTORS = FLYDSL.parent / "src/engines/kernel_ingestor_engine/descriptors/FlyDSL"

sys.path.insert(0, str(FLYDSL))
import gen_descriptors  # noqa: E402

pytestmark = pytest.mark.quick

UEDS = sorted(DESCRIPTORS.glob("*/*.ued.json"))


def _entry(op: str, name: str, knobs: dict) -> gen_descriptors.KernelEntry:
    record = {
        "name": name,
        "file": f"{name}.hsaco",
        "symbol": name,
        "dtype": "bf16",
        "priority": 100,
        "knobs": knobs,
    }
    return gen_descriptors.KernelEntry(
        op=op, path=Path("unused"), data=b"", record=record
    )


def test_there_are_engines_to_check() -> None:
    assert UEDS, f"no UEDs under {DESCRIPTORS}"


def _kmd_fields(root: Path, kmd_id: str) -> list[str]:
    """The field names of the KMD @p kmd_id, wherever under @p root it sits."""
    for path in root.rglob("*.kmd.json"):
        kmd = json.loads(path.read_text(encoding="utf-8"))
        if kmd["id"] == kmd_id:
            return [f["name"] for f in kmd["fields"]]
    raise AssertionError(f"no KMD {kmd_id} under {root}")


def _knob_owners(
    ued: dict, ued_dir: Path, root: Path
) -> list[tuple[str, str, list, list]]:
    """(label, op, declared knobs, the KMD's fields) for each owner of knobs in a UED.

    An unslotted engine owns its knobs and sits beside its KMD. A slotted engine is
    descriptor-only: each slot owns its knobs and names its own KMD, which sits in the
    slot's content folder.
    """
    if "slots" not in ued:
        kmd = json.loads(next(ued_dir.glob("*.kmd.json")).read_text(encoding="utf-8"))
        return [
            ("engine", ued_dir.name, ued["knobs"], [f["name"] for f in kmd["fields"]])
        ]
    return [
        (
            f"slot {slot['name']}",
            f"sdpa_bwd_{slot['name']}",
            slot.get("knobs", []),
            _kmd_fields(root, slot["metadata"]),
        )
        for slot in ued["slots"]
    ]


def _assert_exposes_exactly_tuning_fields(ued_path: Path, root: Path) -> None:
    ued = json.loads(ued_path.read_text(encoding="utf-8"))
    for label, op, knobs, fields in _knob_owners(ued, ued_path.parent, root):
        expected = gen_descriptors.knob_fields(op, fields)
        alternatives = gen_descriptors.alternative_knobs(op)
        assert knobs == expected, label
        assert (
            not set(knobs) & gen_descriptors.GRAPH_DETERMINED_FIELDS - alternatives
        ), label


@pytest.mark.parametrize("ued_path", UEDS, ids=lambda p: p.parent.name)
def test_an_engine_exposes_exactly_its_tuning_fields(ued_path: Path) -> None:
    _assert_exposes_exactly_tuning_fields(ued_path, DESCRIPTORS)


def _split_tree(tmp_path: Path) -> Path:
    """The split engine's descriptors as the generator derives them from synthetic rows."""
    rows = [
        _entry(op, f"{op}_x", {"head_dim": 64, "block_m": 64, "has_bias": 1, **extra})
        for op, extra in (
            ("sdpa_bwd_prep", {}),
            ("sdpa_bwd_dkdv", {"waves_per_eu": 2}),
            ("sdpa_bwd_dq", {"role_order": "auto", "reduce_symbol": ""}),
        )
    ]
    # Built against tmp_path, still empty: synthetic rows fingerprint their own engine id, and
    # the shipped content files its trained models under the real one.
    gen_descriptors._write(
        tmp_path, gen_descriptors.build_documents(rows, "gfx950", tmp_path)
    )
    return tmp_path


def test_a_slotted_engine_exposes_exactly_each_slots_tuning_fields(
    tmp_path: Path,
) -> None:
    root = _split_tree(tmp_path)
    ued_path = root / "sdpa_bwd_split" / "flydsl_sdpa_bwd_split.ued.json"
    # The engine is descriptor-only: no KMD beside it, so the per-slot KMDs are found
    # by id in the slots' own folders, and each slot's schema differs.
    assert not list(ued_path.parent.glob("*.kmd.json"))
    _assert_exposes_exactly_tuning_fields(ued_path, root)
    knobs = {
        slot["name"]: slot["knobs"]
        for slot in json.loads(ued_path.read_text(encoding="utf-8"))["slots"]
    }
    # head_dim is an alternative of every slot (their tiles overlap).
    assert knobs == {
        "prep": ["head_dim", "block_m", "vec_tail"],
        "dkdv": ["head_dim", "block_m", "waves_per_eu", "bwd_policy", "split_q"],
        "dq": ["head_dim", "block_m", "role_order", "bwd_policy", "split_kv"],
    }


def test_a_slot_that_exposes_a_graph_determined_field_is_caught(tmp_path: Path) -> None:
    root = _split_tree(tmp_path)
    ued_path = root / "sdpa_bwd_split" / "flydsl_sdpa_bwd_split.ued.json"
    ued = json.loads(ued_path.read_text(encoding="utf-8"))
    ued["slots"][2]["knobs"].append("reduce_symbol")
    ued_path.write_text(json.dumps(ued), encoding="utf-8")
    with pytest.raises(AssertionError, match="slot dq"):
        _assert_exposes_exactly_tuning_fields(ued_path, root)


_BASE_FEATURE_FIELDS = frozenset(
    {"dtype", "causal", "has_dropout", "has_bias", "reduce_symbol", "sink"}
)


def test_the_alternative_knobs_are_graph_determined_alternatives_never_feature_fields() -> (
    None
):
    for op, fields in gen_descriptors.ALTERNATIVE_KNOBS.items():
        assert op.startswith("sdpa_bwd_"), op
        assert fields <= gen_descriptors.GRAPH_DETERMINED_FIELDS, op
        assert not fields & _BASE_FEATURE_FIELDS, op


def test_the_forward_alternative_knobs_are_graph_determined_alternatives_of_the_forward_engines() -> (
    None
):
    features = _BASE_FEATURE_FIELDS | {"bias_f32", "bias_q", "has_sink", "v_mask"}
    assert set(gen_descriptors.FORWARD_ALTERNATIVE_KNOBS) == {
        "sdpa_aiw",
        "sdpa_cdna",
        "sdpa_cdna_dualwave",
        "sdpa_gfx1250",
        "sdpa_gfx1250_prefill",
        "sdpa_rdna",
        "sdpa_rdna_decode",
    }
    for op, fields in gen_descriptors.FORWARD_ALTERNATIVE_KNOBS.items():
        assert fields <= gen_descriptors.GRAPH_DETERMINED_FIELDS, op
        assert not fields & features, op
        assert not fields & gen_descriptors.TUNING_FIELDS, op


def test_the_three_field_sets_are_disjoint() -> None:
    graph = gen_descriptors.GRAPH_DETERMINED_FIELDS
    selection = gen_descriptors.SELECTION_FIELDS
    tuning = gen_descriptors.TUNING_FIELDS
    assert not graph & selection
    assert not graph & tuning
    assert not selection & tuning


def test_an_unclassified_field_is_refused() -> None:
    with pytest.raises(gen_descriptors.HkpPackError, match="'new_flag'.*found in none"):
        gen_descriptors._fields_for_op(
            [_entry("sdpa_rdna", "sdpa_rdna_x", {"block_m": 64, "new_flag": 1})],
            "gfx1201",
        )


def test_the_prep_schema_holds_vec_tail_whether_or_not_a_row_spells_it() -> None:
    """The KMD of an op is one for every arch: a prep row of an arch that never sets ``vec_tail`` leaves it out and reads the default."""
    row = {"head_dim": 64, "sink": 0, "grid": "g"}
    plain = gen_descriptors._fields_for_op(
        [_entry("sdpa_bwd_prep", "a", row)], "gfx950"
    )
    spelled = gen_descriptors._fields_for_op(
        [
            _entry("sdpa_bwd_prep", "a", row),
            _entry("sdpa_bwd_prep", "b", {**row, "vec_tail": 1}),
        ],
        "gfx950",
    )
    assert (
        list(plain)
        == list(spelled)
        == ["dtype", "head_dim", "sink", "vec_tail", "grid"]
    )
    kmd = gen_descriptors.OpDescriptors(
        "sdpa_bwd_prep", plain, ued="split-engine-id"
    )._documents()
    (fields,) = (d["fields"] for n, d in kmd.items() if n.endswith(".kmd.json"))
    assert {f["name"]: f.get("default_value") for f in fields}["vec_tail"] == -1


def test_a_row_may_leave_out_only_a_knob_that_has_a_default() -> None:
    with pytest.raises(gen_descriptors.HkpPackError, match="one op is one schema"):
        gen_descriptors._fields_for_op(
            [
                _entry("sdpa_bwd_prep", "a", {"head_dim": 64, "sink": 0}),
                _entry("sdpa_bwd_prep", "b", {"head_dim": 64}),
            ],
            "gfx950",
        )


def test_a_field_in_two_sets_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        gen_descriptors, "TUNING_FIELDS", gen_descriptors.TUNING_FIELDS | {"has_bias"}
    )
    with pytest.raises(gen_descriptors.HkpPackError, match="'has_bias'.*exactly one"):
        gen_descriptors._fields_for_op(
            [_entry("sdpa_rdna", "sdpa_rdna_x", {"block_m": 64, "has_bias": 0})],
            "gfx1201",
        )


ROCKE_DESCRIPTORS = DESCRIPTORS.parent / "rocKE"
# Verified on gfx942 (CDNA3 attention engines), gfx950 (CDNA3.5 attention engines, SDPA backward
# merged and split, and conv AOT), gfx1101 (SDPA backward split), gfx1152 and gfx1201 (RDNA
# engines), and gfx1250 (forward engines). ``gfx1250_conv_dgrad_aot`` shares
# ``ConvDgradAotNative.cpp`` with ``gfx950_conv_dgrad_aot`` (verified on gfx950; no gfx1250
# convolution GPU runner is available yet). The note is engine-level (the host dispatch path is
# arch-independent), so it covers every target an
# engine ships for.
CAPTURE_SAFE = {
    "rmsnorm",
    "rmsnorm_bwd",
    "sdpa_cdna",
    "sdpa_cdna_dualwave",
    "sdpa_cdna_decode",
    "sdpa_rdna",
    "sdpa_rdna_decode",
    "sdpa_aiw",
    "sdpa_gfx1250",
    "sdpa_gfx1250_prefill",
    "sdpa_bwd_merged",
    "sdpa_bwd_split",
    "sdpa_bwd_direct",
    "sdpa_bwd_selective",
    "sdpa_bwd_decode",
    "gfx950_attention_dense",
    "gfx942_attention_dense",
    "gfx942_attention_unified_2d",
    "gfx942_attention_unified_3d",
    "gfx950_attention_unified_2d",
    "gfx950_attention_unified_3d",
    "attention_general_bwd",
    "gfx950_conv_fwd_aot",
    "gfx950_conv_dgrad_aot",
    "gfx1250_conv_dgrad_aot",
    "gfx1151_wmma_attention",
    "gfx1151_wmma_attention_decode",
}


def _op_name(ued_path: Path) -> str:
    return ued_path.parent.name


@pytest.mark.parametrize(
    "ued_path",
    UEDS + sorted(ROCKE_DESCRIPTORS.glob("*/*.ued.json")),
    ids=lambda p: p.parent.name,
)
def test_only_verified_engines_claim_graph_capture(ued_path: Path) -> None:
    ued = json.loads(ued_path.read_text(encoding="utf-8"))
    claims = "supports_graph_capture" in ued.get("behavior_notes", [])
    assert claims == (_op_name(ued_path) in CAPTURE_SAFE)


def test_every_capture_safe_engine_is_a_shipped_ued() -> None:
    shipped = {
        _op_name(p) for p in UEDS + sorted(ROCKE_DESCRIPTORS.glob("*/*.ued.json"))
    }
    assert CAPTURE_SAFE <= shipped


def test_the_generator_and_shipped_flydsl_engines_agree_on_graph_capture() -> None:
    flydsl_safe = {_op_name(p) for p in UEDS} & CAPTURE_SAFE
    assert set(gen_descriptors.GRAPH_CAPTURE_OPS) == flydsl_safe


ROCKE_UEDS = sorted(ROCKE_DESCRIPTORS.glob("*/*.ued.json"))
# Engines whose UED authors `numerical_notes: []` (bit-for-bit repeatable results). An
# absent key is not a claim and reads as NONDETERMINISTIC.
DETERMINISTIC_ENGINES: set[str] = {
    "sdpa_cdna_dualwave",
    "sdpa_cdna_decode",
    "sdpa_rdna_decode",
    "sdpa_bwd_merged",
    "sdpa_bwd_split",
    "gfx950_attention_dense",
    "gfx942_attention_dense",
    "gfx942_attention_unified_2d",
    "gfx942_attention_unified_3d",
    "gfx950_attention_unified_2d",
    "gfx950_attention_unified_3d",
    "gfx1151_wmma_attention",
    "gfx1151_wmma_attention_decode",
}


@pytest.mark.parametrize("ued_path", UEDS + ROCKE_UEDS, ids=lambda p: p.parent.name)
def test_only_proven_engines_declare_numerical_notes(ued_path: Path) -> None:
    ued = json.loads(ued_path.read_text(encoding="utf-8"))
    engine = _op_name(ued_path)
    assert ("numerical_notes" in ued) == (engine in DETERMINISTIC_ENGINES)
    if engine in DETERMINISTIC_ENGINES:
        assert ued["numerical_notes"] == []


def test_every_deterministic_engine_is_a_shipped_ued() -> None:
    shipped = {_op_name(p) for p in UEDS + ROCKE_UEDS}
    assert DETERMINISTIC_ENGINES <= shipped


def test_the_generator_and_shipped_flydsl_engines_agree_on_determinism() -> None:
    flydsl_deterministic = {_op_name(p) for p in UEDS} & DETERMINISTIC_ENGINES
    assert set(gen_descriptors.DETERMINISTIC_OPS) == flydsl_deterministic


def _single_pack_ued(tmp_path: Path) -> dict:
    rows = [_entry("sdpa_rdna", "sdpa_rdna_x", {"block_m": 64, "has_bias": 0})]
    folders = gen_descriptors.build_documents(rows, "gfx1201", tmp_path)
    gen_descriptors._write(tmp_path, folders)
    path = tmp_path / "sdpa_rdna" / "flydsl_sdpa_rdna.ued.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _split_ued(tmp_path: Path) -> dict:
    path = _split_tree(tmp_path) / "sdpa_bwd_split" / "flydsl_sdpa_bwd_split.ued.json"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("op", "build"),
    [("sdpa_rdna", _single_pack_ued), (gen_descriptors.SPLIT_ENGINE, _split_ued)],
)
def test_the_generator_authors_empty_numerical_notes_only_for_a_deterministic_op(
    op: str,
    build,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(gen_descriptors, "DETERMINISTIC_OPS", ())
    assert "numerical_notes" not in build(tmp_path / "absent")
    monkeypatch.setattr(gen_descriptors, "DETERMINISTIC_OPS", (op,))
    assert build(tmp_path / "member").get("numerical_notes") == []
    monkeypatch.setattr(gen_descriptors, "DETERMINISTIC_OPS", ("rmsnorm",))
    assert "numerical_notes" not in build(tmp_path / "other")
