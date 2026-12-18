# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Unit tests for tools/flydsl_binary_diff.py."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

FLYDSL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FLYDSL))
sys.path.insert(0, str(FLYDSL / "tools"))

import analyze  # noqa: E402
import flydsl_binary_diff as bdiff  # noqa: E402

pytestmark = pytest.mark.quick


def _sym_metrics(**overrides) -> bdiff.SymbolMetrics:
    base = dict(
        text_sha256="a" * 64,
        vgpr=32,
        agpr=0,
        sgpr=40,
        vgpr_spill=0,
        sgpr_spill=0,
        lds=4096,
        block=256,
        kernarg=128,
    )
    base.update(overrides)
    return bdiff.SymbolMetrics(**base)


def _classify(**overrides):
    defaults = dict(
        op="rmsnorm",
        arch="gfx950",
        hash_id="0123456789ab",
        dtype="bf16",
        mfma_rows=None,
        tile=None,
        before=_sym_metrics(),
        after=_sym_metrics(),
        inst_before=100,
        inst_after=100,
        pinned_exceptions=set(),
        nondet_pairs=set(),
        nondet_hashes=set(),
    )
    defaults.update(overrides)
    return bdiff.classify_symbol(**defaults)


def test_t0_text_and_metadata_identical() -> None:
    tier, reasons, delta, spill_reg, struct_err = _classify()
    assert tier == "T0"
    assert reasons == ["text_and_metadata_identical"]
    assert delta == 0.0
    assert not spill_reg
    assert not struct_err


def test_t1_text_identical_sgpr_only_shift() -> None:
    tier, reasons, _, spill_reg, struct_err = _classify(
        after=_sym_metrics(sgpr=42, sgpr_spill=1)
    )
    assert tier == "T1"
    assert reasons == ["text_identical_sgpr_metadata_shift"]
    assert not spill_reg
    assert not struct_err


def test_t1_text_identical_non_sgpr_metadata_shift() -> None:
    tier, reasons, _, spill_reg, struct_err = _classify(after=_sym_metrics(vgpr=34))
    assert tier == "T1"
    assert reasons == ["text_identical_non_sgpr_metadata_shift"]
    assert not spill_reg
    assert not struct_err

    tier2, reasons2, _, spill_reg2, struct_err2 = _classify(
        before=_sym_metrics(vgpr_spill=2),
        after=_sym_metrics(vgpr_spill=1),
    )
    assert tier2 == "T1"
    assert reasons2 == ["text_identical_non_sgpr_metadata_shift"]
    assert not spill_reg2
    assert not struct_err2


def test_t1_minor_codegen_within_bounds() -> None:
    tier, reasons, delta, spill_reg, struct_err = _classify(
        after=_sym_metrics(text_sha256="b" * 64, vgpr=40),
        inst_before=100,
        inst_after=108,
    )
    assert tier == "T1"
    assert reasons == ["minor_codegen_delta"]
    assert delta == pytest.approx(0.08)
    assert not spill_reg
    assert not struct_err


@pytest.mark.parametrize("field", ["lds", "block", "kernarg"])
def test_t2_structural_metadata_mismatch_on_identical_text(field: str) -> None:
    tier, reasons, _, _, struct_err = _classify(after=_sym_metrics(**{field: 999}))
    assert tier == "T2"
    assert struct_err
    assert "structural_metadata_mismatch_on_identical_text" in reasons


def test_t2_source_migrated_bf16_fwd_and_bwd_m16() -> None:
    tier_fwd, reasons_fwd, *_ = _classify(op="sdpa_cdna", dtype="bf16")
    assert tier_fwd == "T2"
    assert "source_migrated:bf16_cdna_fwd" in reasons_fwd

    tier_dkdv_m16, reasons_dkdv_m16, *_ = _classify(
        op="sdpa_bwd_dkdv", arch="gfx950", dtype="bf16", mfma_rows=16
    )
    assert tier_dkdv_m16 == "T2"
    assert "source_migrated:bf16_cdna_bwd" in reasons_dkdv_m16
    assert "source_migrated:bf16_bwd_dkdv_m16" in reasons_dkdv_m16

    tier_dkdv_m32, reasons_dkdv_m32, *_ = _classify(
        op="sdpa_bwd_dkdv", arch="gfx950", dtype="bf16", mfma_rows=32
    )
    assert tier_dkdv_m32 == "T2"
    assert "source_migrated:bf16_cdna_bwd" in reasons_dkdv_m32
    assert "source_migrated:bf16_bwd_dkdv_m16" not in reasons_dkdv_m32

    tier_merged_224, reasons_merged_224, *_ = _classify(
        op="sdpa_bwd_merged", arch="gfx950", dtype="bf16", mfma_rows=None, tile=224
    )
    assert tier_merged_224 == "T2"
    assert "source_migrated:bf16_cdna_bwd" in reasons_merged_224
    assert "source_migrated:bf16_bwd_dkdv_m16" in reasons_merged_224

    tier_merged_m32, reasons_merged_m32, *_ = _classify(
        op="sdpa_bwd_merged", arch="gfx950", dtype="bf16", mfma_rows=32, tile=224
    )
    assert tier_merged_m32 == "T2"
    assert "source_migrated:bf16_cdna_bwd" in reasons_merged_m32
    assert "source_migrated:bf16_bwd_dkdv_m16" not in reasons_merged_m32

    tier_gfx942, *_ = _classify(
        op="sdpa_bwd_dkdv", arch="gfx942", dtype="bf16", mfma_rows=16
    )
    assert tier_gfx942 == "T0"


def test_t2_workaround_retired_triggers() -> None:
    tier_exc, reasons_exc, *_ = _classify(
        hash_id="7beb23302cd0", pinned_exceptions={"7beb23302cd0"}
    )
    assert tier_exc == "T2"
    assert "workaround_retired:pinned_exception" in reasons_exc

    tier_nd, reasons_nd, *_ = _classify(
        arch="gfx950", hash_id="abcdef012345", nondet_pairs={("gfx950", "abcdef012345")}
    )
    assert tier_nd == "T2"
    assert "workaround_retired:formerly_nondeterministic" in reasons_nd

    tier_fp32, reasons_fp32, *_ = _classify(
        op="sdpa_bwd_dq", arch="gfx950", dtype="fp32"
    )
    assert tier_fp32 == "T2"
    assert "workaround_retired:gfx950_fp32_op_sel" in reasons_fp32


def test_t2_large_codegen_and_spill_regression() -> None:
    tier_inst, reasons_inst, *_ = _classify(
        after=_sym_metrics(text_sha256="b" * 64), inst_before=100, inst_after=115
    )
    assert tier_inst == "T2"
    assert any(r.startswith("large_codegen:inst_delta_pct=") for r in reasons_inst)

    tier_vgpr, reasons_vgpr, *_ = _classify(
        after=_sym_metrics(text_sha256="b" * 64, vgpr=48)
    )
    assert tier_vgpr == "T2"
    assert "large_codegen:vgpr_delta=+16" in reasons_vgpr

    tier_agpr, reasons_agpr, *_ = _classify(
        after=_sym_metrics(text_sha256="b" * 64, agpr=4)
    )
    assert tier_agpr == "T2"
    assert "large_codegen:agpr_delta=+4" in reasons_agpr

    tier_spill, reasons_spill, _, spill_reg, _ = _classify(
        after=_sym_metrics(text_sha256="b" * 64, vgpr_spill=1)
    )
    assert tier_spill == "T2"
    assert spill_reg
    assert "spill_regression:vgpr_spill=0->1" in reasons_spill


def test_absent_rdna_agpr_count_defaults_to_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hsaco = tmp_path / "k.hsaco"
    hsaco.write_bytes(b"\x7fELF" + b"rdna")
    monkeypatch.setattr(
        analyze,
        "amdgpu_metadata",
        lambda blob: {
            "amdhsa.kernels": [
                {
                    ".name": "k_rdna",
                    ".vgpr_count": 24,
                    ".sgpr_count": 32,
                    ".vgpr_spill_count": 0,
                    ".sgpr_spill_count": 0,
                    ".group_segment_fixed_size": 0,
                    ".max_flat_workgroup_size": 256,
                    ".kernarg_segment_size": 64,
                }
            ]
        },
    )
    monkeypatch.setattr(analyze, "function_bytes", lambda blob, sym: b"code")
    metrics = bdiff.inspect_hsaco(hsaco)
    assert metrics["k_rdna"].agpr == 0


def test_count_isa_instructions_excludes_headers_labels_and_comments() -> None:
    isa = (
        ".amdhsa_user_sgpr_count 4\n"
        "kernel:\n"
        ".Lt100:\n"
        "\ts_waitcnt vmcnt(0)\n"
        "\tv_add_f32 v0, v1, v2\n"
        "// comment\n"
        "\n"
        "\ts_endpgm \n"
    )
    assert bdiff.count_isa_instructions(isa) == 3


def test_end_to_end_diff_ledger_and_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base_dir = tmp_path / "base"
    cand_dir = tmp_path / "cand"
    ledger = tmp_path / "out" / "ledger.csv"
    summary = tmp_path / "out" / "summary.md"

    for root, tag in ((base_dir, "base"), (cand_dir, "cand")):
        op_dir = root / "rmsnorm" / "gfx950"
        op_dir.mkdir(parents=True)
        (op_dir / "obj.hsaco").write_bytes(f"\x7fELF{tag}".encode())
        (op_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "op": "rmsnorm",
                    "arch": "gfx950",
                    "instances": [
                        {
                            "name": "rmsnorm_bf16",
                            "file": "obj.hsaco",
                            "dtype": "bf16",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )

    def fake_meta(blob: bytes) -> dict:
        vgpr = 12 if b"base" in blob else 16
        return {
            "amdhsa.kernels": [
                {
                    ".name": "k0",
                    ".vgpr_count": vgpr,
                    ".agpr_count": 0,
                    ".sgpr_count": 20,
                    ".vgpr_spill_count": 0,
                    ".sgpr_spill_count": 0,
                    ".group_segment_fixed_size": 0,
                    ".max_flat_workgroup_size": 256,
                    ".kernarg_segment_size": 64,
                }
            ]
        }

    monkeypatch.setattr(analyze, "amdgpu_metadata", fake_meta)
    monkeypatch.setattr(
        analyze,
        "function_bytes",
        lambda blob, sym: b"text_base" if b"base" in blob else b"text_cand",
    )
    monkeypatch.setattr(
        analyze,
        "isa_text",
        lambda path, symbol=None: "\ts_nop 0\n\ts_endpgm \n",
    )

    rc = bdiff.main(
        [
            "--baseline-dir",
            str(base_dir),
            "--candidate-dir",
            str(cand_dir),
            "--ledger-csv",
            str(ledger),
            "--summary-md",
            str(summary),
            "--workers",
            "1",
        ]
    )
    assert rc == 0
    with ledger.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert rows[0]["tier"] == "T1"
    assert rows[0]["tier_label"] == "MINOR-CODEGEN"
    assert "MINOR-CODEGEN" in summary.read_text(encoding="utf-8")


def _mock_identical_hsaco(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        analyze,
        "amdgpu_metadata",
        lambda blob: {
            "amdhsa.kernels": [
                {
                    ".name": "k0",
                    ".vgpr_count": 32,
                    ".agpr_count": 0,
                    ".sgpr_count": 40,
                    ".vgpr_spill_count": 0,
                    ".sgpr_spill_count": 0,
                    ".group_segment_fixed_size": 4096,
                    ".max_flat_workgroup_size": 256,
                    ".kernarg_segment_size": 128,
                }
            ]
        },
    )
    monkeypatch.setattr(analyze, "function_bytes", lambda blob, sym: b"same_text")
    monkeypatch.setattr(
        analyze,
        "isa_text",
        lambda path, symbol=None: "\ts_endpgm\n",
    )


def test_end_to_end_spec_hash_real_backward_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mock_identical_hsaco(monkeypatch)
    base_dir = tmp_path / "base"
    cand_dir = tmp_path / "cand"
    ledger = tmp_path / "ledger.csv"
    empty_exc = tmp_path / "empty_exc.csv"
    empty_nd = tmp_path / "empty_nd.csv"
    empty_exc.write_text("hash\n", encoding="utf-8")
    empty_nd.write_text("arch,hash\n", encoding="utf-8")

    for root in (base_dir, cand_dir):
        op_dir = root / "sdpa_bwd_merged" / "gfx950"
        op_dir.mkdir(parents=True)
        (op_dir / "sdpa_bwd_merged_f16_d64.hsaco").write_bytes(b"\x7fELF")
        (op_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "op": "sdpa_bwd_merged",
                    "arch": "gfx950",
                    "instances": [
                        {
                            "name": "sdpa_bwd_merged_f16_d64",
                            "file": "sdpa_bwd_merged_f16_d64.hsaco",
                            "spec_hash": "2aba73ab641a",
                            "knobs": {"dtype": "f16", "head_dim": 64, "mfma_rows": -1},
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )

    rc = bdiff.main(
        [
            "--baseline-dir",
            str(base_dir),
            "--candidate-dir",
            str(cand_dir),
            "--pinned-exceptions-csv",
            str(empty_exc),
            "--nondet-csv",
            str(empty_nd),
            "--ledger-csv",
            str(ledger),
            "--workers",
            "1",
        ]
    )
    assert rc == 0
    with ledger.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert rows[0]["hash"] == "2aba73ab641a"
    assert rows[0]["tier"] == "T2"
    assert "workaround_retired:pinned_exception" in rows[0]["reasons"]


def test_baseline_pin_reason_triggers_t2_with_empty_csvs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mock_identical_hsaco(monkeypatch)
    base_dir = tmp_path / "base"
    cand_dir = tmp_path / "cand"
    ledger = tmp_path / "ledger.csv"
    empty_exc = tmp_path / "empty_exc.csv"
    empty_nd = tmp_path / "empty_nd.csv"
    empty_exc.write_text("hash\n", encoding="utf-8")
    empty_nd.write_text("arch,hash\n", encoding="utf-8")

    for root, is_base in ((base_dir, True), (cand_dir, False)):
        op_dir = root / "sdpa_bwd_prep" / "gfx950"
        op_dir.mkdir(parents=True)
        (op_dir / "a.hsaco").write_bytes(b"\x7fELF")
        (op_dir / "b.hsaco").write_bytes(b"\x7fELF")
        instances = [
            {
                "name": "inst_nondet",
                "file": "a.hsaco",
                "spec_hash": "111111111111",
                "knobs": {"dtype": "f16"},
                **({"pin_reason": "nondeterministic"} if is_base else {}),
            },
            {
                "name": "inst_known_bad",
                "file": "b.hsaco",
                "spec_hash": "222222222222",
                "knobs": {"dtype": "f16"},
                **({"pin_reason": "known-bad-fresh-build"} if is_base else {}),
            },
        ]
        (op_dir / "manifest.json").write_text(
            json.dumps({"instances": instances}), encoding="utf-8"
        )

    rc = bdiff.main(
        [
            "--baseline-dir",
            str(base_dir),
            "--candidate-dir",
            str(cand_dir),
            "--pinned-exceptions-csv",
            str(empty_exc),
            "--nondet-csv",
            str(empty_nd),
            "--ledger-csv",
            str(ledger),
            "--workers",
            "1",
        ]
    )
    assert rc == 0
    with ledger.open(newline="", encoding="utf-8") as fh:
        rows = {r["instance"]: r for r in csv.DictReader(fh)}
    assert rows["inst_nondet"]["tier"] == "T2"
    assert (
        "workaround_retired:formerly_nondeterministic" in rows["inst_nondet"]["reasons"]
    )
    assert rows["inst_known_bad"]["tier"] == "T2"
    assert "workaround_retired:pinned_exception" in rows["inst_known_bad"]["reasons"]


def test_unset_mfma_rows_in_manifest_triggers_bwd_m16(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mock_identical_hsaco(monkeypatch)
    base_dir = tmp_path / "base"
    cand_dir = tmp_path / "cand"
    for root in (base_dir, cand_dir):
        op_dir = root / "sdpa_bwd_merged" / "gfx950"
        op_dir.mkdir(parents=True)
        (op_dir / "m224.hsaco").write_bytes(b"\x7fELF")
        (op_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "instances": [
                        {
                            "name": "sdpa_bwd_merged_bf16_d224",
                            "file": "m224.hsaco",
                            "spec_hash": "333333333333",
                            "knobs": {
                                "dtype": "bf16",
                                "mfma_rows": -1,
                                "head_dim": 224,
                            },
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
    rows = bdiff.diff_directories(base_dir, cand_dir, workers=1)
    assert len(rows) == 1
    assert rows[0]["tier"] == "T2"
    assert "source_migrated:bf16_bwd_dkdv_m16" in rows[0]["reasons"]


def test_extract_dtype_strips_arch_suffix() -> None:
    assert bdiff._extract_dtype({"spec": "tailzero,bf16;arch=gfx11-generic"}) == "bf16"


def test_tailzero_companions_op_and_cross_ref_dedup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mock_identical_hsaco(monkeypatch)
    base_dir = tmp_path / "base"
    cand_dir = tmp_path / "cand"
    for root in (base_dir, cand_dir):
        dq_dir = root / "sdpa_bwd_dq" / "gfx950"
        dq_dir.mkdir(parents=True)
        (dq_dir / "tz.hsaco").write_bytes(b"\x7fELF")
        (dq_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "instances": [],
                    "companions": [
                        {
                            "role": "tailzero",
                            "spec": "tailzero,bf16",
                            "hash": "444444444444",
                            "file": "tz.hsaco",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        merged_dir = root / "sdpa_bwd_merged" / "gfx950"
        merged_dir.mkdir(parents=True)
        (merged_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "instances": [],
                    "companions": [
                        {
                            "role": "tailzero",
                            "spec": "tailzero,bf16",
                            "hash": "444444444444",
                            "file": "../../sdpa_bwd_dq/gfx950/tz.hsaco",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )

    rows = bdiff.diff_directories(base_dir, cand_dir, workers=1)
    assert len(rows) == 1
    assert rows[0]["op"] == "sdpa_bwd_tailzero"
    assert rows[0]["tier"] == "T0"
    assert "source_migrated:bf16_cdna_bwd" not in rows[0]["reasons"]


def test_main_fails_on_missing_or_empty_dirs(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    missing_dir = tmp_path / "missing"

    assert (
        bdiff.main(
            ["--baseline-dir", str(missing_dir), "--candidate-dir", str(empty_dir)]
        )
        == 1
    )
    assert (
        bdiff.main(
            ["--baseline-dir", str(empty_dir), "--candidate-dir", str(missing_dir)]
        )
        == 1
    )
    assert (
        bdiff.main(
            ["--baseline-dir", str(empty_dir), "--candidate-dir", str(empty_dir)]
        )
        == 1
    )
