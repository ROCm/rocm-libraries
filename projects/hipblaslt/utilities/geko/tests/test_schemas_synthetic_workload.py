# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Tensile and hipBLASLt workload rows; compatibility with bench.log.parse."""

import json
from pathlib import Path

import pytest
import yaml

from geko.bench.log import parse
from geko import schemas
from geko.constants import GEMM_LOG_FIELDS, SWIZZLE_FIELDS
from geko.schemas import GemmConfig, GemmType, RunState


@pytest.mark.parametrize(
    "dt,dd,cd",
    [
        ("B", "B", "S"),
        ("H", "H", "S"),
        ("X", "S", "S"),
        ("C", "C", "C"),
        ("Z", "Z", "Z"),
    ],
)
def test_tensile_roundtrip_through_hipblaslt(dt, dd, cd):
    a_t, b_t, c_t, comp = GemmType._tensile_triple_to_hipblaslt(dt, dd, cd)
    gt = GemmType.from_hipblaslt("N", "T", a_t, b_t, c_t, comp)
    assert (gt.data_type, gt.dest_data_type, gt.compute_data_type) == (dt, dd, cd)


def test_tensile_triple_mixed_bh():
    a_t, b_t, c_t, comp = GemmType._tensile_triple_to_hipblaslt("BH", "B", "S")
    assert a_t == "bf16_r" and b_t == "f16_r" and c_t == "bf16_r" and comp == "f32_r"


def test_tensile_triple_xf32():
    """Test XF32 (TensorFloat32) dtype mapping: a_type should be f32_r, not xf32_r."""
    a_t, b_t, c_t, comp = GemmType._tensile_triple_to_hipblaslt("X", "S", "S")
    assert a_t == "f32_r", f"a_type should be f32_r, got {a_t}"
    assert b_t == "f32_r"
    assert c_t == "f32_r"
    assert comp == "xf32_r", f"compute_type should be xf32_r, got {comp}"


def test_workload_log_rows_keys_and_sample_values():
    gt = GemmType.from_tensile("N", "T", "B", "B", "S")
    row = GemmConfig(gt, [[1024, 1024, 1, 1024]]).workload_log_rows()[0]
    assert set(row) == set(GEMM_LOG_FIELDS) - set(SWIZZLE_FIELDS)
    assert row["M"] == 1024 and row["transB"] == "T"


def test_workload_log_rows_non_mx_scale_defaults_to_zero():
    """Non-MX GemmConfig should default scaleA/scaleB to 0, not 1."""
    gt = GemmType.from_tensile("N", "T", "B", "B", "S")
    row = GemmConfig(gt, [[1024, 1024, 1, 1024]]).workload_log_rows()[0]
    assert row["scaleA"] == 0
    assert row["scaleB"] == 0


def test_workload_log_rows_mx_uses_mx_scale_value():
    gt = GemmType.from_tensile("T", "N", "F4", "S", "S")
    row = GemmConfig(gt, [[256, 256, 1, 256]]).workload_log_rows(mx_scale=1001)[0]
    assert row["scaleA"] == 1001
    assert row["scaleB"] == 1001


def test_single_gemm_workload_parseable(tmp_path: Path):
    gt = GemmType.from_tensile("N", "T", "B", "B", "S")
    rows = GemmConfig(gt, [[128, 256, 2, 512]]).workload_log_rows()
    assert len(rows) == 1
    ypath = tmp_path / "w.yaml"
    with ypath.open("w") as f:
        yaml.safe_dump(rows, f, default_flow_style=None, sort_keys=False, width=5000)
    df = parse(ypath, as_df=True)
    assert len(df) == 1
    assert df["M"].iloc[0] == 128 and df["batch_count"].iloc[0] == 2


def test_workload_log_rows_tensile_only():
    gt = GemmType.from_tensile("N", "N", "B", "B", "S")
    rows = GemmConfig(gt, [[64, 64, 1, 64]]).workload_log_rows()
    assert len(rows) == 1
    assert set(rows[0]) == set(GEMM_LOG_FIELDS) - set(SWIZZLE_FIELDS)


def test_workload_log_rows_with_logical():
    gt = GemmType.from_hipblaslt("T", "N", "bf16_r", "bf16_r", "bf16_r", "f32_r")
    rows = GemmConfig(gt, [[32, 32, 1, 32]]).workload_log_rows()
    assert rows[0]["a_type"] == "bf16_r" and rows[0]["transA"] == "T"


def test_workload_log_rows_multi_sizes():
    gt = GemmType.from_tensile("N", "N", "B", "B", "S")
    rows = GemmConfig(gt, [[64, 64, 1, 64], [128, 128, 1, 128]]).workload_log_rows()
    assert len(rows) == 2
    assert rows[0]["M"] == 64 and rows[1]["M"] == 128


def test_workload_log_rows_concat_multiple_configs():
    g1 = GemmConfig(GemmType.from_tensile("N", "N", "B", "B", "S"), [[8, 8, 1, 8]])
    g2 = GemmConfig(GemmType.from_tensile("N", "T", "H", "H", "S"), [[16, 16, 1, 16]])
    rows: list[dict] = []
    for gc in (g1, g2):
        rows.extend(gc.workload_log_rows())
    assert len(rows) == 2
    assert rows[0]["a_type"] == "bf16_r" and rows[1]["a_type"] == "f16_r"


def test_compute_type_for_workload_log_scalar_and_non_scalar() -> None:
    assert schemas._compute_type_for_workload_log("f32_r") == "c_f32_r"
    assert schemas._compute_type_for_workload_log("f16_r") == "f16_r"


def test_gemmtype_validation_errors() -> None:
    with pytest.raises(ValueError, match="Invalid transA"):
        GemmType("X", "N", data_type="B", dest_data_type="B", compute_data_type="S")

    with pytest.raises(ValueError, match="must be all set or all None"):
        GemmType("N", "N", a_type="f16_r", data_type="B", dest_data_type="B", compute_data_type="S")

    with pytest.raises(ValueError, match="Invalid a_type"):
        GemmType(
            "N",
            "N",
            a_type="bad",
            b_type="f16_r",
            c_type="f16_r",
            compute_type="f32_r",
            data_type="B",
            dest_data_type="B",
            compute_data_type="S",
        )

    with pytest.raises(ValueError, match="must be non-empty strings"):
        GemmType("N", "N", data_type="", dest_data_type="B", compute_data_type="S")


def test_tensile_mapper_error_paths() -> None:
    with pytest.raises(ValueError, match="Cannot resolve Tensile DataType"):
        GemmType._tensile_triple_to_hipblaslt("Q", "B", "S")

    with pytest.raises(ValueError, match="Cannot resolve Tensile DataType"):
        GemmType._tensile_triple_to_hipblaslt("ABC", "B", "S")

    with pytest.raises(ValueError, match="Unknown Tensile DestDataType letter"):
        GemmType._tensile_triple_to_hipblaslt("B", "Q", "S")

    with pytest.raises(ValueError, match="Unknown Tensile ComputeDataType letter"):
        GemmType._tensile_triple_to_hipblaslt("B", "B", "Q")


def test_tensile_mapper_rejects_ambiguous_split(monkeypatch: pytest.MonkeyPatch) -> None:
    """If a future DTYPE key set makes a DataType string splittable more than
    one way, resolution must raise instead of silently picking the first."""
    ambiguous_map = dict(GemmType._TENSILE_LETTER_TO_HIPBLASLT)
    ambiguous_map.update({"P": "p_r", "Q": "q_r", "R": "r_r", "PQ": "pq_r", "QR": "qr_r"})
    monkeypatch.setattr(GemmType, "_TENSILE_LETTER_TO_HIPBLASLT", ambiguous_map)

    with pytest.raises(ValueError, match="Ambiguous Tensile DataType"):
        GemmType._tensile_triple_to_hipblaslt("PQR", "B", "S")


def test_hipblaslt_to_tensile_tf32_invalid_combo_raises() -> None:
    with pytest.raises(NotImplementedError, match="TF32 not implemented"):
        GemmType._hipblaslt_to_tensile("f16_r", "f16_r", "f16_r", "xf32_r")


def test_gemmconfig_validation_and_row_key_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    gt = GemmType.from_tensile("N", "N", "B", "B", "S")
    with pytest.raises(ValueError, match="non-empty list"):
        GemmConfig(gt, [])

    with pytest.raises(ValueError, match="four positive integers"):
        GemmConfig(gt, [[1, 2, 3]])

    gc = GemmConfig(gt, [[8, 8, 1, 8]])
    monkeypatch.setattr("geko.schemas.GEMM_LOG_FIELDS", tuple(list(GEMM_LOG_FIELDS) + ["extra"]))
    with pytest.raises(ValueError, match="must match GEMM_LOG_FIELDS exactly"):
        gc.workload_log_rows()


def test_runstate_dump_load_and_verify_failures(tmp_path: Path) -> None:
    input_file = tmp_path / "in.yaml"
    input_file.write_text("x\n")

    state = RunState.create(input_file)
    out = tmp_path / "work" / "run_state.json"
    state.dump(out)
    loaded = RunState.load(out)
    assert loaded.input_path == str(input_file)

    with pytest.raises(ValueError, match="Workdir belongs to input"):
        loaded.verify(tmp_path / "other.yaml")

    bad = RunState(
        input_sha256="not-a-real-hash",
        input_path=str(input_file),
        created_at=loaded.created_at,
        last_modified=loaded.last_modified,
        configured=False,
        optimized=False,
    )
    with pytest.raises(ValueError, match="hash mismatch"):
        bad.verify(input_file)


def test_cgemm_conjugate_transpose_accepted() -> None:
    gt = GemmType.from_tensile("N", "C", "C", "C", "C")
    assert gt.transA == "N" and gt.transB == "C"
    assert gt.gemm_name == "CCC_NC"


def test_zgemm_both_conjugate_transpose() -> None:
    gt = GemmType.from_tensile("C", "C", "Z", "Z", "Z")
    assert gt.transA == "C" and gt.transB == "C"
    assert gt.gemm_name == "ZZZ_CC"


def test_conjugate_transpose_rejected_for_real_types() -> None:
    with pytest.raises(ValueError, match="conjugate-transpose"):
        GemmType.from_tensile("C", "N", "B", "B", "S")


def test_conjugate_transpose_rejected_transB_real() -> None:
    with pytest.raises(ValueError, match="conjugate-transpose"):
        GemmType.from_tensile("N", "C", "S", "S", "S")


def test_cgemm_hipblaslt_roundtrip() -> None:
    a_t, b_t, c_t, comp = GemmType._tensile_triple_to_hipblaslt("C", "C", "C")
    assert a_t == "f32_c" and b_t == "f32_c" and c_t == "f32_c" and comp == "f32_r"
    gt = GemmType.from_hipblaslt("T", "N", a_t, b_t, c_t, comp)
    assert (gt.data_type, gt.dest_data_type, gt.compute_data_type) == ("C", "C", "C")


def test_zgemm_hipblaslt_roundtrip() -> None:
    a_t, b_t, c_t, comp = GemmType._tensile_triple_to_hipblaslt("Z", "Z", "Z")
    assert a_t == "f64_c" and b_t == "f64_c" and c_t == "f64_c" and comp == "f64_r"
    gt = GemmType.from_hipblaslt("N", "N", a_t, b_t, c_t, comp)
    assert (gt.data_type, gt.dest_data_type, gt.compute_data_type) == ("Z", "Z", "Z")


def test_runstate_epilogues_default_round_trip_and_legacy_file(tmp_path: Path) -> None:
    input_file = tmp_path / "in.yaml"
    input_file.write_text("x\n")
    state = RunState.create(input_file)
    assert state.epilogues is True

    out = tmp_path / "run_state.json"
    state.epilogues = False
    state.dump(out)
    assert RunState.load(out).epilogues is False

    data = json.loads(out.read_text())
    del data["epilogues"]
    out.write_text(json.dumps(data))
    assert RunState.load(out).epilogues is True
