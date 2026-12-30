# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Input-config keys reach ``geko --tune --list``; the environment does not set them."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

from geko.cli import _rows_from_gemm_config_yaml
from geko.config_generator import config_generator as cg
from geko.config_generator.constants import (
    CONFIG_DEFAULTS_BY_ARCH,
    ENV_UPDATABLE_KEYS,
    LIST_FORWARDED_KEYS,
)
from geko.config_generator.load_input_config import (
    apply_input_config_defaults,
    gemm_configs_from_gemm_dataframe,
)
from geko.optim import optim
from geko.schemas import GemmConfig, GemmType

_TN = {
    "TRANSA": "T",
    "TRANSB": "N",
    "DestDataType": "B",
    "ComputeDataType": "S",
    "ARCH": "gfx1250-strict",
    "Sizes": [[512, 512, 1, 32768]],
}


def _write(tmp_path: Path, cfg: dict) -> Path:
    path = tmp_path / "list.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


@pytest.mark.parametrize(
    "keys,scale,fmt,name",
    [
        ({"DataType": "F8", "MX_BLOCK": 32}, 3, (32, None), "F8BS_MXE8B32_TN"),
        ({"DataType": "F8", "MX": True}, 3, (32, None), "F8BS_MXE8B32_TN"),
        ({"DataType": "F8", "MX_BLOCK": 0}, 0, (None, None), "F8BS_TN"),
        ({"DataType": "F4"}, 3, (32, None), "F4BS_TN"),
        ({"DataType": "F4", "MX_BLOCK": 16, "MX_SCALE_TYPE": "F8"}, 6, (16, "F8"), "F4BS_MXF8B16_TN"),
        ({"DataType": "F4", "ARCH": "gfx950"}, 1001, (32, None), "F4BS_TN"),
    ],
)
def test_list_rows_carry_the_mx_format(tmp_path: Path, keys: dict, scale: int, fmt: tuple, name: str) -> None:
    cfg = {**_TN, **keys}
    rows, _ = _rows_from_gemm_config_yaml(_write(tmp_path, cfg), cfg["ARCH"])
    assert [(r["scaleA"], r["scaleB"]) for r in rows] == [(scale, scale)]

    (gc,) = gemm_configs_from_gemm_dataframe(pd.DataFrame(rows))
    assert (gc.mx_block, gc.mx_scale_type) == fmt
    assert gc.name == name


def test_list_yaml_forwards_epilogue_and_library_keys(tmp_path: Path) -> None:
    path = _write(tmp_path, {**_TN, "DataType": "F8", "MX_BLOCK": 32, "EPILOGUES": False})
    _, overrides = _rows_from_gemm_config_yaml(path, "gfx1250-strict")
    assert set(overrides) == set(LIST_FORWARDED_KEYS)
    assert overrides["EPILOGUES"] is False
    assert overrides["LIBRARY_TYPE"] == "OOB"
    assert overrides["GSU_PER_MI"] is False
    assert overrides["DIRECT_STORE_EPILOGUE"] is False
    assert overrides["DIRECT_TO_VGPR_A"] is False
    assert overrides["DATA_INIT"] is None
    assert overrides["ROTATING_BUFFER"] is None
    assert overrides["FINAL_RETIME"] is True


def test_list_yaml_forwards_tuning_shape_keys(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        {
            **_TN,
            "DataType": "F8",
            "MX_BLOCK": 32,
            "MACROTILE_OPT": True,
            "MT_DU": [128, 128, 32],
            "ONE_SIZE_PER_CONFIG": False,
            "MI_FILTER": 0,
            "CLUSTER": 1,
            "DUCTILE_VALIDATION_PROFILE": 2,
            "AUTO_POP_SIZE": False,
        },
    )
    _, overrides = _rows_from_gemm_config_yaml(path, "gfx1250-strict")
    assert overrides["MACROTILE_OPT"] is True
    assert overrides["MT_DU"] == [128, 128, 32]
    assert overrides["ONE_SIZE_PER_CONFIG"] is False
    assert overrides["MI_FILTER"] == 0
    assert overrides["CLUSTER"] == 1
    assert overrides["DUCTILE_VALIDATION_PROFILE"] == 2
    assert overrides["AUTO_POP_SIZE"] is False


def test_list_yaml_mx_keys_leave_other_log_types_alone(tmp_path: Path) -> None:
    log = Path(__file__).resolve().parent / "test_data" / "workload.yaml"
    cfg = {"ARCH": "gfx1250-strict", "SIZE_OPTION": 2, "GEMM_LOG_PATH": str(log), "MX_BLOCK": 32}
    rows, overrides = _rows_from_gemm_config_yaml(_write(tmp_path, cfg), "gfx1250-strict")
    assert rows and {r["a_type"] for r in rows} == {"bf16_r"}
    assert {r["scaleA"] for r in rows} == {0}
    assert set(overrides) == set(LIST_FORWARDED_KEYS)


def test_configure_applies_overrides_below_explicit_args(tmp_path: Path, monkeypatch) -> None:
    seen = {}
    monkeypatch.setattr(optim.cg, "run", lambda config, *a, **k: seen.update(config))
    gc = GemmConfig(GemmType.from_tensile("T", "N", "F8", "B", "S"), [[512, 512, 1, 32768]])
    optim.configure(
        "/unused",
        gc,
        tmp_path,
        arch="gfx1250-strict",
        config_overrides={"LIBRARY_TYPE": "Equality", "ARCH": "gfx942"},
    )
    assert seen["LIBRARY_TYPE"] == "Equality"
    assert seen["ARCH"] == "gfx1250-strict"
    assert seen["EPILOGUES"] is True


@pytest.mark.parametrize(
    "key,value,default",
    [
        ("MX", "1", False),
        ("MX_BLOCK", "32", None),
        ("MX_SCALE_TYPE", "F8", None),
        ("MX_A_2D", "1", False),
        ("EPILOGUES", "0", True),
        ("FINAL_RETIME", "0", True),
        ("DIRECT_STORE_EPILOGUE", "1", False),
        ("PLAIN_LAUNCH", "1", False),
        ("DIRECT_TO_VGPR_A", "1", False),
        ("LIBRARY_TYPE", "Equality", "OOB"),
    ],
)
def test_environment_does_not_override_input_config_keys(key: str, value: str, default, monkeypatch) -> None:
    monkeypatch.setenv(key, value)
    cfg = {"ARCH": "gfx1250-strict"}
    apply_input_config_defaults(cfg)
    assert cfg[key] == default


def test_final_retime_rejects_a_non_boolean() -> None:
    with pytest.raises(ValueError, match="FINAL_RETIME"):
        apply_input_config_defaults({"ARCH": "gfx950", "FINAL_RETIME": "yes"})


def test_direct_store_epilogue_is_forwarded_from_the_list_yaml(tmp_path: Path) -> None:
    path = _write(tmp_path, {**_TN, "DataType": "F8", "MX_BLOCK": 32, "DIRECT_STORE_EPILOGUE": True})
    _, overrides = _rows_from_gemm_config_yaml(path, "gfx1250-strict")
    assert overrides["DIRECT_STORE_EPILOGUE"] is True


@pytest.mark.parametrize("value", ["yes", 1, None])
def test_direct_store_epilogue_rejects_a_non_boolean(value) -> None:
    with pytest.raises(ValueError, match="DIRECT_STORE_EPILOGUE"):
        apply_input_config_defaults({"ARCH": "gfx950", "DIRECT_STORE_EPILOGUE": value})


def test_plain_launch_is_a_forwarded_key_off_by_default() -> None:
    assert "PLAIN_LAUNCH" in LIST_FORWARDED_KEYS
    assert "PLAIN_LAUNCH" not in ENV_UPDATABLE_KEYS
    assert all(defaults["PLAIN_LAUNCH"] is False for defaults in CONFIG_DEFAULTS_BY_ARCH.values())


@pytest.mark.parametrize("value", ["yes", 1, None])
def test_plain_launch_rejects_a_non_boolean(value) -> None:
    with pytest.raises(ValueError, match="PLAIN_LAUNCH"):
        apply_input_config_defaults({"ARCH": "gfx950", "PLAIN_LAUNCH": value})


_PLAIN = {
    **_TN,
    "ARCH": "gfx950",
    "DataType": "F8",
    "MX_BLOCK": 32,
    "EPILOGUES": False,
    "DIRECT_STORE_EPILOGUE": True,
    "PLAIN_LAUNCH": True,
}


def test_plain_launch_is_forwarded_from_the_list_yaml(tmp_path: Path) -> None:
    _, overrides = _rows_from_gemm_config_yaml(_write(tmp_path, _PLAIN), "gfx950")
    assert overrides["PLAIN_LAUNCH"] is True


@pytest.mark.parametrize(
    "changes,message",
    [
        ({"EPILOGUES": True}, "PLAIN_LAUNCH requires EPILOGUES to be false"),
        (
            {"DIRECT_STORE_EPILOGUE": False},
            "PLAIN_LAUNCH requires DIRECT_STORE_EPILOGUE to be true",
        ),
        (
            {"Sizes": [[512, 512, 1, 32768], [512, 512, 4, 32768]]},
            "PLAIN_LAUNCH requires batch 1 for every size",
        ),
    ],
)
def test_list_yaml_rejects_a_plain_launch_that_cannot_apply(
    tmp_path: Path, changes: dict, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _rows_from_gemm_config_yaml(_write(tmp_path, {**_PLAIN, **changes}), "gfx950")


def test_plain_launch_off_accepts_batched_sizes_and_epilogues(tmp_path: Path) -> None:
    cfg = {**_PLAIN, "PLAIN_LAUNCH": False, "EPILOGUES": True, "Sizes": [[512, 512, 4, 32768]]}
    rows, _ = _rows_from_gemm_config_yaml(_write(tmp_path, cfg), "gfx950")
    assert [r["batch_count"] for r in rows] == [4]


def test_generator_run_rejects_a_batched_plain_launch(tmp_path: Path) -> None:
    gc = GemmConfig(GemmType.from_tensile("T", "N", "F8", "B", "S"), [[512, 512, 2, 32768]])
    config = {
        "PLAIN_LAUNCH": True,
        "EPILOGUES": False,
        "DIRECT_STORE_EPILOGUE": True,
        "GemmProblems": [gc],
    }
    with pytest.raises(ValueError, match="PLAIN_LAUNCH requires batch 1"):
        cg.run(config, tmp_path, tmp_path, write_shell_scripts=False)


def test_direct_to_vgpr_a_is_forwarded_from_the_list_yaml(tmp_path: Path) -> None:
    path = _write(tmp_path, {**_TN, "DataType": "F8", "MX_BLOCK": 32, "DIRECT_TO_VGPR_A": True})
    _, overrides = _rows_from_gemm_config_yaml(path, "gfx1250-strict")
    assert overrides["DIRECT_TO_VGPR_A"] is True


@pytest.mark.parametrize("value", ["yes", 1, None])
def test_direct_to_vgpr_a_rejects_a_non_boolean(value) -> None:
    with pytest.raises(ValueError, match="DIRECT_TO_VGPR_A"):
        apply_input_config_defaults({"ARCH": "gfx950", "DIRECT_TO_VGPR_A": value})
