# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Pre-shuffled (swizzled) MXFP8 operands: identity, workload sources, config generation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

from geko import cli
from geko.bench import log as blog
from geko.bench.utils import drop_unset_swizzle_columns, ensure_scale_columns
from geko.config_generator.config_sections_generator import ConfigSectionGenerator
from geko.config_generator.fork_params import get_optimization_params, get_post_processor
from geko.config_generator.load_input_config import (
    apply_input_config_defaults,
    gemm_configs_from_gemm_dataframe,
    load_prepared_config_from_yaml,
    resolve_mx_defaults,
    validate_swizzle_arch_support,
)
from geko.config_generator.shared_utils import ForkParameter
from geko.constants import GEMM_FIELDS, GEMM_LOG_FIELDS, SWIZZLE_FIELDS
from geko.library import Library
from geko.schemas import GemmConfig, GemmType


def _gt(swizzle_a: bool = False, swizzle_b: bool = False, trans_a: str = "T", trans_b: str = "N") -> GemmType:
    return GemmType.from_tensile(trans_a, trans_b, "F8", "B", "S", swizzle_a=swizzle_a, swizzle_b=swizzle_b)


def _mxfp8(swizzle_a: bool = False, swizzle_b: bool = False, sizes=None) -> GemmConfig:
    return GemmConfig(_gt(swizzle_a, swizzle_b), sizes or [[1152, 256, 1, 5120]], mx_block=32)


# ---------------------------------------------------------------------------
# GemmType / GemmConfig
# ---------------------------------------------------------------------------


def test_swizzle_is_part_of_gemm_type_identity() -> None:
    plain, swz_a, swz_b = _gt(), _gt(swizzle_a=True), _gt(swizzle_b=True)
    assert len({plain, swz_a, swz_b}) == 3
    assert plain != swz_a and swz_a != swz_b
    assert swz_a == _gt(swizzle_a=True)
    assert hash(swz_a) == hash(_gt(swizzle_a=True))


def test_swizzle_defaults_and_normalization() -> None:
    gt = GemmType("T", "N", data_type="F8", dest_data_type="B", compute_data_type="S", swizzle_a=1)
    assert gt.swizzle_a is True and gt.swizzle_b is False
    gt = GemmType.from_hipblaslt("T", "N", "f8_r", "f8_r", "bf16_r", "f32_r", swizzle_b=True)
    assert gt.swizzle_b is True and gt.swizzle_a is False


def test_swizzle_a_requires_trans_a_t() -> None:
    with pytest.raises(ValueError, match="swizzle_a requires transA 'T'"):
        _gt(swizzle_a=True, trans_a="N")


def test_swizzle_b_requires_trans_b_n() -> None:
    with pytest.raises(ValueError, match="swizzle_b requires transB 'N'"):
        _gt(swizzle_b=True, trans_b="T")


@pytest.mark.parametrize(
    "swizzle_a,swizzle_b,tag",
    [(False, False, ""), (True, False, "_STA"), (False, True, "_STB"), (True, True, "_STA_STB")],
)
def test_swizzle_tag_and_names(swizzle_a: bool, swizzle_b: bool, tag: str) -> None:
    gt = _gt(swizzle_a, swizzle_b)
    assert gt.swizzle_tag == tag
    assert gt.gemm_name == f"F8BS_TN{tag}"
    assert GemmConfig(gt, [[1152, 256, 1, 5120]], mx_block=32).name == f"F8BS_MXE8B32_TN{tag}"


def test_unswizzled_names_are_unchanged() -> None:
    assert _mxfp8().name == "F8BS_MXE8B32_TN"
    assert _gt().gemm_name == "F8BS_TN"


def test_swizzled_gemm_config_requires_mxfp8() -> None:
    with pytest.raises(ValueError, match="MXFP8"):
        GemmConfig(_gt(swizzle_a=True), [[1152, 256, 1, 5120]])
    bf16 = GemmType.from_tensile("T", "N", "B", "B", "S", swizzle_a=True)
    with pytest.raises(ValueError, match="MXFP8"):
        GemmConfig(bf16, [[1152, 256, 1, 5120]])


@pytest.mark.parametrize(
    "swizzle_a,swizzle_b,size",
    [
        (True, False, [1152, 256, 1, 5121]),
        (True, False, [1152, 256, 1, 64]),
        (True, False, [1160, 256, 1, 5120]),
        (False, True, [1152, 250, 1, 5120]),
        (False, True, [1152, 256, 1, 100]),
    ],
)
def test_swizzled_gemm_config_rejects_unaligned_sizes(swizzle_a: bool, swizzle_b: bool, size: list) -> None:
    with pytest.raises(ValueError, match="swizzled-operand rule"):
        _mxfp8(swizzle_a, swizzle_b, sizes=[[1152, 256, 1, 5120], size])


def test_swizzled_gemm_config_only_checks_the_swizzled_free_dimension() -> None:
    # N is unaligned but only A is swizzled; M is unaligned but only B is.
    _mxfp8(swizzle_a=True, sizes=[[1152, 250, 1, 5120]])
    _mxfp8(swizzle_b=True, sizes=[[1160, 256, 1, 5120]])


def test_workload_log_rows_carry_swizzle_only_when_set() -> None:
    plain = _mxfp8().workload_log_rows(mx_scale=1001)[0]
    assert set(plain) == set(GEMM_LOG_FIELDS) - set(SWIZZLE_FIELDS)

    both = GemmConfig(_gt(True, True), [[1152, 256, 1, 5120]], mx_block=32).workload_log_rows(mx_scale=1001)[0]
    assert set(both) == set(GEMM_LOG_FIELDS)
    assert both["swizzle_a"] == 1 and both["swizzle_b"] == 1

    only_a = _mxfp8(swizzle_a=True).workload_log_rows(mx_scale=1001)[0]
    assert only_a["swizzle_a"] == 1 and "swizzle_b" not in only_a


# ---------------------------------------------------------------------------
# Constants and frame helpers
# ---------------------------------------------------------------------------


def test_swizzle_fields_are_gemm_identity_fields() -> None:
    assert GEMM_FIELDS[-2:] == SWIZZLE_FIELDS == GEMM_LOG_FIELDS[-2:]


def test_ensure_scale_columns_defaults_and_normalizes_swizzle() -> None:
    df = pd.DataFrame({"x": [1, 2, 3]})
    ensure_scale_columns(df)
    assert df["swizzle_a"].tolist() == [0, 0, 0] and df["swizzle_b"].tolist() == [0, 0, 0]

    df = pd.DataFrame({"swizzle_a": [True, False, None], "swizzle_b": [1, 0, 1.0]})
    ensure_scale_columns(df)
    assert df["swizzle_a"].tolist() == [1, 0, 0]
    assert df["swizzle_b"].tolist() == [1, 0, 1]
    assert df["swizzle_a"].dtype.kind == "i"


def test_drop_unset_swizzle_columns() -> None:
    df = pd.DataFrame({"swizzle_a": [1, 0], "swizzle_b": [0, 0], "m": [1, 2]})
    assert list(drop_unset_swizzle_columns(df).columns) == ["swizzle_a", "m"]


# ---------------------------------------------------------------------------
# Workload log
# ---------------------------------------------------------------------------


def _log_row(**overrides) -> dict:
    row = {
        "transA": "T",
        "transB": "N",
        "batch_count": 1,
        "M": 1152,
        "N": 256,
        "K": 5120,
        "a_type": "f8_r",
        "b_type": "f8_r",
        "c_type": "bf16_r",
        "d_type": "bf16_r",
        "compute_type": "c_f32_r",
        "scaleA": 1001,
        "scaleB": 1001,
    }
    row.update(overrides)
    return row


def _write_log(tmp_path: Path, rows: list) -> Path:
    path = tmp_path / "log.yaml"
    path.write_text(yaml.safe_dump(rows, default_flow_style=None, sort_keys=False))
    return path


def test_parse_renames_log_swizzle_columns(tmp_path: Path) -> None:
    path = _write_log(tmp_path, [_log_row(swizzleA=True, swizzleB=False)])
    df = blog.parse(path, as_df=True)
    assert df["swizzle_a"].tolist() == [1] and df["swizzle_b"].tolist() == [0]

    (row,) = blog.parse(path, as_df=False)
    assert row["swizzle_a"] == 1
    assert "swizzle_b" not in row


def test_parse_keeps_unswizzled_rows_as_before(tmp_path: Path) -> None:
    path = _write_log(tmp_path, [_log_row(swizzleA=False, swizzleB=False)])
    (row,) = blog.parse(path, as_df=False)
    assert "swizzle_a" not in row and "swizzle_b" not in row
    assert row["swizzleA"] is False and row["swizzleB"] is False
    assert "swizzle_a" in blog.parse(path, as_df=True).columns


def test_parse_accepts_bench_yaml_spelling(tmp_path: Path) -> None:
    path = _write_log(tmp_path, [_log_row(swizzle_b=1)])
    (row,) = blog.parse(path, as_df=False)
    assert row["swizzle_b"] == 1 and "swizzle_a" not in row


def test_update_leaves_swizzle_keys_alone() -> None:
    (row,) = blog.update([_log_row(swizzle_a=1)])[0]
    assert row["swizzle_a"] == 1 and "swizzle_b" not in row


def test_realign_rows_separates_swizzled_from_unswizzled() -> None:
    rows = [_log_row(swizzle_a=1), _log_row()]
    out = pd.DataFrame(
        [
            {**_log_row(), "m": 1152, "n": 256, "k": 5120, "swizzle_a": 0, "swizzle_b": 0, "us": 2.0},
            {**_log_row(), "m": 1152, "n": 256, "k": 5120, "swizzle_a": 1, "swizzle_b": 0, "us": 1.0},
        ]
    ).drop(columns=["M", "N", "K"])
    aligned = blog.realign_rows(rows, out)
    assert aligned["us"].tolist() == [1.0, 2.0]


def _frame(**per_row) -> pd.DataFrame:
    return pd.DataFrame([_log_row(**kw) for kw in per_row.values()])


@pytest.mark.parametrize("a_col", ["swizzle_a", "swizzleA"])
def test_gemm_configs_group_swizzled_apart(a_col: str) -> None:
    df = _frame(
        plain=dict(M=1152),
        swz=dict(M=2048, **{a_col: 1}),
        plain2=dict(M=4096),
        swz2=dict(M=1280, **{a_col: True}),
    )
    df[a_col] = df[a_col].fillna(0) if a_col in df.columns else 0
    gcs = gemm_configs_from_gemm_dataframe(df)
    assert [(gc.gemm_type.swizzle_a, [s[0] for s in gc.sizes]) for gc in gcs] == [
        (False, [1152, 4096]),
        (True, [2048, 1280]),
    ]
    assert [gc.name for gc in gcs] == ["F8BS_MXE8B32_TN", "F8BS_MXE8B32_TN_STA"]


def test_gemm_configs_without_swizzle_columns_are_unchanged() -> None:
    gcs = gemm_configs_from_gemm_dataframe(_frame(a=dict(M=1152), b=dict(M=4096)))
    assert len(gcs) == 1
    assert not gcs[0].gemm_type.swizzle_a and not gcs[0].gemm_type.swizzle_b


def test_gemm_configs_read_swizzle_b() -> None:
    (gc,) = gemm_configs_from_gemm_dataframe(_frame(a=dict(swizzle_b=1)))
    assert gc.gemm_type.swizzle_b and not gc.gemm_type.swizzle_a
    assert gc.name == "F8BS_MXE8B32_TN_STB"


def test_resolve_mx_defaults_keeps_swizzled_apart_and_merges_equal() -> None:
    gcs = [
        _mxfp8(sizes=[[1152, 256, 1, 5120]]),
        _mxfp8(swizzle_a=True, sizes=[[1152, 256, 1, 5120]]),
        _mxfp8(swizzle_a=True, sizes=[[2048, 256, 1, 5120]]),
    ]
    merged = resolve_mx_defaults(gcs, "gfx950")
    assert [(gc.gemm_type.swizzle_a, len(gc.sizes)) for gc in merged] == [(False, 1), (True, 2)]


# ---------------------------------------------------------------------------
# --list YAML
# ---------------------------------------------------------------------------

_LIST_CFG = {
    "ARCH": "gfx950",
    "TRANSA": "T",
    "TRANSB": "N",
    "DataType": "F8",
    "DestDataType": "B",
    "ComputeDataType": "S",
    "MX": True,
    "Sizes": [[1152, 256, 1, 5120], [2048, 128, 1, 8192]],
}


def _write_cfg(tmp_path: Path, **keys) -> Path:
    path = tmp_path / "list.yaml"
    path.write_text(yaml.safe_dump({**_LIST_CFG, **keys}))
    return path


def test_list_yaml_swizzle_a_flows_through_rows(tmp_path: Path) -> None:
    rows, _ = cli._rows_from_gemm_config_yaml(_write_cfg(tmp_path, SWIZZLE_A=True), "gfx950")
    assert [r["swizzle_a"] for r in rows] == [1, 1]
    assert all("swizzle_b" not in r for r in rows)
    (gc,) = gemm_configs_from_gemm_dataframe(pd.DataFrame(rows))
    assert gc.name == "F8BS_MXE8B32_TN_STA"


def test_list_yaml_swizzle_a_with_32x32_a_scale(tmp_path: Path) -> None:
    rows, _ = cli._rows_from_gemm_config_yaml(_write_cfg(tmp_path, MX_A_2D=True, SWIZZLE_A=True), "gfx950")
    assert [(r["scaleA"], r["scaleB"], r["swizzle_a"]) for r in rows] == [(1020, 1001, 1)] * 2
    (gc,) = gemm_configs_from_gemm_dataframe(pd.DataFrame(rows))
    assert gc.name == "F8BS_MXAE8B32x32_MXBE8B32_TN_STA"


def test_list_yaml_swizzle_b(tmp_path: Path) -> None:
    sizes = [[256, 1152, 1, 5120]]
    rows, _ = cli._rows_from_gemm_config_yaml(_write_cfg(tmp_path, SWIZZLE_B=True, Sizes=sizes), "gfx950")
    assert rows[0]["swizzle_b"] == 1 and "swizzle_a" not in rows[0]


def test_list_yaml_without_swizzle_keys_has_unswizzled_rows(tmp_path: Path) -> None:
    rows, _ = cli._rows_from_gemm_config_yaml(_write_cfg(tmp_path), "gfx950")
    assert all("swizzle_a" not in r and "swizzle_b" not in r for r in rows)


def test_list_yaml_swizzle_defaults_to_subtile_search_space(tmp_path: Path) -> None:
    config = load_prepared_config_from_yaml(_write_cfg(tmp_path, SWIZZLE_A=True))
    assert config["search_space"] == "subtile"
    assert config["StreamK"] is True and config["CMS"] is False
    assert config["GemmProblems"][0].gemm_type.swizzle_a


def test_list_yaml_unswizzled_mx_gfx950_defaults_to_subtile_search_space(tmp_path: Path) -> None:
    # Every gfx950 MX GEMM gets the subtile space, so swizzling does not change the default.
    assert load_prepared_config_from_yaml(_write_cfg(tmp_path))["search_space"] == "subtile"


def test_list_yaml_non_mx_gfx950_keeps_generic_search_space(tmp_path: Path) -> None:
    path = _write_cfg(tmp_path, MX=False, DataType="H", DestDataType="H", ComputeDataType="S")
    assert load_prepared_config_from_yaml(path)["search_space"] == "generic"


@pytest.mark.parametrize("key", ["SWIZZLE_A", "SWIZZLE_B"])
def test_list_yaml_swizzle_keys_must_be_boolean(tmp_path: Path, key: str) -> None:
    with pytest.raises(ValueError, match=f"{key} must be true or false"):
        load_prepared_config_from_yaml(_write_cfg(tmp_path, **{key: "yes please"}))


def test_list_yaml_swizzle_rejects_unaligned_size(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="swizzled-operand rule"):
        load_prepared_config_from_yaml(_write_cfg(tmp_path, SWIZZLE_A=True, Sizes=[[1152, 256, 1, 5000]]))


def test_list_yaml_swizzle_rejects_wrong_layout(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="swizzle_a requires transA"):
        load_prepared_config_from_yaml(_write_cfg(tmp_path, SWIZZLE_A=True, TRANSA="N"))


def test_list_yaml_swizzle_rejects_non_mx(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="MXFP8"):
        load_prepared_config_from_yaml(_write_cfg(tmp_path, SWIZZLE_A=True, MX=False))


def test_swizzle_rejects_unsupported_arch(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="only supported on gfx950"):
        load_prepared_config_from_yaml(_write_cfg(tmp_path, SWIZZLE_A=True, ARCH="gfx1250"))
    with pytest.raises(ValueError, match="only supported on gfx950"):
        validate_swizzle_arch_support([_mxfp8(swizzle_a=True)], "gfx942")
    validate_swizzle_arch_support([_mxfp8()], "gfx942")
    validate_swizzle_arch_support([_mxfp8(swizzle_a=True)], "gfx950_128cu")


def _config_with(problems: list, **keys) -> dict:
    return {"ARCH": "gfx950", "GemmProblems": problems, "search_space": None, **keys}


def test_apply_defaults_picks_subtile_for_swizzled_problems() -> None:
    config = _config_with([_mxfp8(swizzle_a=True)])
    apply_input_config_defaults(config)
    assert config["search_space"] == "subtile"


def test_apply_defaults_rejects_other_explicit_search_space() -> None:
    with pytest.raises(ValueError, match="require search_space 'subtile'"):
        apply_input_config_defaults(_config_with([_mxfp8(swizzle_a=True)], search_space="generic"))


def test_apply_defaults_accepts_explicit_subtile_for_mixed_problems() -> None:
    config = _config_with([_mxfp8(), _mxfp8(swizzle_a=True)], search_space="subtile")
    apply_input_config_defaults(config)
    assert config["search_space"] == "subtile"


def test_apply_defaults_rejects_mixed_problems_without_search_space() -> None:
    with pytest.raises(ValueError, match="tune them separately"):
        apply_input_config_defaults(_config_with([_mxfp8(), _mxfp8(swizzle_b=True)]))


def test_apply_defaults_rejects_swizzle_on_unsupported_arch() -> None:
    with pytest.raises(ValueError, match="only supported on gfx950"):
        apply_input_config_defaults({**_config_with([_mxfp8(swizzle_a=True)]), "ARCH": "gfx942"})


# ---------------------------------------------------------------------------
# --inline
# ---------------------------------------------------------------------------

_INLINE = ["--bench", "--devices", "0", "--inline", "8192", "128", "1", "8192", "F8", "B", "S", "T", "N"]


def _parse_inline(*extra: str, arch: str | None = "gfx950"):
    argv = list(_INLINE) + list(extra)
    if arch is not None:
        argv += ["--arch", arch]
    return cli.parse_cli_args(argv)


def test_inline_help_documents_the_swizzle_flags() -> None:
    # argparse %-formats help strings, so a bare % in them breaks --help.
    assert "SWIZZLE_A" in cli.build_parser().format_help()


def test_inline_flags_default_to_false() -> None:
    assert _parse_inline().inline == (8192, 128, 1, 8192, "F8", "B", "S", "T", "N", False, False, False)


@pytest.mark.parametrize(
    "flags,expected",
    [
        (["MX", "SWIZZLE_A"], (True, True, False)),
        (["swizzle_a", "mx"], (True, True, False)),
        (["SWIZZLE_B", "MX"], (True, False, True)),
        (["SWIZZLE_B"], (False, False, True)),
        (["SWIZZLE_A", "SWIZZLE_B", "MX"], (True, True, True)),
    ],
)
def test_inline_flags_any_order_case_insensitive(flags: list, expected: tuple) -> None:
    assert _parse_inline(*flags).inline[9:] == expected


@pytest.mark.parametrize(
    "flags",
    [["MX", "MX"], ["SWIZZLE_A", "mx", "swizzle_a"], ["SWIZZLE_A", "SWIZZLE_B", "swizzle_b"]],
)
def test_inline_duplicate_flag_is_rejected(flags: list, capsys: pytest.CaptureFixture) -> None:
    with pytest.raises(SystemExit):
        _parse_inline(*flags)
    assert "more than once" in capsys.readouterr().err


def test_inline_unknown_flag_is_rejected(capsys: pytest.CaptureFixture) -> None:
    with pytest.raises(SystemExit):
        _parse_inline("MX", "SWIZZLE_C")
    assert "SWIZZLE_C" in capsys.readouterr().err


def test_inline_mx_still_requires_arch() -> None:
    with pytest.raises(SystemExit):
        _parse_inline("MX", "SWIZZLE_A", arch=None)


def test_inline_swizzle_without_mx_does_not_need_arch() -> None:
    assert _parse_inline("SWIZZLE_A", arch=None).inline[9:] == (False, True, False)


def _dispatch_inline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, inline: tuple, arch: str | None) -> int:
    monkeypatch.setattr(cli, "resolve_hipblaslt_path", lambda **_kwargs: tmp_path)
    args = cli.CliArgs(
        tune=False,
        bench=True,
        search=False,
        workload=None,
        gemm_config=None,
        inline=inline,
        arch=arch,
        hipblaslt=str(tmp_path),
        verbose=0,
        devices=[0],
        n_slots=1,
        keep_thr=0.0,
        backend="ductile",
        search_space=None,
        workdir=str(tmp_path / "run"),
        up_thr=1.03,
        search_profile="fast",
        benchmark_duration=0.5,
        custom_lib_src=None,
        custom_lib_dir=None,
        retry=True,
        bench_freq=False,
        skip_gpu_check=True,
    )
    monkeypatch.setattr(cli, "run_bench", lambda *_a, **_k: 0)
    return cli.dispatch(args, anchor=str(tmp_path))


def test_dispatch_inline_writes_swizzled_row(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    inline = (8192, 128, 1, 8192, "F8", "B", "S", "T", "N", True, True, False)
    assert _dispatch_inline(tmp_path, monkeypatch, inline, "gfx950") == 0
    (row,) = yaml.safe_load((tmp_path / "run" / "synthetic_workload.yaml").read_text())
    assert row["swizzle_a"] == 1 and row["scaleA"] == 1001 and "swizzle_b" not in row


@pytest.mark.parametrize(
    "inline,arch",
    [
        ((8192, 128, 1, 8192, "F8", "B", "S", "T", "N", True, True, False), "gfx942"),
        ((8192, 128, 1, 8192, "F8", "B", "S", "T", "N", False, True, False), "gfx950"),  # no MX
        ((8192, 128, 1, 8190, "F8", "B", "S", "T", "N", True, True, False), "gfx950"),  # K % 128
        ((8200, 128, 1, 8192, "F8", "B", "S", "T", "N", True, True, False), "gfx950"),  # M % 16
        ((8192, 128, 1, 8192, "F8", "B", "S", "N", "N", True, True, False), "gfx950"),  # transA N
    ],
)
def test_dispatch_inline_rejects_invalid_swizzle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, inline: tuple, arch: str
) -> None:
    assert _dispatch_inline(tmp_path, monkeypatch, inline, arch) == 1


# ---------------------------------------------------------------------------
# Config generation
# ---------------------------------------------------------------------------


def _section_config(swizzle_a: bool = False, swizzle_b: bool = False) -> dict:
    return {
        "GemmProblem": _mxfp8(swizzle_a, swizzle_b),
        "ARCH": "gfx950",
        "CUs": 256,
        "XCC": 8,
        "EPILOGUES": True,
        "backend": "ductile",
        "search_space": "subtile",
        "SIZE_OPTION": 0,
    }


def test_problem_type_emits_swizzle_tensor() -> None:
    pt = ConfigSectionGenerator(_section_config(swizzle_a=True))._problem_type
    assert pt["SwizzleTensorA"] == "True" and "SwizzleTensorB" not in pt
    assert pt["MXBlockA"] == 32 and pt["MXBlockB"] == 32

    pt = ConfigSectionGenerator(_section_config(swizzle_b=True))._problem_type
    assert pt["SwizzleTensorB"] == "True" and "SwizzleTensorA" not in pt


def test_problem_type_without_swizzle_has_no_swizzle_tensor() -> None:
    pt = ConfigSectionGenerator(_section_config())._problem_type
    assert "SwizzleTensorA" not in pt and "SwizzleTensorB" not in pt


@pytest.fixture(autouse=True)
def _no_tensile_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fork params only use TensileLite for the default / range comments."""
    from geko.config_generator.fork_params import optimization_param

    monkeypatch.setattr(optimization_param, "load_tensile_metadata", lambda: {})


def _subtile_fork_params(swizzle_a: bool = False, swizzle_b: bool = False) -> dict:
    params, _ = get_optimization_params(_section_config(swizzle_a, swizzle_b) | {"StreamK": True}).generate_for_size(
        (1152, 256, 1, 5120)
    )
    return params


def test_swizzled_a_fork_params_assert_the_padding_and_keep_deep_depth_u() -> None:
    params = _subtile_fork_params(swizzle_a=True)
    assert params["AssertSummationElementMultiple"].values == [128]
    assert params["AssertFree0ElementMultiple"].values == [16]
    assert "AssertFree1ElementMultiple" not in params
    assert params["DepthU"].values == [64, 128, 256, 512, 1024]
    assert params["UseSubtileImpl"].values == [True]


def test_swizzled_b_fork_params_assert_the_padding() -> None:
    params = _subtile_fork_params(swizzle_b=True)
    assert params["AssertSummationElementMultiple"].values == [128]
    assert params["AssertFree1ElementMultiple"].values == [16]
    assert "AssertFree0ElementMultiple" not in params
    assert params["DepthU"].values == [64, 128, 256, 512, 1024]


def test_unswizzled_subtile_fork_params_are_unchanged() -> None:
    params = _subtile_fork_params()
    # DepthU 1024 wins for skinny shapes.
    assert params["DepthU"].values == [64, 128, 256, 512, 1024]
    assert not [name for name in params if name.startswith("Assert")]


def test_subtile_post_processor_keeps_the_swizzle_asserts_active() -> None:
    config = _section_config(swizzle_a=True) | {"StreamK": True}
    params, _ = get_optimization_params(config).generate_for_size((1152, 256, 1, 5120))
    params, _ = get_post_processor(config).apply(params, [], (1152, 256, 1, 5120))
    for name in ("AssertSummationElementMultiple", "AssertFree0ElementMultiple"):
        assert params[name].active


def _post_process(mi_groups: list, swizzle_a: bool = True) -> dict:
    config = _section_config(swizzle_a=swizzle_a) | {"StreamK": True}
    params, _ = get_optimization_params(config).generate_for_size((1152, 256, 1, 5120))
    params, _ = get_post_processor(config).apply(params, mi_groups, (1152, 256, 1, 5120))
    return params


def _mi_entry(**extra: ForkParameter) -> dict:
    return {"MatrixInstruction": ForkParameter(name="MatrixInstruction", values=[16, 16, 128, 1, 1, 1, 1, 1, 1]), **extra}


def test_subtile_post_processor_keeps_direct_to_vgpr_a_inactive_without_a_twin() -> None:
    assert not _post_process([_mi_entry()])["DirectToVgprA"].active


def test_subtile_post_processor_activates_direct_to_vgpr_a_next_to_a_twin() -> None:
    twin = _mi_entry(DirectToVgprA=ForkParameter(name="DirectToVgprA", values=[True]))
    params = _post_process([_mi_entry(), twin])
    assert params["DirectToVgprA"].active and params["DirectToVgprA"].values == [False]
    assert not params["DirectToVgprB"].active


def test_list_yaml_swizzle_a_forwards_direct_to_vgpr_a(tmp_path: Path) -> None:
    _, overrides = cli._rows_from_gemm_config_yaml(_write_cfg(tmp_path, SWIZZLE_A=True, DIRECT_TO_VGPR_A=True), "gfx950")
    assert overrides["DIRECT_TO_VGPR_A"] is True


# ---------------------------------------------------------------------------
# Library bench input
# ---------------------------------------------------------------------------


def _mk_mx_lib(**problem) -> Library:
    problem = {
        "TransposeA": 1,
        "TransposeB": 0,
        "DataType": 11,
        "DestDataType": 7,
        "ComputeDataType": 0,
        "HighPrecisionAccumulate": 1,
        "MXBlockA": 32,
        "MXBlockB": 32,
        **problem,
    }
    solutions = [{"SolutionIndex": 0, "StaggerU": 0, "BaseName": "foo_UserArgs"}]
    data = [None, None, "gfx950", None, problem, solutions, [2, 3, 0, 1], [[[1152, 256, 1, 5120], [0, 200.0]]], None, None, "DeviceEfficiency", "Equality"]
    return Library(data, "lib.yaml")


@pytest.mark.parametrize(
    "problem,keys",
    [
        ({"SwizzleTensorA": True}, {"swizzle_a": 1}),
        ({"SwizzleTensorB": True}, {"swizzle_b": 1}),
        ({"SwizzleTensorA": True, "SwizzleTensorB": True}, {"swizzle_a": 1, "swizzle_b": 1}),
        ({"SwizzleTensorA": False, "SwizzleTensorB": False}, {}),
        ({}, {}),
    ],
)
def test_create_bench_input_emits_swizzle_from_problem_type(tmp_path: Path, problem: dict, keys: dict) -> None:
    bench_file, verify_file = _mk_mx_lib(**problem).create_bench_input(tmp_path, verify=True)
    for path in (bench_file, verify_file):
        (row,) = yaml.safe_load(Path(path).read_text())
        assert {k: row[k] for k in SWIZZLE_FIELDS if k in row} == keys


def test_create_bench_input_emits_32x32_a_scale_with_swizzled_a(tmp_path: Path) -> None:
    lib = _mk_mx_lib(MXBlockA=32, MXBlockFreeA=32, MXBlockB=32, MXBlockFreeB=1, SwizzleTensorA=True)
    bench_file, verify_file = lib.create_bench_input(tmp_path, verify=True)
    for path in (bench_file, verify_file):
        (row,) = yaml.safe_load(Path(path).read_text())
        assert (row["scaleA"], row["scaleB"]) == (1020, 1001)
        assert row["swizzle_a"] == 1 and "swizzle_b" not in row


# ---------------------------------------------------------------------------
# summarize / search plumbing
# ---------------------------------------------------------------------------


def test_summarize_keeps_swizzle_and_writes_it_only_when_set(tmp_path: Path) -> None:
    log = _write_log(tmp_path, [_log_row(swizzleA=1), _log_row(M=2048, swizzleA=1)])
    summary, uniq = blog.summarize(tmp_path, log, output_dir=tmp_path / "swz", keep_thr=0.0, devices=[0])
    assert uniq["swizzle_a"].tolist() == [1, 1] and uniq["swizzle_b"].tolist() == [0, 0]
    gemms_csv = pd.read_csv(tmp_path / "swz" / "gemms.csv")
    assert "swizzle_a" in gemms_csv.columns and "swizzle_b" not in gemms_csv.columns

    log = _write_log(tmp_path, [_log_row()])
    _, uniq = blog.summarize(tmp_path, log, output_dir=tmp_path / "plain", keep_thr=0.0, devices=[0])
    assert uniq["swizzle_a"].tolist() == [0]
    assert list(pd.read_csv(tmp_path / "plain" / "gemms.csv").columns) == [
        c for c in GEMM_FIELDS if c not in SWIZZLE_FIELDS
    ]


def _bench_output_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [{**_log_row(), "m": 1152, "n": 256, "k": 5120, "us": 1.0}, {**_log_row(swizzle_a=1), "m": 1152, "n": 256, "k": 5120, "us": 2.0}]
    ).drop(columns=["M", "N", "K"])


def test_search_configure_forwards_swizzle_only_when_set() -> None:
    from geko import search

    plain = _bench_output_frame().iloc[[0]].drop(columns=["us"])
    (cfg,) = search.configure(plain)
    assert "swizzle_a" not in cfg and "swizzle_b" not in cfg

    swizzled = ensure_scale_columns(_bench_output_frame().iloc[[1]].drop(columns=["us"]))
    (cfg,) = search.configure(swizzled)
    assert cfg["swizzle_a"] == 1 and "swizzle_b" not in cfg


def test_search_load_processed_df_accepts_files_without_swizzle_columns(tmp_path: Path) -> None:
    from geko import search

    processed = tmp_path / "processed.csv"
    old = ensure_scale_columns(_bench_output_frame().iloc[[0]]).drop(columns=list(SWIZZLE_FIELDS) + ["us"])
    old.to_csv(processed, index=False)
    out = search._load_processed_df(processed)
    assert processed.exists()
    assert out["swizzle_a"].tolist() == [0] and out["swizzle_b"].tolist() == [0]


def test_optim_weights_accept_summary_without_swizzle_columns(tmp_path: Path) -> None:
    from geko.optim import _metrics

    summary = tmp_path / "summary.csv"
    row = {**_log_row(), "m": 1152, "n": 256, "k": 5120, "d_type": "bf16_r", "us": 1.0, "call_count": 3}
    pd.DataFrame([row]).drop(columns=["M", "N", "K"]).to_csv(summary, index=False)
    agg = _metrics._load_and_normalize_weights(summary)
    assert agg["swizzle_a"].tolist() == [0] and agg["call_count"].tolist() == [3]


def test_parse_swizzled_log_row_sends_only_the_bench_spelling(tmp_path: Path) -> None:
    path = _write_log(tmp_path, [_log_row(swizzleA=True, swizzleB=False)])
    (row,) = blog.parse(path, as_df=False)
    assert row["swizzle_a"] == 1
    assert "swizzleA" not in row and "swizzleB" not in row and "swizzle_b" not in row


def test_unswizzled_log_bench_yaml_matches_the_log_spelling(tmp_path: Path) -> None:
    path = _write_log(tmp_path, [_log_row(swizzleA=False, swizzleB=False)])
    out = tmp_path / "bench.yaml"
    blog.dump(blog.update(blog.parse(path, as_df=False))[0], out)
    assert "swizzleA: false" in out.read_text() and "swizzleB: false" in out.read_text()
    assert "swizzle_a" not in out.read_text()
