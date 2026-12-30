# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Gate launches of the re-timing (geko.optim.retime.timing)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

from geko.optim.retime import timing
from geko.optim.retime.build import aux_library
from geko.optim.retime.timing import TimingContext, gate_launch, time_variants
from geko.optim.retime.variants import Variant, make_variants
from tests.optim_retime.helpers import BIAS_PROBLEM, DEFAULT_PAIR, load_fixture


def _row(m: int) -> dict:
    return {"M": m, "N": 64, "K": 5120, "batch_count": 1, "d_type": "bf16_r", "beta": 0.0}


def test_beta_rows_are_made_for_the_sizes_with_a_sibling() -> None:
    rows = [_row(1), _row(2), _row(3)]
    with_dse_sibling = [
        Variant(*DEFAULT_PAIR, {}, baseline=True),
        Variant(*DEFAULT_PAIR, {}, sibling=True),
    ]
    with_plain_sibling = [Variant(*DEFAULT_PAIR, {}, plain_launch_sibling=True)]
    without = [Variant(*DEFAULT_PAIR, {}, baseline=True)]
    size_variants = [with_dse_sibling, without, with_plain_sibling]
    gate_rows, gate_variants = timing._gate_launches(rows, size_variants, {"UseBias": 0}, "beta")
    assert [(row["M"], row["beta"]) for row in gate_rows] == [(1, 1.0), (3, 1.0)]
    assert gate_variants == [with_dse_sibling, with_plain_sibling]
    assert [row["beta"] for row in rows] == [0.0, 0.0, 0.0]
    assert not any("bias_vector" in row for row in gate_rows)


def test_bias_rows_are_unchanged_for_a_bias_problem() -> None:
    variants = [Variant(*DEFAULT_PAIR, {}, sibling=True)]
    (row,), _ = timing._gate_launches([_row(1)], [variants], BIAS_PROBLEM, "bias")
    assert row["bias_vector"] is True and row["bias_type"] == "bf16_r"
    assert row["scaleAlpha_vector"] is True and row["beta"] == 0.0


def test_a_non_plain_problem_has_no_gate_rows() -> None:
    variants = [Variant(*DEFAULT_PAIR, {}, sibling=True)]
    assert timing._gate_launches([_row(1)], [variants], {"UseScaleAlphaVec": 1}, None) == ([], [])


def test_a_size_row_with_a_beta_cannot_be_a_beta_gate_row() -> None:
    with pytest.raises(ValueError, match="beta 0.5"):
        timing._gate_row({**_row(1), "beta": 0.5}, {}, "beta")


@pytest.mark.parametrize(
    "problem, gate",
    [
        ({}, "beta"),
        ({"UseBias": 1}, "bias"),
        (BIAS_PROBLEM, "bias"),
        ({"UseScaleAlphaVec": 1}, None),
        ({"UseScaleAB": "Scalar"}, None),
        ({"Activation": True}, None),
        ({"ActivationType": "all"}, None),
    ],
)
def test_the_gate_launch_of_a_problem(problem: dict, gate: str | None) -> None:
    assert gate_launch({**load_fixture().problem, **problem}) == gate


@pytest.mark.parametrize(
    ("gate", "column", "values", "plain_us", "gated_us"),
    [
        ("beta", "beta", [0.0, 1.0], [10.0], [11.0]),
        ("bias", "bias_vector", [0, 1], [10.0], [11.0]),
    ],
)
def test_split_gate_separates_gate_rows_by_the_echoed_column(
    gate: str, column: str, values: list, plain_us: list, gated_us: list
) -> None:
    other = {"beta": [0.0, 0.0], "bias_vector": [0, 0]}
    results = pd.DataFrame({"m": [1, 1], **other, column: values, "us": [10.0, 11.0]})
    plain, gated = timing._split_gate(results, gate)
    assert plain["us"].tolist() == plain_us and gated["us"].tolist() == gated_us


def test_split_gate_ignores_the_column_of_the_other_gate() -> None:
    results = pd.DataFrame(
        {"m": [1, 1], "beta": [0.0, 1.0], "bias_vector": [0, 0], "us": [10.0, 11.0]}
    )
    plain, gated = timing._split_gate(results, "bias")
    assert len(plain) == 2 and gated.empty


@pytest.mark.parametrize("gate", ["bias", "beta"])
def test_split_gate_without_the_column_raises(gate: str) -> None:
    results = pd.DataFrame({"m": [1], "us": [10.0]})
    with pytest.raises(ValueError, match="no '(bias_vector|beta)' column"):
        timing._split_gate(results, gate)


@pytest.mark.parametrize("results", [pd.DataFrame({"m": [1], "us": [10.0]}), pd.DataFrame()])
def test_split_gate_without_gate_rows_needs_no_column(results: pd.DataFrame) -> None:
    plain, gated = timing._split_gate(results, None)
    assert len(plain) == len(results) and gated.empty


def test_split_gate_of_an_empty_result_keeps_it_plain() -> None:
    plain, gated = timing._split_gate(pd.DataFrame(), "beta")
    assert plain.empty and gated.empty


def _solo_bench(crash_gate: bool, crash_plain: bool):
    """A bench that fails on multi-row files, and on the solo files of the launches asked for."""

    def run(
        hipblaslt_path,
        path,
        output,
        custom_lib_dir=None,
        devices=None,
        cache=False,
        icache_rotate=0,
    ):
        rows = yaml.safe_load(Path(path).read_text())
        gated = any(row.get("beta") for row in rows)
        if len(rows) > 1 or (gated and crash_gate) or (not gated and crash_plain):
            raise ValueError("boom")
        row = rows[0]
        return pd.DataFrame(
            [
                {
                    "m": row["M"],
                    "n": row["N"],
                    "batch_count": 1,
                    "k": row["K"],
                    "solutionIdx": "3",
                    "beta": row["beta"],
                }
            ]
        )

    return run


@pytest.mark.parametrize("crash_gate, crash_plain", [(True, False), (False, True)])
def test_a_crashed_solo_gate_launch_does_not_crash_the_plain_timing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, crash_gate: bool, crash_plain: bool
) -> None:
    monkeypatch.setattr(timing.bench, "run", _solo_bench(crash_gate, crash_plain))
    row = {**_row(1), "solution_index": 3}
    ctx = TimingContext(Path("/hip"), 0, 0.03, 1)
    results, crashed = timing._run_rows(
        ctx, [row, {**row, "beta": 1.0}], tmp_path / "r.yaml", tmp_path
    )
    key = (1, 64, 1, 5120, 3)
    assert crashed == ({key} if crash_plain else set())
    assert results["beta"].tolist() == ([1.0] if crash_plain else [0.0])
    assert len(list(tmp_path.glob("r_solo*.yaml"))) == 2


def test_time_variants_with_a_gate_but_no_gate_rows_does_not_raise(
    fake_policy, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    lib = load_fixture()
    groups = {0: make_variants(lib.solutions[0], lib.default_solution)}
    aux = aux_library(lib, groups)
    assert gate_launch(aux.problem) == "beta"

    def run_rows(ctx, rows, path, lib_dir):
        # The results lack the beta column, which only matters if gate rows were run.
        frame = pd.DataFrame(
            [
                {
                    "m": r["M"],
                    "n": r["N"],
                    "batch_count": 1,
                    "k": r["K"],
                    "solutionIdx": str(r["solution_index"]),
                    "us": 10.0,
                    "hipblaslt-Gflops": 1.0,
                    "norm_error": 0.0,
                    "atol": "passed",
                    "rtol": "passed",
                }
                for r in rows
            ]
        )
        return frame, set()

    monkeypatch.setattr(timing, "_run_rows", run_rows)
    no_siblings = [[v for v in groups[0] if v.state is not None and not v.is_sibling]]
    ctx = TimingContext(Path("/hip"), 0, 0.03, 1)
    (measured,) = time_variants(ctx, aux, no_siblings, tmp_path, tmp_path)
    assert all(m.status == "timed" and m.us_beta is None for m in measured.values())
