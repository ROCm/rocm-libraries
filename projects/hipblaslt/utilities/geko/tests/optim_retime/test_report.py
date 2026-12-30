# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Report rows and decision text (geko.optim.retime.report)."""

from __future__ import annotations

from geko.optim.retime.decision import (
    RETIME_MIN_GAIN,
    Decisions,
    choose_variant,
    decide,
)
from geko.optim.retime.report import (
    RETIME_COLUMNS,
    decision_log,
    decision_text,
    size_rows,
)
from tests.optim_retime.helpers import SEED, beta_competition, competition


def test_the_report_rows_name_the_group_kinds_and_the_decisions() -> None:
    measurements = competition(plain_off_us=85.0)
    chosen, decisions = decide(measurements, RETIME_MIN_GAIN, "beta")
    rows = size_rows("build", "lib.yaml", [1152, 64, 1, 5120], measurements, chosen, decisions)
    assert len(rows) == len(measurements)
    assert all(list(row) == list(RETIME_COLUMNS) for row in rows)
    assert [row["seed"] for row in rows] == [m.variant.seed for m in measurements]
    assert [row["plain_launch_sibling"] for row in rows] == [
        m.variant.plain_launch_sibling for m in measurements
    ]
    assert [row["direct_store_sibling"] for row in rows] == [
        m.variant.sibling for m in measurements
    ]
    assert [row["us_beta"] for row in rows] == [m.us_beta for m in measurements]
    (chosen_row,) = [row for row in rows if row["chosen"]]
    assert chosen_row["plain_launch_sibling"] and chosen_row["seed"]
    assert chosen_row["decision"] == "switched_plain_launch_off"
    assert (chosen_row["decision_beta"], chosen_row["decision_plain_launch"]) == (
        "kept",
        "plain_launch_slower",
    )
    assert chosen_row["decision_bias"] == ""
    assert [row["decision"] for row in rows if not row["chosen"]] == [""] * (len(rows) - 1)


def test_the_decision_text_names_the_sibling_kinds() -> None:
    measurements = competition(plain_off_us=85.0)
    chosen, _ = decide(measurements, RETIME_MIN_GAIN, "beta")
    text = decision_text(measurements, chosen, "switched_plain_launch_off", RETIME_MIN_GAIN)
    assert text == f"switched to DataParallel/XCC 1 without PlainLaunch (seed {SEED})"
    dse_off = measurements[5]
    text = decision_text(measurements, dse_off, "switched_direct_store_off", RETIME_MIN_GAIN)
    assert text == f"switched to DataParallel/XCC 1 without DirectStoreEpilogue (seed {SEED})"


def test_a_kept_text_ignores_the_siblings_of_either_kind() -> None:
    measurements = competition(seed_us=99.5, other_seed_us=99.5)
    chosen, decision = choose_variant(measurements, RETIME_MIN_GAIN)
    text = decision_text(measurements, chosen, decision, RETIME_MIN_GAIN)
    assert "XCC 8" not in text
    assert text.startswith("kept DataParallel/XCC 1 (best DataParallel/XCC 2 at")


def test_the_seed_beta_decision_is_reported_on_the_chosen_row_and_in_the_text_and_log() -> None:
    measurements = beta_competition(ga_beta=106.0)
    chosen, decisions = decide(measurements, RETIME_MIN_GAIN, "beta")
    rows = size_rows("build", "lib.yaml", [1792, 4, 1, 5120], measurements, chosen, decisions)
    assert [row["decision_seed_beta"] for row in rows] == ["", "", "seed_beta_faster"]
    assert [row["decision"] for row in rows] == ["", "", "switched_seed_beta"]
    text = decision_text(measurements, chosen, decisions.main, RETIME_MIN_GAIN)
    assert text == (
        f"switched to DataParallel/XCC 4 (seed {SEED}) (beta 1 launch faster than the tuned kernel's)"
    )
    assert decision_log(decisions) == " (seed beta: seed_beta_faster)"
    assert decision_log(Decisions("kept")) == ""
