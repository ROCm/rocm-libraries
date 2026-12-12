# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""`UHD_PROGRESS` lines: what a scheduler or pipeline reading stderr can rely on."""
import io

import pytest

from uhd_gen import progress
from uhd_gen.progress import Phase, progress_line
from uhd_gen.tests.progress_lines import PATTERN
from uhd_gen.tests.progress_lines import readings as _readings


class _Clock:
    def __init__(self, now: float) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def test_a_line_parses_as_its_consumer_reads_it():
    known = PATTERN.match(progress_line("train", 3, 500, "cv-round", 1700000000))
    assert known.groupdict() == {
        "stage": "train",
        "done": "3",
        "total": "500",
        "unit": "cv-round",
        "ts": "1700000000",
    }
    assert (
        PATTERN.match(progress_line("feature-search", 0, None, "fit", 1))["total"]
        == "?"
    )


def test_a_phase_prints_its_start_and_end_and_at_most_once_per_interval_between():
    clock, stream = _Clock(1000.0), io.StringIO()
    phase = Phase(
        "train", 10, "round", clock=clock, ticker=clock, stream=stream, interval=30
    )
    phase.start()
    for now, done in ((1010, 1), (1030, 2), (1031, 3), (1061, 3), (2000, 3), (2001, 1)):
        clock.now = now
        phase.advance(done)
    clock.now = 2002.5
    phase.end()
    readings = [(int(r["done"]), int(r["ts"])) for r in _readings(stream.getvalue())]
    # 1010 is inside the interval; 1031 too; 2000 has not moved; done never falls back.
    assert readings == [(0, 1000), (2, 1030), (3, 1061), (3, 2002)]
    assert {r["total"] for r in _readings(stream.getvalue())} == {"10"}


def test_a_wall_clock_stepped_back_does_not_silence_a_phase():
    """The lines are spaced on a monotonic clock and stamped with the wall clock."""
    wall, ticker, stream = _Clock(5000.0), _Clock(10.0), io.StringIO()
    phase = Phase(
        "train", 10, "round", clock=wall, ticker=ticker, stream=stream, interval=30
    )
    phase.start()
    wall.now, ticker.now = 1000.0, 45.0  # an NTP step back an hour; 35 s did pass
    phase.advance(4)
    readings = [(int(r["done"]), int(r["ts"])) for r in _readings(stream.getvalue())]
    assert readings == [(0, 5000), (4, 1000)]


def test_a_phase_that_raises_prints_no_end_line():
    stream = io.StringIO()
    with pytest.raises(RuntimeError):
        with Phase("evaluate", 4, "problem", stream=stream) as phase:
            phase.advance(2)
            raise RuntimeError("scoring failed")
    assert [r["done"] for r in _readings(stream.getvalue())] == ["0"]


class _BrokenPipe(io.StringIO):
    """stderr whose reader went away: every write raises."""

    def write(self, text):
        raise BrokenPipeError(32, "Broken pipe")


def _closed_stream():
    stream = io.StringIO()
    stream.close()
    return stream


@pytest.mark.parametrize("failing", [_BrokenPipe, _closed_stream, None])
def test_a_stderr_that_cannot_be_written_never_stops_the_run_and_silences_progress(
    monkeypatch, failing
):
    """A broken pipe, a closed stream or no stderr at all (`2>&-`): every phase call returns,
    and no later line is tried, even on a stream that works."""
    monkeypatch.setattr(progress, "_silenced", False)
    if failing is None:
        monkeypatch.setattr(progress.sys, "stderr", None)
        phase = Phase("train", 3, "round", interval=0)
    else:
        phase = Phase("train", 3, "round", stream=failing(), interval=0)
    phase.start()
    phase.advance(1)
    phase.end(3)
    later = io.StringIO()
    with Phase("evaluate", 2, "problem", stream=later, interval=0) as phase:
        phase.advance(1)
    assert later.getvalue() == ""


def _train_lines(capsys, unit: str) -> list[dict]:
    captured = capsys.readouterr()
    assert progress.PREFIX not in captured.out
    return [r for r in _readings(captured.err) if r["unit"] == unit]


def test_a_lightgbm_fit_reports_every_round_it_runs(monkeypatch, capsys):
    pytest.importorskip("lightgbm")
    np = pytest.importorskip("numpy")
    pd = pytest.importorskip("pandas")
    from uhd_gen.train_uhd import train_model

    monkeypatch.setattr(progress, "INTERVAL_SECONDS", 0.0)
    frame = pd.DataFrame({"x": np.repeat([1.0, 2.0, 3.0], 100)})
    frame["tflops"] = frame["x"] * 50.0
    budget, patience = 2000, 5
    model = train_model(
        frame,
        ["x"],
        "tflops",
        num_boost_round=budget,
        early_stopping_rounds=patience,
        report_progress=True,
    )
    trees = model.num_trees()
    assert 0 < trees < budget

    cv = _train_lines(capsys, "cv-round")
    # Read once: the final fit's lines went to the same capture.
    assert {r["stage"] for r in cv} == {"train"}
    assert {r["total"] for r in cv} == {str(budget)}
    done = [int(r["done"]) for r in cv]
    assert done == sorted(done) and done[0] == 0
    # Early stopping ends the cross-validation `patience` rounds after the best one, and
    # that last round is counted.
    assert done[-1] == trees + patience


def test_the_final_fit_reports_its_rounds_out_of_the_count_cross_validation_chose(
    monkeypatch, capsys
):
    pytest.importorskip("lightgbm")
    np = pytest.importorskip("numpy")
    pd = pytest.importorskip("pandas")
    from uhd_gen.train_uhd import train_model

    monkeypatch.setattr(progress, "INTERVAL_SECONDS", 0.0)
    frame = pd.DataFrame({"x": np.repeat([1.0, 2.0, 3.0], 100)})
    frame["tflops"] = frame["x"] * 50.0
    budget, patience = 2000, 5
    model = train_model(
        frame,
        ["x"],
        "tflops",
        num_boost_round=budget,
        early_stopping_rounds=patience,
        report_progress=True,
    )
    trees = model.num_trees()
    # Early stopping chose fewer trees than the budget, so the two totals differ.
    assert 0 < trees < budget
    lines = _readings(capsys.readouterr().err)
    cv = [int(r["done"]) for r in lines if r["unit"] == "cv-round"]
    # The cross-validation's end line repeats its last round, then the final fit starts.
    assert cv[-2:] == [trees + patience] * 2
    assert [r["unit"] for r in lines].index("round") == len(cv)
    final = [r for r in lines if r["unit"] == "round"]
    assert {r["total"] for r in final} == {str(trees)}
    assert [int(r["done"]) for r in final] == list(range(trees + 1)) + [trees]


def test_a_fit_not_asked_to_report_prints_nothing(capsys):
    """Feature search fits many models; only a model being trained reports."""
    pytest.importorskip("lightgbm")
    np = pytest.importorskip("numpy")
    pd = pytest.importorskip("pandas")
    from uhd_gen.mlp import fit_mlp
    from uhd_gen.train_uhd import train_model

    frame = pd.DataFrame({"x": np.repeat([1.0, 2.0, 3.0], 20)})
    frame["tflops"] = frame["x"] * 50.0
    train_model(frame, ["x"], "tflops", num_boost_round=5)
    fit_mlp(frame[["x"]].to_numpy(), np.log(frame["tflops"]), epochs=2, members=1)
    assert progress.PREFIX not in capsys.readouterr().err


def test_an_mlp_fit_reports_epochs_of_every_member(monkeypatch, capsys):
    np = pytest.importorskip("numpy")
    from uhd_gen.mlp import fit_mlp

    monkeypatch.setattr(progress, "INTERVAL_SECONDS", 0.0)
    rng = np.random.default_rng(0)
    matrix = rng.normal(size=(150, 3))
    # Noise: each member stops early, long before its epoch budget.
    _, fit = fit_mlp(
        matrix,
        rng.normal(size=150),
        epochs=300,
        members=2,
        hidden=(8,),
        report_progress=True,
    )
    assert all(member["epochs_run"] < 300 for member in fit["member_fits"])
    lines = _train_lines(capsys, "epoch")
    assert {r["total"] for r in lines} == {"600"}
    done = [int(r["done"]) for r in lines]
    assert done == sorted(done)
    assert done[0] == 0 and done[-1] == 600
    first, second = (member["epochs_run"] for member in fit["member_fits"])
    assert first in done
    # The second member's epochs count on from the first's budget.
    assert 300 + second in done


def test_the_selection_never_fits_more_than_its_reported_total():
    """Whichever candidates gain, from none to every one offered: the ranking fit, then a
    cross-validation (a fit per selection fold) of the baseline and of each ladder prefix.
    The bound is reached when every candidate gains."""
    from uhd_gen.feature_search import (
        FOLDS,
        GATE_FOLDS,
        LADDER,
        _ladder,
        selection_fits_bound,
    )

    per_fold = FOLDS - len(GATE_FOLDS)
    assert selection_fits_bound(0) == 0
    for offered in range(1, 2 * max(LADDER) + 2):
        bound = selection_fits_bound(offered)
        fits = [
            1 + (per_fold * (1 + len(_ladder(ranked))) if ranked else 0)
            for ranked in range(offered + 1)
        ]
        assert max(fits) == fits[-1] == bound, offered
