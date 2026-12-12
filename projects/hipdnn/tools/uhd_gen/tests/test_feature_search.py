# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Tests for `uhd_gen feature-search`: the candidates, the search, its gate and its recipe."""
import json

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("lightgbm")
pytest.importorskip("flatbuffers")
from uhd_gen import feature_search, progress
from uhd_gen.__main__ import main
from uhd_gen.features import evaluate_feature_rows, resolve_feature_evaluator
from uhd_gen.feature_search import (
    build_candidates,
    catalog_values_from_tree,
    search_features,
    selection_fits_bound,
    verify_recipe,
)
from uhd_gen.tests.kdp_stub import kdp
from uhd_gen.tests.progress_lines import stage_lines

#: Enough trees for the synthetic frames here; production fits take generate's count.
ROUNDS = 100


def _evaluator_path() -> str:
    try:
        return resolve_feature_evaluator()
    except ValueError as error:
        pytest.skip(str(error))


def _run_search(train, output, *options):
    """`uhd_gen feature-search` over the rows in `train`, writing `output`: its exit code and
    the report (None when the search wrote none)."""
    code = main(
        [
            "feature-search",
            "--input",
            str(train),
            "--output-dir",
            str(output),
            "--num-boost-round",
            str(ROUNDS),
            *map(str, options),
        ]
    )
    report = output / "feature_search_report.json"
    return code, json.loads(report.read_text("utf-8")) if report.exists() else None


def _rows(count=800, seed=7) -> pd.DataFrame:
    """Time depends on the grid `B*H*ceil_div(S, 64)` and on how full the padded head dim
    `ceil_div(D, 8) * 8` is; `noise` explains nothing and `q_copy` copies B."""
    rng = np.random.default_rng(seed)
    batch = rng.choice([1, 2, 4, 8], count)
    heads = rng.choice([2, 4, 8, 16], count)
    seq = rng.integers(16, 1025, count)
    dim = rng.integers(1, 129, count)
    fill = dim / (np.ceil(dim / 8) * 8)
    grid = batch * heads * np.ceil(seq / 64)
    log_time = 0.7 * np.log(grid) + 1.2 * fill + 0.03 * rng.standard_normal(count)
    published = {
        "g.q.dims[0]": batch,
        "g.q.dims[1]": heads,
        "g.q.dims[2]": seq,
        "g.q.dims[3]": dim,
        "g.noise": rng.random(count),
        "g.q_copy.dims[0]": batch,
        # Each of these is a column an exclusion rule names.
        "graph.tensors[0].dims[0]": batch,
        "g.q.numel": batch * heads * seq * dim,
        "g.scale": rng.integers(1, 5, count),
        "device.total_global_mem": np.full(count, 2**36),
    }
    frame = pd.DataFrame(published)
    frame.insert(0, "benchmark", [str(i) for i in range(count)])
    frame.insert(1, "device", "0")
    frame["features"] = [
        json.dumps(
            {
                name: (float(column[i]) if name == "g.noise" else int(column[i]))
                for name, column in published.items()
            }
        )
        for i in range(count)
    ]
    frame["tflops"] = np.exp(-log_time) * 100
    return frame


@pytest.fixture(scope="module")
def searched(tmp_path_factory):
    """The CLI run every assertion about the search reads: rows, output directory, report.
    One row per graph, so the loss is the estimate's relative error."""
    _evaluator_path()
    directory = tmp_path_factory.mktemp("search")
    frame = _rows()
    frame.to_csv(directory / "train.csv", index=False)
    output = directory / "out"
    code, report = _run_search(
        directory / "train.csv", output, "--loss", "relative_error"
    )
    assert code == 0
    return {"frame": frame, "directory": directory, "output": output, "report": report}


def test_the_search_adds_the_pad_and_grid_features_time_depends_on(searched):
    report = searched["report"]
    assert report["chosen"] == "searched", report["decision"]
    assert report["loss"] == "relative_error"
    added = report["final"]["added"]
    # The padded head dim (or what it implies: the fill or the remainder) or a grid over
    # the sequence length is what time depends on beyond the raw dims.
    assert any(
        entry["template"] in ("pad", "grid")
        and ("$g.q.dims[3]" in entry["feature"] or "$g.q.dims[2]" in entry["feature"])
        for entry in added
    ), added
    gate = report["gate"]
    assert gate["passed"] and gate["gain"] > gate["z"] * gate["gain_se"]
    assert gate["candidate_loss"] < gate["baseline_loss"]
    assert json.loads((searched["output"] / "recipe.json").read_text("utf-8")) == (
        report["recipe"]
    )
    assert "Gate" in (searched["output"] / "feature_search_report.md").read_text(
        "utf-8"
    )


def test_the_search_never_removes_a_baseline_feature(searched):
    report = searched["report"]
    baseline = report["recipe"][: report["baseline"]["features"]]
    # The default baseline is every column past the exclusion rules, the noise included.
    assert "$g.noise" in baseline and "$g.q.dims[3]" in baseline
    added = report["recipe"][report["baseline"]["features"] :]
    assert [entry["feature"] for entry in report["final"]["added"]] == [
        feature_search._canonical(entry) for entry in added
    ]


def test_excluded_columns_are_recorded_and_never_searched(searched):
    report = searched["report"]
    assert {(e["expression"], e["reason"]) for e in report["exclusions"]} == {
        ("$graph.tensors[0].dims[0]", "positional_tensor"),
        ("$g.q.numel", "derived_numel"),
        ("$g.scale", "caller_value"),
        ("$device.total_global_mem", "board_identity"),
    }
    # The positional copy of B would otherwise collapse into a duplicate group of its own.
    assert not any(
        "graph.tensors" in name
        for group in report["candidates"]["equal_candidates"]
        for name in group
    )
    assert "$g.q.numel" not in json.dumps(report["recipe"])


def test_the_same_rows_and_seed_give_the_same_recipe(searched, tmp_path):
    again = tmp_path / "again"
    code, repeat = _run_search(
        searched["directory"] / "train.csv", again, "--loss", "relative_error"
    )
    assert code == 0
    assert (again / "recipe.json").read_bytes() == (
        searched["output"] / "recipe.json"
    ).read_bytes()
    # Not only the recipe: every score came out the same.
    for key in ("ranking", "ladder", "gate"):
        assert repeat[key] == searched["report"][key], key


def test_the_recipe_evaluates_through_the_shared_evaluator_for_every_row(searched):
    frame, recipe = searched["frame"], searched["report"]["recipe"]
    _, values = evaluate_feature_rows(frame, recipe, executable=_evaluator_path())
    matrix = np.asarray(values)
    assert matrix.shape == (len(frame), len(recipe))
    assert np.isfinite(matrix).all()


def _catalog_rows(graphs=300, seed=3) -> pd.DataFrame:
    """A catalog: each graph (an extent M on one device) measured with four configurations,
    tiles of 16 to 128. A tile does work for every element of its last tile, real or not,
    and a bigger tile runs faster per element: which configuration wins depends on how full
    its last tile is, which neither M nor the tile alone tells."""
    rng = np.random.default_rng(seed)
    extent = rng.integers(1, 1000, graphs)
    speed = {16: 0.6, 32: 0.75, 64: 0.9, 128: 1.0}
    rows = []
    for graph in range(graphs):
        for tile, rate in speed.items():
            padded = np.ceil(extent[graph] / tile) * tile
            time = padded / rate * np.exp(0.01 * rng.standard_normal())
            rows.append(
                {
                    "benchmark": str(graph),
                    "device": "0",
                    "t.y.dims[0]": int(extent[graph]),
                    "t.y.dims[1]": 1,
                    "kernel.bm": tile,
                    "tflops": extent[graph] / time,
                }
            )
    return pd.DataFrame(rows)


def test_a_catalog_ranker_is_scored_by_regret_and_takes_the_tile_fill():
    frame = _catalog_rows()
    report = search_features(
        frame,
        columns=["t.y.dims[0]", "t.y.dims[1]", "kernel.bm"],
        target="tflops",
        objective="max",
        groups=frame["benchmark"],
        problems=frame["benchmark"] + "|" + frame["device"],
        boost_rounds=ROUNDS,
        feature_evaluator=_evaluator_path(),
    )
    assert report["loss"] == "regret"
    assert report["candidates"]["tile_fields"] == ["kernel.bm"]
    assert report["chosen"] == "searched", report["decision"]
    assert any(
        entry["template"] == "tile" and "$kernel.bm" in entry["feature"]
        for entry in report["final"]["added"]
    )
    assert report["gate"]["candidate_loss"] < report["gate"]["baseline_loss"]


def test_the_tile_template_pairs_extents_with_whole_kernel_fields_and_the_evaluator_agrees():
    frame = _catalog_rows(graphs=60)
    frame["t.y.dims[2]"] = np.tile([3, 5, 7, 9], 60)
    # A field that takes 0 cannot divide; a field with one value above 1 tiles nothing.
    frame["kernel.wm"] = np.tile([0, 1, 2, 4], 60)
    frame["kernel.flag"] = np.tile([1, 2, 1, 1], 60)
    columns = [
        "t.y.dims[0]",
        "t.y.dims[1]",
        "t.y.dims[2]",
        "kernel.bm",
        "kernel.wm",
        "kernel.flag",
    ]
    pool, details = build_candidates(frame, columns, [], None, 2000)
    assert details["tile_fields"] == ["kernel.bm"]
    tiles = [c for c in pool.candidates if c.template == "tile"]
    entries = [c.entry for c in tiles]
    assert "$kernel.wm" not in json.dumps(entries)
    assert "$kernel.flag" not in json.dumps(entries)
    # A dim on its own, and the product of all of y's dims but one (here, but dims[1]).
    assert {"ceil_div": ["$t.y.dims[0]", "$kernel.bm"]} in entries
    rest = {"*": ["$t.y.dims[0]", "$t.y.dims[2]"]}
    assert {"ceil_div": [rest, "$kernel.bm"]} in entries
    assert {
        "/": [rest, {"*": [{"ceil_div": [rest, "$kernel.bm"]}, "$kernel.bm"]}]
    } in entries
    verify_recipe(entries, tiles, frame, _evaluator_path())


def _catalog_frame(count=200) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    frame = pd.DataFrame(
        {
            "t.q.dims[0]": rng.integers(1, 9, count),
            "t.q.dims[1]": rng.integers(1, 33, count),
            "t.q.dims[2]": rng.integers(1, 1500, count),
            "t.q.dims[3]": rng.choice([16, 40, 64, 100, 128, 200], count),
            "t.k.dims[1]": rng.integers(1, 9, count),
            "t.k.dims[2]": rng.integers(1, 1500, count),
            "t.bias.uid": rng.choice([-1, 12], count),
        }
    )
    # Strides of q in head-major or token-major layout.
    batch, heads, seq, dim = (frame[f"t.q.dims[{i}]"].to_numpy() for i in range(4))
    major = np.arange(count) % 3 == 0
    frame["t.q.strides[0]"] = batch * 0 + heads * seq * dim
    frame["t.q.strides[1]"] = np.where(major, seq * dim, dim)
    frame["t.q.strides[2]"] = np.where(major, dim, heads * dim)
    frame["t.q.strides[3]"] = 1
    frame["device"] = np.where(np.arange(count) % 2, "0", "1")
    frame["device.cu_count"] = np.where(frame["device"] == "0", 20, 40)
    frame["kernel.tile"] = rng.choice([16, 32, 64], count)
    return frame


def test_every_template_computes_what_the_shared_evaluator_computes():
    """The search scores numpy arithmetic; the runtime evaluates the same expressions in
    C++. Each candidate of each template must agree row by row."""
    frame = _catalog_frame()
    columns = [
        name for name in frame.columns if name.startswith(("t.", "device.", "kernel."))
    ]
    columns.remove("t.bias.uid")
    pool, details = build_candidates(
        frame, columns, ["t.bias.uid"], {"head_dim_max": [64.0, 128.0, 256.0]}, 2000
    )
    assert {
        "base",
        "presence",
        "pad",
        "ratio",
        "stride_order",
        "grid",
        "tier",
        "tile",
    } == set(pool.stats)
    assert all(stat["kept"] for stat in pool.stats.values())
    assert any(
        "device.cu_count" in candidate.name
        for candidate in pool.candidates
        if candidate.template == "grid"
    )
    verify_recipe(
        [candidate.entry for candidate in pool.candidates],
        pool.candidates,
        frame,
        _evaluator_path(),
    )


def _losses(values):
    return np.asarray(values, dtype=np.float64)


def test_the_regret_picks_each_problems_best_predicted_row_and_averages_a_graphs_devices():
    # Graph 0 on two devices (problems 0, 1); graph 1 on one device with a single row.
    measured = _losses([10, 8, 5, 4, 2, 7])
    problems = np.array([0, 0, 0, 1, 1, 2])
    graphs = np.array([0, 0, 0, 0, 0, 1])
    loss = feature_search._Loss("regret", measured, "max", graphs, problems)
    # Problem 0 ranks the 8 first (regret 0.2); problem 1 ties, so its first row, the 4, is
    # the pick (regret 0); problem 2 has one row and is not scored.
    predicted = _losses([1, 3, 2, 5, 5, 9])
    np.testing.assert_allclose(
        loss.per_graph(np.arange(6), predicted), [(0.2 + 0.0) / 2]
    )
    # Under `min` the lowest prediction is the pick and the lowest measurement the oracle:
    # the 10 against 5 in problem 0, the first of the tied rows, 4 against 2, in problem 1.
    timed = feature_search._Loss("regret", measured, "min", graphs, problems)
    np.testing.assert_allclose(
        timed.per_graph(np.arange(6), predicted), [(10 / 5 - 1 + 4 / 2 - 1) / 2]
    )


def test_the_relative_error_reads_the_predicted_log_of_the_target():
    measured = _losses([10, 20, 40])
    loss = feature_search._Loss(
        "relative_error", measured, "max", np.array([0, 0, 1]), None
    )
    predicted = np.log(_losses([12, 20, 30]))
    np.testing.assert_allclose(loss.per_graph(np.arange(3), predicted), [0.1, 0.25])


def test_one_graph_has_no_spread_so_no_gain_counts():
    gain, error = feature_search._paired(_losses([0.5]), _losses([0.1]))
    assert gain == pytest.approx(0.4) and error == np.inf


def _scripted(monkeypatch, cv_gain, gate_gain, graphs=200):
    """Script every score of a search: the cross-validated loss falls by `cv_gain` with each
    added prefix, and on the gate the candidate's per-graph loss is the baseline's less the
    gain plus noise of known spread (standard error 0.01 over the graphs). `gate_gain` is the
    gain of every repeat, or a list with one per repeat. Returns the (adapter, seed) of each
    gate fit."""
    rng = np.random.default_rng(0)
    noise = rng.standard_normal(graphs)
    noise = (noise - noise.mean()) / noise.std(ddof=1) * 0.01 * np.sqrt(graphs)
    gains = gate_gain if isinstance(gate_gain, list) else None

    widths = []

    def cross_validate(trainer, loss, matrix, label, fold_of):
        # The baseline is scored first.
        widths.append(matrix.shape[1])
        return np.full(graphs, 0.5) - cv_gain * (matrix.shape[1] > widths[0])

    fits = []

    def predict(self, adapter, matrix, label, groups, train, test, seed=None):
        fits.append((adapter, seed))
        # The width and the repeat ride on the prediction to `per_graph`.
        repeat = (seed - self.seed) // feature_search.GATE_SEED_STRIDE
        return np.full(len(test), matrix.shape[1] + repeat / 10)

    def per_graph(self, rows, predicted):
        width, repeat = int(predicted[0]), round(10 * (predicted[0] % 1))
        gain = gate_gain if gains is None else gains[repeat]
        base = np.full(graphs, 0.5)
        return base if width == widths[0] else base - gain - noise

    monkeypatch.setattr(feature_search, "_cross_validate", cross_validate)
    monkeypatch.setattr(feature_search._Trainer, "predict", predict)
    monkeypatch.setattr(feature_search._Loss, "per_graph", per_graph)
    return fits


def _small_search(**options):
    frame = _rows(count=300)
    return search_features(
        frame,
        columns=["g.q.dims[2]", "g.q.dims[3]"],
        target="tflops",
        objective="max",
        groups=frame["benchmark"],
        boost_rounds=20,
        feature_evaluator=_evaluator_path(),
        **options,
    )


@pytest.mark.parametrize(
    "gate_gain, chosen", [(-0.05, "baseline"), (0.015, "baseline"), (0.025, "searched")]
)
def test_the_gate_keeps_the_baseline_unless_the_candidate_wins_by_two_standard_errors(
    monkeypatch, gate_gain, chosen
):
    """The regression test of the do-no-harm guarantee: cross-validation prefers the
    candidate every time, and the recipe is the baseline unless the gate fold, which took
    no part in the selection, finds it better by more than GATE_Z standard errors."""
    _scripted(monkeypatch, cv_gain=0.1, gate_gain=gate_gain)
    report = _small_search()
    gate = report["gate"]
    assert gate["gain_se"] == pytest.approx(0.01)
    assert gate["gain"] == pytest.approx(gate_gain)
    assert report["chosen"] == chosen
    assert report["selected"] is not None
    if chosen == "baseline":
        assert report["recipe"] == ["$g.q.dims[2]", "$g.q.dims[3]"]
        assert not report["final"]["added"]
        assert "gate" in report["decision"]
    else:
        assert len(report["recipe"]) > 2
        assert report["final"]["added"]


@pytest.mark.parametrize(
    "gains, chosen, decision",
    [
        # The average clears two standard errors, but one refit loses: a fit's luck.
        ([0.05, -0.001], "baseline", "a refit's gain does not clear 1 standard error"),
        # The average clears two, but one refit carries it all: the other gains half an error.
        ([0.05, 0.005], "baseline", "a refit's gain does not clear 1 standard error"),
        # Both refits gain, but their average falls short of two standard errors.
        ([0.015, 0.015], "baseline", "the gate gain is within 2 standard errors"),
        # The average falls short and one refit loses: the average, not a veto, decides.
        ([0.015, -0.005], "baseline", "the gate gain is within 2 standard errors"),
        # One refit alone falls short of two standard errors; their average clears it, and
        # each refit shows the gain.
        ([0.025, 0.019], "searched", "the gate passed"),
    ],
)
def test_the_gate_averages_the_refits_and_needs_every_one_to_show_the_gain(
    monkeypatch, gains, chosen, decision
):
    """A fit's own luck (an MLP's early stop) moves every graph at once, which the standard
    error over graphs cannot see: the gate averages each recipe's losses over its refits, and
    a refit that does not gain by GATE_REFIT_Z of its own standard errors vetoes it. The
    decision names which of the two kept the baseline."""
    _scripted(monkeypatch, cv_gain=0.1, gate_gain=gains)
    report = _small_search()
    gate = report["gate"]
    assert [r["gain"] for r in gate["repeats"]] == pytest.approx(gains)
    assert gate["gain"] == pytest.approx(sum(gains) / len(gains))
    assert gate["gain_se"] == pytest.approx(0.01)
    assert report["chosen"] == chosen
    assert decision in report["decision"]
    assert gate["refit_veto"] == ("refit" in decision)


def test_no_gate_is_run_when_cross_validation_finds_no_gain(monkeypatch):
    fits = _scripted(monkeypatch, cv_gain=-0.01, gate_gain=1.0)
    report = _small_search()
    assert report["selected"] is None and report["gate"] is None
    assert report["recipe"] == ["$g.q.dims[2]", "$g.q.dims[3]"]
    assert fits == []
    assert "cross-validation" in report["decision"]


@pytest.mark.parametrize("adapter", ["tree_data", "mlp_data"])
def test_the_gate_refits_the_adapter_the_recipe_will_train_with_each_seed(
    monkeypatch, adapter
):
    fits = _scripted(monkeypatch, cv_gain=0.1, gate_gain=0.1)
    report = _small_search(adapter=adapter, seed=3)
    stride = feature_search.GATE_SEED_STRIDE
    # Baseline and candidate, refitted once per repeat with the repeat's seed.
    assert fits == [
        (adapter, 3),
        (adapter, 3),
        (adapter, 3 + stride),
        (adapter, 3 + stride),
    ]
    assert report["gate"]["model"] == adapter
    assert report["model"]["gate"] == adapter


def test_the_gate_folds_hold_whole_graphs_the_selection_never_saw(monkeypatch):
    seen = []

    def predict(self, adapter, matrix, label, groups, train, test, seed=None):
        seen.append((adapter, groups[train], groups[test]))
        # Scores that differ from fit to fit, so every comparison has a spread.
        return np.random.default_rng(len(seen)).random(len(test))

    monkeypatch.setattr(feature_search._Trainer, "predict", predict)
    # Every prefix goes to the gate, and the gate never passes.
    monkeypatch.setattr(feature_search, "SELECT_Z", -np.inf)
    monkeypatch.setattr(feature_search, "GATE_Z", np.inf)
    frame = pd.concat([_rows(count=150), _rows(count=150)], ignore_index=True)
    frame["device"] = ["0"] * 150 + ["1"] * 150
    report = search_features(
        frame,
        columns=["g.q.dims[2]", "g.q.dims[3]"],
        target="tflops",
        objective="max",
        groups=frame["benchmark"],
        boost_rounds=20,
    )
    assert report["gate"] is not None
    gate = seen[-2 * feature_search.GATE_REPEATS :]
    cross_validation = seen[: -len(gate)]
    assert cross_validation and len(gate) == 2 * feature_search.GATE_REPEATS
    gate_graphs = set(gate[0][2])
    for _, train, test in cross_validation:
        # No graph is on both sides of a split, and no selection fit sees a gate graph.
        assert not set(train) & set(test)
        assert not (set(train) | set(test)) & gate_graphs
    for _, train, test in gate:
        assert set(test) == gate_graphs and not set(train) & gate_graphs


def test_the_search_needs_enough_graphs_for_its_folds():
    frame = _rows(count=40)
    with pytest.raises(ValueError, match="at least 5 training graphs"):
        search_features(
            frame,
            columns=["g.q.dims[2]"],
            target="tflops",
            objective="max",
            groups=pd.Series(["x"] * 20 + ["y"] * 20, index=frame.index),
        )


def _padded_rows(graphs: int, count: int = 400) -> pd.DataFrame:
    """`count` rows dealt over `graphs` graphs; the target follows a dim padded to 64, which
    the pad template explains, so cross-validation selects a prefix."""
    rng = np.random.default_rng(0)
    dim = rng.integers(1, 1000, count)
    other = rng.integers(1, 1000, count)
    return pd.DataFrame(
        {
            "benchmark": [f"b{i % graphs}" for i in range(count)],
            "g.q.dims[2]": dim,
            "g.q.dims[3]": other,
            "tflops": np.ceil(dim / 64) * 64 * 0.01 + other * 0.001 + 1.0,
        }
    )


def _padded_search(frame: pd.DataFrame) -> dict:
    return search_features(
        frame,
        columns=["g.q.dims[2]", "g.q.dims[3]"],
        target="tflops",
        objective="max",
        groups=frame["benchmark"],
        boost_rounds=50,
    )


@pytest.mark.parametrize("graphs", [5, 9])
def test_a_search_with_one_gate_graph_keeps_the_baseline_and_writes_its_report(
    monkeypatch, tmp_path, graphs
):
    """The graphs are dealt round-robin into 5 folds, so 5 to 9 graphs put one graph in the
    gate fold, where a gain has no standard error: the search keeps the baseline, says why,
    and writes its whole report rather than an infinite standard error the JSON writer
    refuses after `recipe.json`."""
    frame = _padded_rows(graphs)
    report = _padded_search(frame)
    paths = feature_search.write_search(report, tmp_path / "out")
    assert all(path.is_file() for path in paths.values())
    assert report["scored_graphs"] == {"selection": graphs - 1, "gate": 1}
    assert report["chosen"] == "baseline" and report["gate"] is None
    assert report["decision"] == (
        "baseline: the gate folds hold 1 graph(s) the loss scores; a gain needs at least 2"
    )
    assert report["recipe"] == ["$g.q.dims[2]", "$g.q.dims[3]"]
    # These rows do reach the gate when one graph is allowed to score there: the case the
    # minimum exists for.
    monkeypatch.setattr(feature_search, "MIN_SCORED_GRAPHS", 1)
    unguarded = _padded_search(frame)
    assert unguarded["selected"] is not None
    assert unguarded["gate"]["graphs"] == 1


def test_a_catalog_graph_counts_for_the_gate_only_with_a_problem_of_two_rows():
    measured = _losses([1, 2, 3, 4, 5])
    # Graph 0 has a problem of two rows; graph 1 has two problems of one row each.
    loss = feature_search._Loss(
        "regret", measured, "max", np.array([0, 0, 1, 1, 2]), np.array([0, 0, 1, 2, 3])
    )
    assert loss.scored(np.arange(5)) == 1
    estimate = feature_search._Loss(
        "relative_error", measured, "max", np.array([0, 0, 1, 1, 2]), None
    )
    assert estimate.scored(np.arange(5)) == 3


def test_the_gate_fits_the_mlp_ensemble_the_run_asked_for_on_whole_graphs(monkeypatch):
    """The gate's MLP is the ensemble `generate` trains: the caller's options, members
    included, the refit's own seed, and the graphs of its training rows for early stopping.
    """
    seen = {}

    class Ensemble:
        def predict(self, matrix):
            return np.zeros(len(matrix))

    def fit_mlp(matrix, label, **options):
        seen.update(options, rows=len(matrix))
        return Ensemble(), {}

    monkeypatch.setattr("uhd_gen.mlp.fit_mlp", fit_mlp)
    options = {"hidden": (8,), "epochs": 2, "members": 3}
    trainer = feature_search._Trainer(10, 5, options, seed=5)
    groups = np.array([0, 0, 1, 1, 2, 2])
    train, test = np.array([0, 1, 2, 3]), np.array([4, 5])
    predicted = trainer.predict(
        "mlp_data", np.ones((6, 2)), np.zeros(6), groups, train, test, seed=1005
    )
    assert len(predicted) == 2
    assert {key: seen[key] for key in options} == options
    assert seen["seed"] == 1005 and seen["rows"] == 4
    np.testing.assert_array_equal(seen["groups"], groups[train])


def test_a_lightgbm_fit_reads_only_its_rows_and_holds_out_whole_graphs_by_its_seed(
    monkeypatch,
):
    """A search fit trains on its own rows and stops on a slice of them: the rows of a
    seeded share of their graphs, whole, chosen by each refit's seed, and the patience
    reaches the stop. A fit that read rows outside its own (a cross-validation fold, the
    gate fold) or split a graph across the slice would score rows it saw."""
    import lightgbm

    calls = []
    real = lightgbm.train

    def train(params, data, num_boost_round, valid_sets, callbacks):
        calls.append(
            {
                "seed": params["seed"],
                "rounds": num_boost_round,
                # Column 0 of the matrix is each row's index.
                "fit": data.data[:, 0].astype(int),
                "held": valid_sets[0].data[:, 0].astype(int),
                "patience": [c.stopping_rounds for c in callbacks],
            }
        )
        return real(
            params,
            data,
            num_boost_round=num_boost_round,
            valid_sets=valid_sets,
            callbacks=callbacks,
        )

    monkeypatch.setattr(lightgbm, "train", train)
    trainer = feature_search._Trainer(3, 2, None, seed=7)
    groups = np.repeat(np.arange(20), 4)
    matrix = np.column_stack(
        [np.arange(len(groups)), np.random.default_rng(0).random(len(groups))]
    )
    label = matrix[:, 1].copy()
    # Graphs 2 to 17: the rows outside them stand for the other folds.
    rows, test = np.arange(8, 72), np.arange(8)
    trainer.predict("tree_data", matrix, label, groups, rows, test, seed=1007)
    trainer.predict("tree_data", matrix, label, groups, rows, test)
    assert [(c["seed"], c["rounds"], c["patience"]) for c in calls] == [
        (1007, 3, [2]),
        (7, 3, [2]),
    ]
    for call in calls:
        assert sorted([*call["fit"], *call["held"]]) == rows.tolist()
        assert not set(groups[call["fit"]]) & set(groups[call["held"]])
        # 15% of the 16 graphs, each with all its rows.
        assert len(set(groups[call["held"]])) == 2 and len(call["held"]) == 8
    assert set(groups[calls[0]["held"]]) != set(groups[calls[1]["held"]])


def test_a_lightgbm_fit_stops_once_its_held_out_graphs_stop_improving(monkeypatch):
    """The search's cost follows the rounds a fit needs, not --num-boost-round: on a label
    no feature explains, a fit stops `early_stopping_rounds` past its best round and
    predicts with that round."""
    import lightgbm

    rounds = []
    real = lightgbm.train

    def train(*arguments, callbacks, **options):
        counted = [*callbacks, lambda env: rounds.append(env.iteration)]
        return real(*arguments, callbacks=counted, **options)

    monkeypatch.setattr(lightgbm, "train", train)
    rng = np.random.default_rng(0)
    matrix, label = rng.random((400, 3)), rng.standard_normal(400)
    groups = np.repeat(np.arange(100), 4)
    trainer = feature_search._Trainer(2000, 10, None, seed=0)
    booster = trainer.tree(matrix, label, groups, np.arange(400))
    assert trainer.trees == [booster.best_iteration]
    assert len(rounds) == booster.best_iteration + 10 < 2000
    # The booster keeps its best round, which is what it predicts with.
    assert booster.current_iteration() == booster.best_iteration


@pytest.mark.parametrize("patience, stops", [(0, False), (-1, False), (1, True)])
def test_only_a_patience_below_one_keeps_every_round_on_every_row(
    monkeypatch, patience, stops
):
    """As `train --early-stopping 0`: below 1 there is no early stop, so a fit reads all its
    rows for every round and holds none out; a patience of 1 still stops early."""
    import lightgbm

    calls = []
    real = lightgbm.train

    def train(params, data, num_boost_round, **options):
        held = options.get("valid_sets", [None])[0]
        calls.append(
            {
                "rounds": num_boost_round,
                # Column 0 of the matrix is each row's index.
                "fit": data.data[:, 0].astype(int).tolist(),
                "held": [] if held is None else held.data[:, 0].astype(int).tolist(),
            }
        )
        return real(params, data, num_boost_round=num_boost_round, **options)

    monkeypatch.setattr(lightgbm, "train", train)
    groups = np.repeat(np.arange(20), 4)
    matrix = np.column_stack(
        [np.arange(len(groups)), np.random.default_rng(0).random(len(groups))]
    )
    label = np.random.default_rng(1).standard_normal(len(groups))
    rows = np.arange(8, 72)
    trainer = feature_search._Trainer(30, patience, None, seed=0)
    booster = trainer.tree(matrix, label, groups, rows)
    [call] = calls
    assert call["rounds"] == 30
    assert sorted(call["fit"] + call["held"]) == rows.tolist()
    assert trainer.trees == [booster.current_iteration()]
    if stops:
        # 64 rows of 16 graphs: an early stop holds out 2 of them, whole.
        assert len(call["held"]) == 8
        assert not set(groups[call["fit"]]) & set(groups[call["held"]])
        assert trainer.trees[0] < 30
    else:
        assert call["held"] == [] and trainer.trees == [30]


def test_the_report_summarises_the_fits_best_rounds():
    assert feature_search._rounds_summary([9, 1, 2, 3]) == {
        "fits": 4,
        "min": 1,
        "median": 2.5,
        "max": 9,
    }
    assert feature_search._rounds_summary([]) == {
        "fits": 0,
        "min": None,
        "median": None,
        "max": None,
    }


def test_a_search_with_a_patience_of_zero_runs_every_round(tmp_path):
    """`feature-search --early-stopping 0`, as `train --early-stopping 0`, is no early stop:
    the search runs and every LightGBM fit keeps every round."""
    _evaluator_path()
    code, report = _run_search(
        _csv(tmp_path, _rows(count=300)),
        tmp_path / "out",
        *("--loss", "relative_error", "--early-stopping", 0),
    )
    assert code == 0
    assert report["model"]["early_stopping_rounds"] == 0
    trees = report["model"]["trees"]
    assert trees["fits"] > 0 and trees["min"] == trees["max"] == ROUNDS


def test_the_search_phases_count_every_fit_of_their_totals(monkeypatch, capsys):
    """The `feature-search` and `feature-pass` lines of the real search, LightGBM faked so
    that exactly `gaining` candidates gain, for every count from none to all of them: the
    selection's fits count up to selection_fits_bound of the candidates offered and reach
    it when every one gains; the gate's count its two recipes a repeat; together they are
    every fit the report counts."""
    import lightgbm

    rng = np.random.default_rng(0)
    gaining = 0

    class Booster:
        best_iteration = 1

        def __init__(self, width):
            self.width = width

        def current_iteration(self):
            return self.best_iteration

        def feature_importance(self, kind):
            # The ranking fit's last columns are the offered candidates.
            return (np.arange(self.width) >= self.width - gaining).astype(np.float64)

        def predict(self, matrix):
            return rng.random(len(matrix))

    def train(params, data, num_boost_round, **options):
        return Booster(data.data.shape[1])

    monkeypatch.setattr(lightgbm, "train", train)
    monkeypatch.setattr(progress, "INTERVAL_SECONDS", 0.0)
    # The gate never passes, so the recipe needs no evaluator.
    monkeypatch.setattr(feature_search, "GATE_Z", np.inf)
    frame = _rows(count=300)

    def search(count, to_gate):
        nonlocal gaining
        gaining = count
        # Every selection goes to the gate, or none does.
        monkeypatch.setattr(feature_search, "SELECT_Z", -np.inf if to_gate else np.inf)
        report = search_features(
            frame,
            columns=["g.q.dims[2]", "g.q.dims[3]"],
            target="tflops",
            objective="max",
            groups=frame["benchmark"],
            boost_rounds=20,
        )
        err = capsys.readouterr().err
        return (
            report,
            stage_lines(err, "feature-search"),
            stage_lines(err, "feature-pass"),
        )

    offered = search(10**9, False)[0]["candidates"]["offered"]
    total = selection_fits_bound(offered)
    assert offered > max(feature_search.LADDER[:2])
    for count in range(offered + 1):
        to_gate = count % 2 == 1
        report, searching, passing = search(count, to_gate)
        assert len(report["ranking"]) == count
        gate_fits = 2 * feature_search.GATE_REPEATS if to_gate else 0
        assert (report["gate"] is not None) == to_gate
        selecting = report["model_fits"] - gate_fits
        assert selecting <= total
        assert searching == [
            (done, str(total), "fit") for done in [*range(selecting + 1), selecting]
        ]
        assert passing == (
            [
                (done, str(gate_fits), "fit")
                for done in [*range(gate_fits + 1), gate_fits]
            ]
            if to_gate
            else []
        )
    # Every candidate gained in the last search: the selection fitted its whole bound.
    assert selecting == total


def test_a_search_for_another_adapter_is_refused():
    frame = _rows(count=40)
    with pytest.raises(ValueError, match="linear_data"):
        search_features(
            frame,
            columns=["g.q.dims[2]"],
            target="tflops",
            objective="max",
            groups=frame["benchmark"],
            adapter="linear_data",
        )


def test_stride_order_flags_compare_adjacent_strides_before_the_innermost():
    frame = _catalog_frame()
    columns = [name for name in frame.columns if "strides" in name]
    pool, _ = build_candidates(frame, columns, [], None, 2000)
    # Adjacent pairs among strides[0..2]; the innermost stride is never compared.
    flags = [c.entry[">"] for c in pool.candidates if c.template == "stride_order"]
    assert ["$t.q.strides[1]", "$t.q.strides[2]"] in flags
    assert all("$t.q.strides[3]" not in flag for flag in flags)
    assert len(flags) == 2


def test_grid_tiles_come_from_the_catalogs_tile_fields_else_64_and_128():
    from uhd_gen.feature_search import tile_sizes

    catalog = {
        "block_m": [64, 128],
        "block_n": [32],
        "tile_k": [1, 16],
        "head_dim_max": [96, 256],
        "has_bias": [0, 1],
    }
    assert tile_sizes(catalog) == ([16, 32, 64, 128], "catalog")
    assert tile_sizes({"head_dim_max": [96, 256]}) == ([64, 128], "fallback")


def test_a_grid_tiles_one_non_innermost_axis_and_multiplies_all_the_others():
    frame = _catalog_frame()
    columns = [name for name in frame.columns if name.startswith("t.q.")]
    pool, details = build_candidates(frame, columns, [], None, 2000, tiles=[16, 32])
    grids = [
        c.entry["*"] for c in pool.candidates if c.template == "grid" and "*" in c.entry
    ]
    assert details["grid_tiles"] == [16, 32]
    assert grids
    for factors in grids:
        # B, H and S are the non-innermost axes (D has stride 1): one tiled, two whole.
        text = json.dumps(factors)
        assert len(factors) == 3 and text.count("ceil_div") == 1
        assert "dims[3]" not in text
    tiles = {
        factor["ceil_div"][1]
        for factors in grids
        for factor in factors
        if isinstance(factor, dict)
    }
    assert tiles == {16, 32}


def test_the_contiguous_axis_is_the_one_with_stride_one_not_the_last_index():
    rng = np.random.default_rng(2)
    frame = pd.DataFrame(
        {
            "t.q.dims[0]": rng.integers(1, 9, 100),
            "t.q.dims[1]": rng.integers(100, 900, 100),
            "t.q.dims[2]": rng.integers(1, 33, 100),
            "t.q.dims[3]": rng.integers(100, 900, 100),
            "t.q.strides[1]": 1,
        }
    )
    pool, _ = build_candidates(frame, list(frame.columns), [], None, 2000)
    grids = [json.dumps(c.entry) for c in pool.candidates if c.template == "grid"]
    assert grids and not any("dims[1]" in grid for grid in grids)
    assert any('{"ceil_div": ["$t.q.dims[3]"' in grid for grid in grids)


def test_the_stride_order_flag_reads_the_stride_even_when_it_equals_a_dim():
    rng = np.random.default_rng(1)
    count = 60
    batch = rng.integers(2, 9, count)
    frame = pd.DataFrame(
        {
            "t.q.dims[0]": batch,
            "t.q.strides[0]": rng.integers(1000, 2000, count),
            # Equal to the batch dim on every row.
            "t.q.strides[1]": batch,
            "t.q.strides[2]": rng.integers(1, 9, count),
            "t.q.strides[3]": 1,
        }
    )
    pool, _ = build_candidates(frame, list(frame.columns), [], None, 2000)
    flags = [c.entry for c in pool.candidates if c.template == "stride_order"]
    assert {">": ["$t.q.strides[1]", "$t.q.strides[2]"]} in flags


def test_a_grid_reads_its_own_tensors_heads_when_another_tensors_are_equal_on_the_rows():
    """Every training graph here has as many key heads as query heads, so `k.dims[1]` equals
    `q.dims[1]` on every row; the grid over q's launch must still read q's."""
    rng = np.random.default_rng(12)
    count = 200
    heads = rng.choice([2, 4, 8], count)
    frame = pd.DataFrame(
        {
            "t.k.dims[0]": rng.integers(1, 9, count),
            "t.k.dims[1]": heads,
            "t.k.dims[2]": rng.integers(1, 1500, count),
            "t.q.dims[1]": heads,
            "t.q.dims[2]": rng.integers(1, 1500, count),
        }
    )
    frame["t.q.dims[0]"] = frame["t.k.dims[0]"]
    frame["t.k.dims[3]"] = frame["t.q.dims[3]"] = rng.choice([64, 128], count)
    pool, _ = build_candidates(frame, list(frame.columns), [], None, 2000)
    assert ["$t.k.dims[1]", "$t.q.dims[1]"] in pool.equal_candidates()
    grids = {
        c.name: json.dumps(c.entry["*"])
        for c in pool.candidates
        if c.template == "grid"
    }
    q_grids = [text for text in grids.values() if "$t.q.dims[1]" in text]
    assert q_grids and all("$t.k." not in text for text in q_grids)
    k_grids = [text for text in grids.values() if "$t.k.dims[1]" in text]
    assert k_grids and all("$t.q." not in text for text in k_grids)
    # Ratios across roles are offered for the equal pair too: kv heads over query heads
    # would be constant, but the query sequence over the key sequence is not.
    assert any(
        c.entry == {"/": ["$t.k.dims[2]", "$t.q.dims[2]"]}
        or c.entry == {"/": ["$t.q.dims[2]", "$t.k.dims[2]"]}
        for c in pool.candidates
    )


def test_a_fill_is_offered_for_an_optional_dim_and_reads_one_where_it_is_unbound():
    from uhd_gen.optional import lint

    frame = _optional_rows()
    columns, identifiers, guards, _ = _optional_inputs(frame)
    pool, _ = build_candidates(
        frame,
        columns,
        identifiers,
        None,
        2000,
        feature_search.FALLBACK_TILES,
        guards,
        _evaluator_path(),
    )
    top = frame[BIAS_DIM].max()
    multiples = [m for m in feature_search.PAD_MULTIPLES if m < top]
    fills = [
        c
        for c in pool.candidates
        if c.template == "pad"
        and BIAS_DIM in json.dumps(c.entry)
        and isinstance(c.entry, dict)
        and "if" in c.entry
    ]
    assert len(fills) == len(multiples) > 1
    unbound = frame[BIAS_DIM].isna().to_numpy()
    assert unbound.any() and (~unbound).any()
    for fill in fills:
        # No padding to fill where there is no dim; the fraction of the padded dim where
        # there is one.
        assert (fill.values[unbound] == 1).all()
        assert ((fill.values[~unbound] > 0) & (fill.values[~unbound] <= 1)).all()
    entries = [c.entry for c in pool.candidates]
    verify_recipe(entries, pool.candidates, frame, _evaluator_path())
    assert lint(entries, "tflops", _evaluator_path()) == []


def test_a_tier_ladder_of_flags_or_out_of_range_values_is_not_crossed_with_the_dims():
    frame = _catalog_frame()
    columns = [name for name in frame.columns if name.startswith("t.")]
    pool, _ = build_candidates(
        frame,
        columns,
        [],
        {"has_bias": [0.0, 1.0], "far": [5000.0, 6000.0], "one_big": [1.0, 64.0]},
        2000,
    )
    assert "tier" not in pool.stats


def test_a_pad_multiple_at_or_above_the_dim_is_not_a_candidate():
    """Heads reach 32: padding them to 8 or 16 can differ, to 32 or more cannot."""
    pool, _ = build_candidates(_catalog_frame(), ["t.q.dims[1]"], [], None, 2000)
    names = {candidate.name for candidate in pool.candidates}
    assert '{"*":[{"ceil_div":["$t.q.dims[1]",16]},16]}' in names
    assert not any(
        '"$t.q.dims[1]",32]' in name or '"$t.q.dims[1]",64]' in name for name in names
    )


def test_a_candidate_the_evaluator_reads_differently_is_refused():
    frame = _catalog_frame()
    pool, _ = build_candidates(frame, ["t.q.dims[2]", "t.q.dims[3]"], [], None, 2000)
    wrong = pool.candidates[-1]
    pool.candidates[-1] = feature_search.Candidate(
        wrong.name, wrong.entry, wrong.template, wrong.values + 1.0
    )
    with pytest.raises(ValueError, match="disagrees"):
        verify_recipe(
            [candidate.entry for candidate in pool.candidates],
            pool.candidates,
            frame,
            _evaluator_path(),
        )


def test_the_tier_template_needs_a_catalog_and_says_so_when_it_has_none(tmp_path):
    frame = _catalog_frame()
    columns = [name for name in frame.columns if name.startswith("t.")]
    without, _ = build_candidates(frame, columns, [], None, 2000)
    assert "tier" not in without.stats
    with_tiers, _ = build_candidates(frame, columns, [], {"tile": [64.0, 128.0]}, 2000)
    chain = next(
        c for c in with_tiers.candidates if c.template == "tier" and "/" in c.entry
    )
    # Rounded up to the next catalog value; past the last one it stays as it is.
    assert chain.entry["/"][1]["if"][-1] == chain.entry["/"][0]
    assert set(with_tiers.stats["tier"]) >= {"generated", "kept"}


def test_the_catalog_values_come_from_the_kdp_kernels_of_one_engine(tmp_path):
    ued, other = (
        "11111111-1111-4111-8111-111111111111",
        "22222222-2222-4222-8222-222222222222",
    )

    (tmp_path / "a.ued.json").write_text(
        json.dumps({"version": "1.0", "id": ued, "name": "provider:a"}), "utf-8"
    )
    (tmp_path / "a.kdp.json").write_text(
        json.dumps(kdp("33333333-3333-4333-8333-333333333330", ued, [64, 128, 64])),
        "utf-8",
    )
    (tmp_path / "b.kdp.json").write_text(
        json.dumps(kdp("44444444-4444-4444-8444-444444444440", other, [32])), "utf-8"
    )
    assert catalog_values_from_tree(tmp_path, "provider:a") == {"tile": [64, 128]}
    assert catalog_values_from_tree(tmp_path, None) == {"tile": [32, 64, 128]}


def test_more_candidates_than_the_bound_are_refused_not_sampled():
    frame = _catalog_frame()
    columns = [name for name in frame.columns if name.startswith("t.")]
    with pytest.raises(ValueError, match="refusing rather than sampling"):
        build_candidates(frame, columns, [], None, 10)


def test_a_constant_column_is_dropped_and_columns_with_equal_values_are_all_kept():
    frame = pd.DataFrame(
        {"b": [1, 2, 3, 4], "a": [1, 2, 3, 4], "c": [5, 5, 5, 5], "d": [4, 3, 1, 2]}
    )
    pool, details = build_candidates(frame, ["b", "a", "c", "d"], [], None, 2000)
    assert [candidate.name for candidate in pool.candidates] == ["$a", "$b", "$d"]
    assert pool.equal_candidates() == [["$a", "$b"]]
    assert details["constant_columns"] == ["c"]


def test_an_expression_offered_twice_is_one_candidate():
    """Two catalog fields with the same ladder round a dim up to the same tiers."""
    frame = _catalog_frame()
    columns = [name for name in frame.columns if name.startswith("t.q.")]
    ladder = [64.0, 128.0, 256.0]
    once, _ = build_candidates(frame, columns, [], {"a": ladder}, 2000)
    twice, _ = build_candidates(frame, columns, [], {"a": ladder, "b": ladder}, 2000)
    assert [c.name for c in twice.candidates] == [c.name for c in once.candidates]
    assert twice.stats["tier"]["duplicate"] == once.stats["tier"]["kept"] > 0
    assert twice.equal_candidates() == once.equal_candidates()


BIAS_UID = "graph.nodes[0].bias.uid"
BIAS_DIM = "graph.nodes[0].bias.dims[1]"
DROPOUT = "graph.nodes[0].dropout_probability"


def _optional_rows(count=600, seed=11) -> pd.DataFrame:
    """RMSNorm-like rows whose optional bias tensor and dropout attribute are unbound on
    some of them (NaN: the row does not publish them). Time depends on whether the bias is
    bound, on how full its padded dim is, and on the dropout probability."""
    rng = np.random.default_rng(seed)
    batch = rng.choice([1, 2, 4, 8], count)
    seq = rng.integers(16, 1025, count)
    bound = rng.random(count) < 0.6
    bias_dim = rng.integers(1, 129, count)
    dropout = rng.choice([0.1, 0.2, 0.5], count)
    with_dropout = rng.random(count) < 0.5
    fill = np.where(bound, bias_dim / (np.ceil(bias_dim / 8) * 8), 0.0)
    log_time = (
        0.5 * np.log(batch * seq)
        + 0.9 * bound
        + 1.2 * fill
        + 2.0 * np.where(with_dropout, dropout, 0.0)
        + 0.03 * rng.standard_normal(count)
    )
    frame = pd.DataFrame(
        {
            "benchmark": [str(i) for i in range(count)],
            "device": "0",
            "graph.nodes[0].x.dims[0]": batch,
            "graph.nodes[0].x.dims[1]": seq,
            BIAS_UID: np.where(bound, 12.0, np.nan),
            BIAS_DIM: np.where(bound, bias_dim, np.nan),
            DROPOUT: np.where(with_dropout, dropout, np.nan),
        }
    )
    frame["tflops"] = np.exp(-log_time) * 100
    return frame


def _unguarded_reads(node, names: set) -> list:
    """The reads of `names` in a signature entry outside value_or_default's first argument."""
    if isinstance(node, str):
        return [node] if node.startswith("$") and node[1:] in names else []
    if isinstance(node, list):
        return [read for item in node for read in _unguarded_reads(item, names)]
    if not isinstance(node, dict):
        return []
    ((op, arguments),) = node.items()
    if op == "value_or_default":
        return _unguarded_reads(arguments[1:], names)
    return _unguarded_reads(arguments, names)


def _optional_inputs(frame):
    from uhd_gen.proposal import search_inputs

    return search_inputs(
        frame,
        set(frame.columns) - {"benchmark", "device", "tflops"},
        None,
        [],
        "tflops",
        _evaluator_path(),
    )


def test_a_search_guards_every_optional_read_and_a_uid_stays_a_presence_flag():
    from uhd_gen.proposal import presence_flag
    from uhd_gen.optional import lint

    frame = _optional_rows()
    columns, identifiers, guards, omitted = _optional_inputs(frame)
    # The optional columns some rows leave unbound are searched, each with the default a
    # model reads; the uid is only ever a presence flag.
    assert guards == {BIAS_UID: -1, BIAS_DIM: -1, DROPOUT: 0.0}
    assert sorted(columns) == sorted(
        [BIAS_DIM, DROPOUT, "graph.nodes[0].x.dims[0]", "graph.nodes[0].x.dims[1]"]
    )
    assert identifiers == [BIAS_UID]
    assert {
        "expression": "$" + BIAS_UID,
        "reason": "tensor_identifier",
        "read_instead": presence_flag(BIAS_UID, -1),
    } in omitted

    report = search_features(
        frame,
        columns=columns,
        presence_columns=identifiers,
        guards=guards,
        target="tflops",
        objective="max",
        groups=frame["benchmark"],
        boost_rounds=ROUNDS,
        feature_evaluator=_evaluator_path(),
    )
    recipe = report["recipe"]
    # The unbound rows stayed in the frame and the evaluator scores every one of them.
    assert report["rows"] == len(frame)
    assert lint(recipe, "tflops", _evaluator_path()) == []
    text = json.dumps(recipe)
    assert "value_or_default" in text
    # Each optional name is read, and every read of one sits inside value_or_default,
    # whatever template it is under.
    assert {name for name in guards if name in text} >= {DROPOUT, BIAS_DIM}
    assert all(_unguarded_reads(entry, set(guards)) == [] for entry in recipe), recipe
    # The uid is never read by value: the only entry that names it is the presence flag.
    uid_entries = [entry for entry in recipe if BIAS_UID in json.dumps(entry)]
    assert uid_entries == [presence_flag(BIAS_UID, -1)]


def test_a_template_over_an_optional_dim_reads_it_guarded_and_matches_the_evaluator():
    from uhd_gen.proposal import presence_flag
    from uhd_gen.optional import lint

    frame = _optional_rows()
    columns, identifiers, guards, _ = _optional_inputs(frame)
    pool, _ = build_candidates(
        frame,
        columns,
        identifiers,
        {"head_dim_max": [64.0, 128.0, 256.0]},
        2000,
        feature_search.FALLBACK_TILES,
        guards,
        _evaluator_path(),
    )
    over_dim = [c for c in pool.candidates if BIAS_DIM in json.dumps(c.entry)]
    assert {c.template for c in over_dim} >= {"base", "pad", "tier"}
    assert all(_unguarded_reads(c.entry, {BIAS_DIM}) == [] for c in over_dim)
    presence = [c for c in pool.candidates if c.template == "presence"]
    assert [c.entry for c in presence] == [presence_flag(BIAS_UID, -1)]
    # A guarded identifier is never a value column.
    assert not any(
        c.template == "base" and BIAS_UID in json.dumps(c.entry)
        for c in pool.candidates
    )
    # Rows that leave the dim unbound read the default: the flag is 0 exactly there, and
    # every candidate's numpy values are the shared evaluator's on every row.
    unbound = frame[BIAS_DIM].isna().to_numpy()
    assert unbound.any() and (~unbound).any()
    np.testing.assert_array_equal(presence[0].values, (~unbound).astype(float))
    verify_recipe(
        [c.entry for c in pool.candidates], pool.candidates, frame, _evaluator_path()
    )
    assert lint([c.entry for c in pool.candidates], "tflops", _evaluator_path()) == []


def test_the_standalone_search_publishes_the_columns_any_row_binds(tmp_path):
    frame = _optional_rows()
    # The first row leaves the optional bias and dropout unbound; other rows bind them.
    frame.loc[0, [BIAS_UID, BIAS_DIM, DROPOUT]] = np.nan
    assert frame[BIAS_DIM].notna().any() and frame[DROPOUT].notna().any()
    names = [c for c in frame.columns if c not in ("benchmark", "device", "tflops")]
    # A row's `features` map lists only the keys it binds.
    frame["features"] = [
        json.dumps({name: row[name] for name in names if pd.notna(row[name])})
        for _, row in frame.iterrows()
    ]
    assert set(json.loads(frame["features"].iloc[0])) == {
        "graph.nodes[0].x.dims[0]",
        "graph.nodes[0].x.dims[1]",
    }
    frame.to_csv(tmp_path / "train.csv", index=False)
    output = tmp_path / "out"
    code, report = _run_search(
        tmp_path / "train.csv",
        output,
        *("--loss", "relative_error", "--feature-evaluator", _evaluator_path()),
    )
    assert code == 0
    # The columns only some rows bind reach the search, each read through value_or_default:
    # two bound columns and the bias dim and dropout probability.
    assert report["candidates"]["by_template"]["base"]["generated"] == 4
    text = json.dumps(report["recipe"])
    assert BIAS_DIM in text and DROPOUT in text
    assert all(
        _unguarded_reads(entry, {BIAS_DIM, DROPOUT}) == [] for entry in report["recipe"]
    ), report["recipe"]


def test_an_optional_column_that_holds_strings_cannot_take_a_default_and_is_left_out():
    frame = _optional_rows()
    # An optional attribute published as a string: its default is a number, which the
    # encoding of a categorical cannot take.
    name = "graph.nodes[0].swish_beta"
    frame[name] = np.where(frame[DROPOUT].isna(), None, "yes")
    columns, _, guards, omitted = _optional_inputs(frame)
    assert name not in columns and name not in guards
    assert {"expression": "$" + name, "reason": "optional_categorical"} in omitted


def _csv(directory, frame, name="train.csv"):
    frame.to_csv(directory / name, index=False)
    return directory / name


def test_the_target_objective_columns_and_seed_options_reach_the_report(tmp_path):
    _evaluator_path()
    frame = _rows(count=300)
    frame["score"] = frame["tflops"]
    code, report = _run_search(
        _csv(tmp_path, frame),
        tmp_path / "out",
        *("--target", "score", "--objective", "min", "--seed", 5),
        *("--loss", "relative_error", "--early-stopping", 7),
        *("--columns", "g.q.dims[1]", "g.q.dims[2]", "g.noise"),
    )
    assert code == 0
    assert (report["target"], report["objective"]) == ("score", "min")
    assert report["seed"] == 5
    assert report["model"]["early_stopping_rounds"] == 7
    trees = report["model"]["trees"]
    # The screen, a cross-validation fit per selection fold for the baseline and each
    # ladder step, and the tree gate's refits.
    selection_folds = feature_search.FOLDS - len(feature_search.GATE_FOLDS)
    ladder = report["ladder"]
    expected = (
        1
        + (selection_folds * (1 + len(ladder)) if ladder else 0)
        + (2 * feature_search.GATE_REPEATS if report["gate"] else 0)
    )
    assert trees["fits"] == expected
    assert 1 <= trees["min"] <= trees["median"] <= trees["max"] <= ROUNDS
    # Only the named columns are read; the other published ones are not searched.
    assert report["recipe"][: report["baseline"]["features"]] == [
        "$g.noise",
        "$g.q.dims[1]",
        "$g.q.dims[2]",
    ]
    assert report["candidates"]["by_template"]["base"]["generated"] == 3


def test_a_baseline_file_is_what_the_search_adds_to(tmp_path):
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps(["$g.q.dims[3]", "$g.q.dims[2]"]), "utf-8")
    code, report = _run_search(
        _csv(tmp_path, _rows(count=300)),
        tmp_path / "out",
        *("--loss", "relative_error", "--baseline", baseline),
        "--feature-evaluator",
        _evaluator_path(),
    )
    assert code == 0
    assert report["baseline"]["features"] == 2
    assert report["recipe"][:2] == ["$g.q.dims[3]", "$g.q.dims[2]"]


def test_a_baseline_tile_feature_is_not_offered_again(monkeypatch):
    """A `--dim-tile` pair puts a tile count in the proposal; the tile template must not
    offer the same expression a second time."""
    _scripted(monkeypatch, cv_gain=-0.01, gate_gain=1.0)
    frame = _catalog_rows(graphs=60)
    columns = ["t.y.dims[0]", "t.y.dims[1]", "kernel.bm"]
    tile = {"ceil_div": ["$t.y.dims[0]", "$kernel.bm"]}

    def offered(baseline):
        return search_features(
            frame,
            columns=columns,
            target="tflops",
            objective="max",
            groups=frame["benchmark"],
            problems=frame["benchmark"] + "|" + frame["device"],
            baseline=baseline,
            boost_rounds=20,
            feature_evaluator=_evaluator_path(),
        )["candidates"]["offered"]

    plain = ["$" + name for name in columns]
    assert offered([*plain, tile]) == offered(plain) - 1


def test_a_baseline_reading_an_optional_feature_bare_is_scored_through_its_default(
    tmp_path,
):
    """`train` reads every optional feature of a recipe through value_or_default, so a
    baseline that reads one bare is scored the same way: the rows that leave it unbound
    take its default instead of failing the evaluator."""
    frame = _optional_rows()
    names = [c for c in frame.columns if c not in ("benchmark", "device", "tflops")]
    frame["features"] = [
        json.dumps({name: row[name] for name in names if pd.notna(row[name])})
        for _, row in frame.iterrows()
    ]
    assert frame[DROPOUT].isna().any()
    baseline = tmp_path / "baseline.json"
    recipe = ["$graph.nodes[0].x.dims[0]", "$" + DROPOUT]
    baseline.write_text(json.dumps(recipe), "utf-8")
    code, report = _run_search(
        _csv(tmp_path, frame),
        tmp_path / "out",
        *("--loss", "relative_error", "--baseline", baseline),
        *("--feature-evaluator", _evaluator_path()),
    )
    assert code == 0
    assert report["rows"] == len(frame)
    # The recipe keeps the baseline as written; `train` guards it the same way.
    assert report["recipe"][:2] == recipe


def test_knobs_let_the_tile_template_read_a_kernel_field(tmp_path):
    _evaluator_path()
    frame = _catalog_rows(graphs=100)
    names = ["t.y.dims[0]", "t.y.dims[1]", "kernel.bm"]
    frame["features"] = [
        json.dumps({name: int(row[name]) for name in names})
        for _, row in frame.iterrows()
    ]
    train = _csv(tmp_path, frame)
    code, without = _run_search(train, tmp_path / "without")
    assert code == 0 and without["candidates"]["tile_fields"] == []
    code, with_knob = _run_search(train, tmp_path / "with", "--knobs", "bm")
    assert code == 0 and with_knob["candidates"]["tile_fields"] == ["kernel.bm"]
    assert with_knob["loss"] == "regret"


def _two_device_rows(count=100):
    """`count` graphs, each measured on two boards: the same published features."""
    frame = pd.concat([_rows(count=count), _rows(count=count)], ignore_index=True)
    frame["device"] = ["0"] * count + ["1"] * count
    frame.loc[count:, "tflops"] *= 1.1
    return frame


def test_group_by_names_the_columns_that_together_identify_a_graph(tmp_path):
    _evaluator_path()
    train = _csv(tmp_path, _two_device_rows())
    reports = {}
    for name, columns in (
        ("default", []),
        ("both", ["--group-by", "benchmark", "device"]),
        ("reversed", ["--group-by", "device", "benchmark"]),
    ):
        code, reports[name] = _run_search(
            train, tmp_path / name, "--loss", "relative_error", *columns
        )
        assert code == 0, name
    # By default a graph is its benchmark; with both columns listed, a benchmark on each
    # board is a graph of its own, in whichever order they are listed.
    assert reports["default"]["graphs"] == 100
    assert reports["both"]["graphs"] == reports["reversed"]["graphs"] == 200
    assert reports["reversed"]["ladder"] == reports["both"]["ladder"]
    assert reports["reversed"]["recipe"] == reports["both"]["recipe"]


def test_a_group_by_column_the_rows_lack_is_refused(tmp_path, caplog):
    code, report = _run_search(
        _csv(tmp_path, _rows(count=100)),
        tmp_path / "out",
        *("--group-by", "benchmark", "board"),
    )
    assert code == 1 and report is None
    assert "board" in caplog.text


def test_max_candidates_refuses_a_larger_search(tmp_path, caplog):
    _evaluator_path()
    train = _csv(tmp_path, _rows(count=300))
    code, report = _run_search(
        train, tmp_path / "refused", "--max-candidates", 5, "--loss", "relative_error"
    )
    assert code == 1 and report is None
    assert "refusing rather than sampling" in caplog.text
    assert (
        _run_search(
            train,
            tmp_path / "allowed",
            *("--max-candidates", 2000, "--loss", "relative_error"),
        )[0]
        == 0
    )


def test_catalog_values_feed_the_tier_template(tmp_path):
    _evaluator_path()
    train = _csv(tmp_path, _rows(count=300))
    values = tmp_path / "catalog.json"
    values.write_text(json.dumps({"tile": [64, 128, 256]}), "utf-8")
    code, report = _run_search(
        train,
        tmp_path / "out",
        *("--catalog-values", values, "--loss", "relative_error"),
    )
    assert code == 0
    assert report["catalog"]["tier_fields"] == {"tile": [64.0, 128.0, 256.0]}
    assert report["catalog"]["source"] == str(values.resolve())
    assert report["candidates"]["by_template"]["tier"]["generated"] > 0
    assert report["candidates"]["grid_tiles"] == {
        "tiles": [64, 128, 256],
        "source": "catalog",
    }


def test_a_descriptor_tree_feeds_the_tier_template_with_the_kernels_of_one_engine(
    tmp_path,
):
    _evaluator_path()
    ued, other = (
        "11111111-1111-4111-8111-111111111111",
        "22222222-2222-4222-8222-222222222222",
    )
    tree = tmp_path / "tree"
    tree.mkdir()
    (tree / "a.ued.json").write_text(
        json.dumps({"version": "1.0", "id": ued, "name": "provider:a"}), "utf-8"
    )
    (tree / "a.kdp.json").write_text(
        json.dumps(kdp("33333333-3333-4333-8333-333333333330", ued, [64, 128])), "utf-8"
    )
    (tree / "b.kdp.json").write_text(
        json.dumps(kdp("44444444-4444-4444-8444-444444444440", other, [32, 256])),
        "utf-8",
    )
    train = _csv(tmp_path, _rows(count=300))
    code, report = _run_search(
        train,
        tmp_path / "one",
        *("--descriptor-tree", tree, "--engine", "provider:a"),
        *("--loss", "relative_error"),
    )
    assert code == 0
    assert report["catalog"]["tier_fields"] == {"tile": [64.0, 128.0]}
    assert report["catalog"]["source"] == str(tree.resolve())
    code, report = _run_search(
        train,
        tmp_path / "all",
        *("--descriptor-tree", tree, "--loss", "relative_error"),
    )
    assert code == 0
    assert report["catalog"]["tier_fields"] == {"tile": [32.0, 64.0, 128.0, 256.0]}


def test_two_catalogs_are_refused(tmp_path):
    values = tmp_path / "catalog.json"
    values.write_text("{}", "utf-8")
    code, report = _run_search(
        _csv(tmp_path, _rows(count=100)),
        tmp_path / "out",
        *("--catalog-values", values, "--descriptor-tree", tmp_path),
    )
    assert code == 1 and report is None


def test_the_adapter_reaches_the_gate(tmp_path, monkeypatch):
    _evaluator_path()
    fits = _scripted(monkeypatch, cv_gain=0.1, gate_gain=0.1)
    train = _csv(tmp_path, _rows(count=300))
    code, report = _run_search(
        train,
        tmp_path / "mlp",
        *("--adapter", "mlp_data", "--loss", "relative_error"),
    )
    assert code == 0
    assert report["gate"]["model"] == "mlp_data"
    assert {adapter for adapter, _ in fits} == {"mlp_data"}
    assert len(fits) == 2 * feature_search.GATE_REPEATS


def test_a_regret_needs_a_problem_with_two_rows_to_rank(tmp_path, caplog):
    _evaluator_path()
    # One row per graph and device: an engine estimate's rows, which no regret ranks.
    code, report = _run_search(_csv(tmp_path, _rows(count=100)), tmp_path / "out")
    assert code == 1 and report is None
    assert "no problem has two rows to rank" in caplog.text


def test_an_existing_output_directory_is_refused(tmp_path):
    (tmp_path / "out").mkdir()
    code, report = _run_search(_csv(tmp_path, _rows(count=100)), tmp_path / "out")
    assert code == 1 and report is None
