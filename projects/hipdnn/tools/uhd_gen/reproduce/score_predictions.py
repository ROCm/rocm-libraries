"""Does the engine whose model predicts the better value actually run better?

Joins a bake-off's predictions with per-engine measured L1 corpora and reports, per ranking
metric and per regime, over graphs two or more engines predicted and measured: agreement of
predicted and measured winners, and the regret of the predicted pick. A measured row counts
only toward the metric its collection was selected under.

An L1 row is the engine's own untuned pick, so that regret is the cost of choosing the
engine. With --tuned, an engine's L2 sweep (every kernel configuration it offers, timed) on
the same corpus adds what full tuning would reach: the configuration regret of the engine
picked (its untuned pick against its best configuration) and the total regret (the pick
against the best configuration of any engine). An engine without a sweep enters at its
untuned value, and the report counts the graphs where every engine was tuned.

An engine measured (--measured; its sweep under --tuned) but never predicted has no model,
so the heuristic can never pick it. Its graphs are scored against the fastest of every
measured engine as well, untuned and tuned: the difference is what the heuristic loses for
want of a model. A graph with one modelled engine and an engine without a model counts
there, never in the agreement and regret above.

Usage:
    python score_predictions.py --manifest corpus/manifest.json --predictions predictions.json \
        --measured out-miopen/l1/corpus_tflops.csv --measured out-miopen/l1/corpus_time.csv \
        --measured out-other/l1/corpus.csv \
        [--tuned hipkernel:other=out-other/l2/corpus.csv]
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys

import pandas as pd

# The runtime's metric registry, from this checkout rather than a second copy.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from uhd_gen.ranking_metrics import RANKING_METRICS  # noqa: E402


def _regret(metric, best: float, picked: float) -> float:
    """How much worse the pick is than the best, as a fraction, in the metric's direction."""
    return (
        (best - picked) / best if metric.objective == "max" else (picked - best) / best
    )


def _measured(paths, by_benchmark, metrics):
    """metric -> graph name -> engine -> the engine's measured value in that metric."""
    measured = {name: collections.defaultdict(dict) for name in metrics}
    for path in paths:
        # Benchmark keys are unsigned 64-bit hashes: read as text, so a column pandas would
        # infer as float (a blank key, or uint64 and int64 shards concatenated) keeps them exact.
        frame = pd.read_csv(path, dtype={"benchmark": str})
        if "binding" in frame:
            frame["_metric"] = frame["binding"].map(
                lambda value: json.loads(value).get("metric")
            )
        else:
            raise SystemExit(
                f"{path}: no binding column, so the metric it was collected under is unknown"
            )
        for (metric_name, engine, benchmark), group in frame.groupby(
            ["_metric", "engine_name", "benchmark"]
        ):
            if metric_name not in measured:
                continue
            metric = RANKING_METRICS[metric_name]
            values = pd.to_numeric(group[metric.label], errors="coerce").dropna()
            name = by_benchmark.get(str(benchmark))
            if name and not values.empty:
                best = values.max() if metric.objective == "max" else values.min()
                measured[metric_name][name][engine] = float(best)
    return measured


def _tuned(specs, by_benchmark, metrics):
    """metric -> graph name -> engine -> the engine's best valid configuration in that metric.

    An L2 sweep row is one configuration timed on its own, so its throughput and its time
    describe the same run: every metric reads every row. A row the sweep found invalid, or
    whose numerical check failed, carries no timing and is never the best.
    """
    tuned = {name: collections.defaultdict(dict) for name in metrics}
    for spec in specs:
        engine, separator, path = spec.partition("=")
        if not separator or not engine or not path:
            raise SystemExit(f"--tuned {spec!r}: expected ENGINE=path/to/l2/corpus.csv")
        frame = pd.read_csv(path, dtype={"benchmark": str})
        if "is_valid" in frame:
            frame = frame[frame["is_valid"].astype(str).str.lower() == "true"]
        for benchmark, group in frame.groupby("benchmark"):
            name = by_benchmark.get(str(benchmark))
            if not name:
                continue
            for metric_name in metrics:
                metric = RANKING_METRICS[metric_name]
                if metric.label not in group:
                    continue
                values = pd.to_numeric(group[metric.label], errors="coerce").dropna()
                values = values[values > 0]
                if values.empty:
                    continue
                best = values.max() if metric.objective == "max" else values.min()
                held = tuned[metric_name][name].get(engine)
                if held is None or (
                    best > held if metric.objective == "max" else best < held
                ):
                    tuned[metric_name][name][engine] = float(best)
    return tuned


def _report(metric, rows) -> None:
    frame = pd.DataFrame(rows)
    agree = int(frame["agree"].sum())
    print(f"\n=== {metric.name} ({metric.units}, {metric.objective}) ===")
    print(f"contested graphs scored by two or more engines: {len(frame)}")
    print(
        f"  predicted winner == measured winner : {agree} ({100 * agree / len(frame):.1f}%)"
    )
    wrong = frame[~frame["agree"]]
    if not wrong.empty:
        print(f"  wrong pick                         : {len(wrong)}")
        print(
            f"  regret when wrong                  : mean {100 * wrong['regret'].mean():.1f}%"
            f", p95 {100 * wrong['regret'].quantile(0.95):.1f}%"
            f", max {100 * wrong['regret'].max():.1f}%"
        )
    # What a user feels: zero where the pick is right, the shortfall where it is not.
    print(f"  mean regret over ALL scored        : {100 * frame['regret'].mean():.2f}%")
    if "total_regret" in frame:
        tuned = int(frame["all_tuned"].sum())
        print(
            f"  against full tuning (--tuned)      : every engine tuned on {tuned} graphs"
        )
        print(
            f"    configuration regret of the pick : mean {100 * frame['config_regret'].mean():.2f}%"
        )
        print(
            f"    total regret                     : mean {100 * frame['total_regret'].mean():.2f}%"
            f", p95 {100 * frame['total_regret'].quantile(0.95):.1f}%"
        )
        moved = int((frame["tuned_winner"] != frame["measured_winner"]).sum())
        print(f"    tuning changes the fastest engine: {moved} graphs")

    print(f"\n{'regime':<26} {'graphs':>7} {'agree':>7}   measured winners")
    for name, group in frame.groupby("regime"):
        spread = ", ".join(
            f"{k} {v}"
            for k, v in collections.Counter(group["measured_winner"]).most_common()
        )
        print(
            f"{name:<26} {len(group):>7} {100 * group['agree'].mean():>6.0f}%   {spread}"
        )

    print(f"\n{'pair':<48} {'graphs':>7} {'agree':>7}")
    for engines, group in frame.groupby(
        frame.apply(
            lambda row: " vs ".join(
                sorted({row["measured_winner"], row["predicted_winner"]})
            ),
            axis=1,
        )
    ):
        print(f"{engines:<48} {len(group):>7} {100 * group['agree'].mean():>6.0f}%")


def _report_unmodelled(metric, rows, engines) -> None:
    """What the heuristic loses on graphs an engine without a model was measured on: it can
    never pick that engine, so its pick is compared with the fastest of every measured one.
    """
    frame = pd.DataFrame(rows)
    frame = frame[frame["unmodelled"] != ""]
    print(f"\n=== {metric.name}: engines without a model ({', '.join(engines)}) ===")
    if frame.empty:
        print("  measured on no graph a modelled engine also ran")
        return
    alone = int((~frame["contested"]).sum())
    print(
        f"graphs they were measured on: {len(frame)} "
        f"({alone} with a single modelled engine, so no choice among modelled engines)"
    )
    lost = frame["unmodelled_regret"].mean() - frame["regret"].mean()
    print(
        f"  untuned: fastest on {int(frame['fastest_any'].isin(engines).sum())} graphs"
        f"; mean regret {100 * frame['regret'].mean():.2f}% among modelled engines, "
        f"{100 * frame['unmodelled_regret'].mean():.2f}% against every engine "
        f"(lost for want of a model: {100 * lost:.2f} points)"
    )
    if "unmodelled_total_regret" in frame:
        lost = frame["unmodelled_total_regret"].mean() - frame["total_regret"].mean()
        print(
            f"  tuned  : fastest on {int(frame['tuned_fastest_any'].isin(engines).sum())} graphs"
            f"; mean total regret {100 * frame['total_regret'].mean():.2f}% among modelled "
            f"engines, {100 * frame['unmodelled_total_regret'].mean():.2f}% against every "
            f"engine (lost for want of a model: {100 * lost:.2f} points)"
        )
    for engine in engines:
        won = frame[frame["fastest_any"] == engine]
        if not won.empty:
            print(
                f"  {engine:<44} fastest untuned on {len(won)}; "
                f"mean shortfall of the pick there {100 * won['unmodelled_regret'].mean():.1f}%"
            )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--manifest", required=True, type=pathlib.Path)
    parser.add_argument("--predictions", required=True, type=pathlib.Path)
    parser.add_argument(
        "--measured",
        action="append",
        required=True,
        type=pathlib.Path,
        help="An L1 corpus.csv (repeatable); rows are attributed by engine_name "
        "and by the metric their binding was collected under. An engine with no "
        "prediction is reported as one without a model",
    )
    parser.add_argument(
        "--metric",
        action="append",
        choices=tuple(RANKING_METRICS),
        help="Metric(s) to score (default: every metric the predictions carry)",
    )
    parser.add_argument(
        "--tuned",
        action="append",
        default=[],
        metavar="ENGINE=CSV",
        help="An engine's L2 sweep corpus.csv over the same corpus (repeatable): every "
        "configuration it offers, timed; adds configuration and total regret",
    )
    parser.add_argument("--report", type=pathlib.Path)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    regime = {row["name"]: row["regime"] for row in manifest["graphs"]}
    by_benchmark = {row["benchmark"]: row["name"] for row in manifest["graphs"]}

    predictions = json.loads(args.predictions.read_text(encoding="utf-8"))
    metrics = list(
        dict.fromkeys(
            args.metric
            or [
                row["metric"]
                for row in predictions
                if row.get("metric") in RANKING_METRICS
            ]
        )
    )
    predicted = {name: collections.defaultdict(dict) for name in metrics}
    for row in predictions:
        if row.get("metric") in predicted and row.get("value") is not None:
            predicted[row["metric"]][row["graph"]][row["engine"]] = float(row["value"])
    measured = _measured(args.measured, by_benchmark, metrics)
    tuned = _tuned(args.tuned, by_benchmark, metrics) if args.tuned else None

    scored = []
    for name in metrics:
        metric = RANKING_METRICS[name]
        better = max if metric.objective == "max" else min
        # Measured but never predicted: an engine the heuristic cannot pick, because it has
        # no model. Its rows show what the heuristic loses for want of one.
        unmodelled = sorted(
            {engine for scores in measured[name].values() for engine in scores}
            - {engine for guesses in predicted[name].values() for engine in guesses}
        )
        rows = []
        for graph, scores in measured[name].items():
            guesses = predicted[name].get(graph, {})
            shared = set(scores) & set(guesses)
            absent = sorted(engine for engine in unmodelled if engine in scores)
            if len(shared) < 2 and not (shared and absent):
                continue
            measured_best = better(sorted(shared), key=lambda engine: scores[engine])
            predicted_best = better(sorted(shared), key=lambda engine: guesses[engine])
            row = {
                "metric": name,
                "graph": graph,
                "regime": regime.get(graph, "?"),
                "engines": len(shared),
                "contested": len(shared) >= 2,
                "measured_winner": measured_best,
                "predicted_winner": predicted_best,
                "agree": measured_best == predicted_best,
                "regret": _regret(
                    metric, scores[measured_best], scores[predicted_best]
                ),
            }
            if tuned is not None:
                # The untuned pick is one of the engine's configurations: the best of the
                # two, so timing noise never makes tuning look worse than not tuning.
                swept = tuned[name].get(graph, {})
                reach = {
                    engine: better(scores[engine], swept.get(engine, scores[engine]))
                    for engine in scores
                }
                tuned_best = better(sorted(shared), key=lambda engine: reach[engine])
                row.update(
                    tuned_winner=tuned_best,
                    all_tuned=all(engine in swept for engine in shared),
                    config_regret=_regret(
                        metric, reach[predicted_best], scores[predicted_best]
                    ),
                    total_regret=_regret(
                        metric, reach[tuned_best], scores[predicted_best]
                    ),
                )
            if unmodelled:
                fastest = better(sorted(scores), key=lambda engine: scores[engine])
                row.update(
                    unmodelled=",".join(absent),
                    fastest_any=fastest,
                    unmodelled_regret=_regret(
                        metric, scores[fastest], scores[predicted_best]
                    ),
                )
                if tuned is not None:
                    tuned_fastest = better(
                        sorted(scores), key=lambda engine: reach[engine]
                    )
                    row.update(
                        tuned_fastest_any=tuned_fastest,
                        unmodelled_total_regret=_regret(
                            metric, reach[tuned_fastest], scores[predicted_best]
                        ),
                    )
            rows.append(row)
        contested = [row for row in rows if row["contested"]]
        if not contested:
            print(
                f"\n=== {name} ===\nno graph has two engines with both a prediction and a measurement"
            )
        else:
            _report(metric, contested)
        if unmodelled:
            _report_unmodelled(metric, rows, unmodelled)
        if contested or unmodelled:
            scored.extend(rows)

    if not scored:
        return 1
    if args.report:
        args.report.write_text(
            pd.DataFrame(scored).to_json(orient="records", indent=1), encoding="utf-8"
        )
        print(f"\nwritten {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
