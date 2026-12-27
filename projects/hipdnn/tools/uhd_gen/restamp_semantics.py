# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The feature semantics axis of `uhd_gen restamp`: whether a model's
`feature_semantics_revision` may be re-stamped, on proof its inputs did not move.

The loader refuses any model with a `features_signature` whose recorded
`trained_against.feature_semantics_revision` (absent: 1) is not the build's
`FEATURE_SEMANTICS_REVISION` exactly, so a revision bump expires every shipped model --
including the many that read none of the features the bump changed, or read them only on
graphs where their values stayed the same. Retraining those wastes a collection and a
training run; accepting them softly at runtime would hide the models the bump does break.
`judge` proves a re-stamp with one of two proofs, and otherwise reports what is not proven
(restamp.py refuses it, "retrain", unless `--force`):

- `unread`: the model reads none of the features the revisions in between changed, through
  its `features_signature` or its label (a `tflops` label is `graph.flops` over time).
- `measured-identity`: the model reads changed features, and the same graphs' published
  features, collected at the old revision and at the new one, agree on every one of them.
  Since a published feature is a function of the graph alone, an engine whose graphs never
  hold what a revision changed (an RMSNorm engine under an SDPA-backward fix) passes.

`REVISION_CHANGES` is the history of `FeatureSemantics.hpp`: what each revision may have
moved. A revision step this table does not describe is refused, never assumed harmless.
"""
from __future__ import annotations

import json
import logging
import math
import re
from pathlib import Path

from .corpus_io import read_corpus_frame
from .features import signature_references
from .immediate import feature_semantics_note, recorded_feature_semantics
from .provenance import FEATURE_SEMANTICS_REVISION, validate_provenance
from .restamp import RestampError

logger = logging.getLogger(__name__)

#: Published features (full names, without `$`) whose values each revision may have changed,
#: as patterns. Must follow `FEATURE_SEMANTICS_REVISION` in FeatureSemantics.hpp: the newest
#: key is the build's revision (test_restamp_semantics checks it).
REVISION_CHANGES: dict[int, tuple[str, ...]] = {
    # SDPA backward counts each product on its own head dimension, max-pool backward counts
    # dy.numel, and a paged KV cache's bytes are its declared keys, capped at its size.
    2: (
        r"graph\.flops",
        r"graph\.nodes\[\d+\]\.flops",
        r"graph\.flops_by_type\.(SdpaBackwardAttributes|ResampleBwdAttributes)",
        r"graph\.logical_bytes",
        r"graph\.arithmetic_intensity",
    ),
}
LATEST_REVISION = max(REVISION_CHANGES)

#: The published features a metric's label is derived from (`immediate.normalize_row`).
METRIC_INPUTS = {"tflops": ("graph.flops",)}

#: Relative tolerance of `measured-identity`: the same double through two serializations.
RELATIVE_TOLERANCE = 1e-12

#: The columns a row names its graph by, in the immediate and the §8.3 spelling.
_GRAPH_COLUMNS = ("benchmark", "graph_key")


def recorded_revision(trained_against: dict) -> int:
    return validate_provenance(trained_against).get(FEATURE_SEMANTICS_REVISION, 1)


def changed_patterns(recorded: int, target: int) -> list[re.Pattern]:
    """The features the revisions after `recorded` up to `target` may have changed."""
    unknown = [
        step for step in range(recorded + 1, target + 1) if step not in REVISION_CHANGES
    ]
    if unknown:
        raise RestampError(
            f"this uhd_gen does not know what feature semantics revision(s) {unknown} "
            "changed; update REVISION_CHANGES from FeatureSemantics.hpp"
        )
    return [
        re.compile(pattern)
        for step in range(recorded + 1, target + 1)
        for pattern in REVISION_CHANGES[step]
    ]


def read_changed(model: dict, patterns: list[re.Pattern]) -> list[str]:
    """The changed features `model` reads (full names, sorted), through its signature or its
    label."""
    read = {
        reference[1:]
        for reference in signature_references(model.get("features_signature", []))
    }
    metric = (
        model.get("score", {}).get("metric")
        if isinstance(model.get("score"), dict)
        else None
    )
    read.update(METRIC_INPUTS.get(metric, ()))
    return sorted(
        name for name in read if any(pattern.fullmatch(name) for pattern in patterns)
    )


# --------------------------------------------------------------------------------------
# Measured identity
# --------------------------------------------------------------------------------------


def _published(record: dict, names: list[str]) -> dict:
    """`names` as the row publishes them (None: absent), from its `features` map or, for a
    flattened row, its columns."""
    features = record.get("features")
    if isinstance(features, str):
        features = json.loads(features)
    if not isinstance(features, dict):
        features = record
    values = {}
    for name in names:
        value = features.get(name)
        if isinstance(value, float) and math.isnan(value):
            value = None
        values[name] = value
    return values


def graph_features(path: Path, names: list[str], which: str) -> tuple[dict, dict]:
    """{graph: {name: value or None}} over a corpus, and how many of its rows each feature
    semantics revision collected (`recorded_feature_semantics`). A published feature is a
    function of the graph, so the rows of one graph (engines, devices, kernels) must agree.
    """
    frame = read_corpus_frame(Path(path))
    column = next((name for name in _GRAPH_COLUMNS if name in frame.columns), None)
    if column is None or frame.empty:
        raise RestampError(
            f"the {which} rows name no graph ({' or '.join(_GRAPH_COLUMNS)})"
        )
    graphs: dict = {}
    for record in frame.to_dict(orient="records"):
        graph = record[column]
        values = _published(record, names)
        if graphs.setdefault(graph, values) != values:
            raise RestampError(
                f"the {which} rows publish different features for graph {graph}; they "
                "were not collected by one build"
            )
    return graphs, recorded_feature_semantics(frame)


def _same(before, after) -> bool:
    if before is None or after is None:
        return before is after
    if isinstance(before, bool) or isinstance(after, bool):
        return before == after
    if isinstance(before, (int, float)) and isinstance(after, (int, float)):
        return math.isclose(before, after, rel_tol=RELATIVE_TOLERANCE, abs_tol=0.0)
    return before == after


def measure_identity(
    rows_before: Path, rows_after: Path, names: list[str], min_graphs: int
) -> tuple[dict, list[str]]:
    """The identity summary of `names` over the graphs both corpora hold, and what fails it.

    A value absent on both sides is equal (a graph that holds no SDPA backward publishes no
    SDPA backward FLOPs at either revision), but only a graph publishing at least one of
    `names` on one side is evidence, and each of `names` must be published on one of them:
    rows that publish nothing the model reads prove nothing about it.
    """
    before, revisions_before = graph_features(rows_before, names, "before")
    after, revisions_after = graph_features(rows_after, names, "after")
    matched = sorted(before.keys() & after.keys())
    moved = [
        (graph, name, before[graph][name], after[graph][name])
        for graph in matched
        for name in names
        if not _same(before[graph][name], after[graph][name])
    ]

    def published(graph, name):
        return before[graph][name] is not None or after[graph][name] is not None

    evidence = [
        graph for graph in matched if any(published(graph, name) for name in names)
    ]
    unpublished = [
        name for name in names if not any(published(graph, name) for graph in evidence)
    ]
    summary = {
        "graphs": len(evidence),
        "unpublished": len(matched) - len(evidence),
        "unmatched": len(before.keys() ^ after.keys()),
        "moved": len(moved),
        "relative_tolerance": RELATIVE_TOLERANCE,
        "min_graphs": min_graphs,
        "revisions": {"before": revisions_before, "after": revisions_after},
    }
    problems = []
    if len(evidence) < min_graphs:
        problems.append(
            f"only {len(evidence)} graphs in both corpora publish a changed feature the "
            f"model reads; identity needs at least {min_graphs}"
        )
    if unpublished:
        problems.append(
            f"no graph in both corpora publishes {', '.join(unpublished)}, so nothing was "
            "compared for it; pass rows that publish it, or retrain"
        )
    if moved:
        graph, name, old, new = moved[0]
        problems.append(
            f"{len(moved)} published value(s) the model reads differ between the revisions "
            f"(e.g. {name} of graph {graph}: {old!r} -> {new!r}); retrain"
        )
    return summary, problems


# --------------------------------------------------------------------------------------
# The judgment
# --------------------------------------------------------------------------------------


def judge(
    model: dict,
    *,
    target: int = LATEST_REVISION,
    rows_before: Path | None = None,
    rows_after: Path | None = None,
    min_graphs: int = 30,
) -> dict:
    """The axis's sub-report on re-stamping `model` to `target`, without writing.

    `problems` lists what is not proven (restamp.py refuses it unless forced); an input that
    cannot be judged at all raises. `from == to` means the model is current.
    """
    recorded = recorded_revision(model.get("trained_against"))
    report = {
        "from": recorded,
        "to": target,
        "reads": [],
        "proof": None,
        "identity": None,
        "problems": [],
    }
    if recorded == target:
        return report
    if recorded > target:
        raise RestampError(
            f"the model records feature semantics revision {recorded}, newer than {target}; "
            "a model is never re-stamped backwards"
        )
    try:
        patterns = changed_patterns(recorded, target)
    except RestampError as error:
        report["problems"].append(str(error))
        return report
    changed = read_changed(model, patterns)
    report["reads"] = changed
    if not changed:
        report["proof"] = "unread"
        return report
    if rows_before is None or rows_after is None:
        report["problems"].append(
            f"the model reads {len(changed)} feature(s) revision(s) {recorded + 1}-{target} "
            f"changed ({', '.join(changed)}); pass --rows-before (rows of its graphs "
            f"collected at revision {recorded}) and --rows-after (the same graphs at "
            f"revision {target}), or retrain"
        )
        return report
    summary, problems = measure_identity(rows_before, rows_after, changed, min_graphs)
    report["identity"] = summary
    # The rows' own revisions are recorded, not judged: say when they are not the ones the
    # proof assumes, so a reviewer can tell.
    for which, revision in (("before", recorded), ("after", target)):
        note = feature_semantics_note(
            summary["revisions"][which], revision, f"--rows-{which}"
        )
        if note:
            logger.warning("%s", note)
    if problems:
        report["problems"] += problems
    else:
        report["proof"] = "measured-identity"
    return report
