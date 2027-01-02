# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Collect engine-immediate or enrolled-candidate measurements and generate UHDs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import os
import queue
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import addressing
from .catalog import CatalogDensity, DeterministicCatalogError, candidate_density
from .correctness import (
    REASON,
    VERDICT,
    numerical_verdict,
    suppress_timings,
)
from .bench_env import bench_environment
from .corpus_io import graph_key, write_json
from .coverage import device_field_coverage, enforce_device_coverage, propose_features
from .feature_search import SEARCH_ADAPTERS, add_search_budget_arguments
from .evaluate import (
    BENCHMARK_COLUMN,
    SOURCE_COLUMN,
    finite_values,
    problem_keys,
    resolve_grouping,
    split_problems,
)
from .features import (
    build_features_signature,
    require_admissible_kernel_axes,
    signature_references,
)
from .dataset.training_table import best_per_shape, slot_training_rows
from .knobs import graph_bound_twins
from .provenance import (
    CODEGEN_REVISION,
    ROLES,
    descriptor_id,
    hard_provenance,
    shared_provenance,
    snapshot_provenance,
)
from .immediate import (
    LABEL_STATISTIC,
    ROLE,
    binding_identity,
    measured_provenance,
    parse_engine_id,
    normalize_row,
    normalize_corpus,
    training_binding,
    validate_signature,
)
from .optional import default_for, guarded_read, optional_feature_of, optional_features
from .physics import derived_features
from .proposal import (
    exclusion_reason,
    identifier_omissions,
    is_tensor_identifier,
    presence_flag,
    proposal_columns,
    search_inputs,
)
from .ranking_metrics import DEFAULT_RANKING_METRIC, RANKING_METRICS, ranking_metric

logger = logging.getLogger(__name__)

#: The graph list `hipdnn_corpus_gen` writes at a corpus root (CorpusManifest.hpp).
MANIFEST = "manifest.json"
#: Graphs one hipdnn_bench process measures in a collection when `--bench-batch` is not
#: given: engine and provider setup is paid once per batch instead of once per graph.
DEFAULT_BENCH_BATCH = 100


def _positive_seconds(text: str) -> float:
    """A `--bench-timeout`: a finite number of seconds above zero."""
    try:
        seconds = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{text!r} is not a number of seconds"
        ) from None
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("the timeout must be above zero seconds")
    return seconds


def add_generate_arguments(parser: argparse.ArgumentParser) -> None:
    from .__main__ import add_adapter_arguments, add_model_encoding_arguments

    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument(
        "--graphs",
        nargs="+",
        help="Graph files -- JSON, or the binary FlatBuffers hipdnn_corpus_gen writes "
        "as graphs/*.fb -- or directories. A hipdnn_corpus_gen root (or its "
        "manifest.json) is read through the manifest's graph list; any other "
        "directory is searched recursively",
    )
    inputs.add_argument(
        "--dataset",
        metavar="DIR",
        help="Train from a stored dataset (python -m uhd_gen.dataset add) instead of "
        "measuring: its training contributions, one measurement of each configuration "
        "on each shape, the best (lowest avgTimeMs) winning",
    )
    parser.add_argument(
        "--collect-only",
        action="store_true",
        help="Measure --graphs, write the collection to --output-dir, and stop",
    )
    parser.add_argument(
        "--shard",
        metavar="K/N",
        help="With --collect-only: measure the K-th of N slices of --graphs "
        "(0-based, every N-th graph in path order), so N GPUs can collect "
        "one corpus in parallel as N collections",
    )
    parser.add_argument(
        "--descriptor-tree",
        required=True,
        help="Shipping descriptor tree; authored knobs are preserved",
    )
    parser.add_argument(
        "--engine", help="UED name/UUID or canonical immediate engine name"
    )
    parser.add_argument(
        "--engine-id",
        type=parse_engine_id,
        help="Public hipDNN engine ID used by hipdnn_bench (required to measure): decimal, "
        "or 0x-prefixed hex as hipdnn_list_engines prints it",
    )
    parser.add_argument(
        "--bench", default="hipdnn_bench", help="Public hipdnn_bench executable"
    )
    parser.add_argument(
        "--bench-timeout",
        type=_positive_seconds,
        default=3600.0,
        metavar="SECONDS",
        help="Longest one hipdnn_bench run (one graph on one device; one metric for L1) may "
        "take; a --bench-batch run is killed once it goes this long without finishing a "
        "graph. A run that outlasts it is killed and its graph is recorded as failed, "
        "counting against --max-graph-failures (default: 3600)",
    )
    parser.add_argument(
        "--bench-batch",
        type=int,
        default=DEFAULT_BENCH_BATCH,
        metavar="N",
        help="Graphs one hipdnn_bench process measures in turn (--graph-list): an "
        "engine-level measurement or a catalog sweep each, so engine and provider setup -- "
        "MIOpen loading its kernel libraries, for one -- is paid once per N graphs instead "
        "of once per graph. Each graph still gets its own plan and buffers. Graphs a batch "
        "leaves unanswered (a crash or timeout) or fails, and sweeps whose every candidate "
        "failed, are measured again one per process, so a failure is still pinned to its "
        f"graph; 1 runs one process per graph (default: {DEFAULT_BENCH_BATCH})",
    )
    parser.add_argument(
        "--plugin-dir",
        help="Engine plugin directory, or one plugin library so the bench loads only the "
        "plugin that provides the engine",
    )
    parser.add_argument(
        "--device",
        action="append",
        help="HIP_VISIBLE_DEVICES selection; repeat to collect multiple devices",
    )
    parser.add_argument(
        "--knob",
        action="append",
        default=[],
        help="Explicit NAME=INTEGER collection pin (repeatable)",
    )
    parser.add_argument(
        "--slot",
        help="With --dataset: train this slot's ranker from a slotted engine's sweep. "
        "Keeps the slot's reference rows (the reference program and the candidates that vary "
        "only this slot) and names kernel.<slot>.<field> columns kernel.<field>",
    )
    parser.add_argument(
        "--workspace-limit",
        type=int,
        help="Not supported: engine-level (L1) measurements take no workspace constraint",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="New output directory for reproducible collection and model artifacts",
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--features", nargs="+", help="Explicit full published raw feature names"
    )
    source.add_argument(
        "--feature-signature", help="Explicit canonical inline JSON feature array"
    )
    parser.add_argument(
        "--feature-search",
        action="store_true",
        help="Search what to add to the proposed recipe (padding, ratio, grid, tier and, for "
        "a catalog ranker, kernel tile expressions over the published columns) on the "
        "training rows, scored by the role's own loss (top-1 regret, or the relative error "
        "of an engine estimate). The additions are kept only if the --adapter tree_data or "
        "mlp_data model beats the proposal on a gate fold of the training graphs the "
        "selection never saw; otherwise the proposal is used. The report is written beside "
        "the model and summarised in generation_manifest.json. One --metric, not "
        "--adapter linear_data, and not with --features or --feature-signature",
    )
    add_search_budget_arguments(parser)
    parser.add_argument(
        "--dim-tile",
        action="append",
        default=[],
        metavar="DIMENSION=KERNEL_FIELD",
        help="Author-declared dimension-to-tile pair used to propose ceil_div/remainder "
        "features (with --feature-search they are part of the proposal the search adds to)",
    )
    parser.add_argument(
        "--feature-evaluator", help="Shared hipdnn_uhd_features executable"
    )
    parser.add_argument("--eval-fraction", type=float, default=0.2)
    parser.add_argument(
        "--recall",
        action="store_true",
        help="The engine's shape space is closed -- it serves only the shapes it was "
        "compiled for (a pack-bound engine) -- so no unseen shape can reach the "
        "model. Train on every shape and report accuracy over all of them as "
        "recall, instead of holding --eval-fraction of them out of the model",
    )
    parser.add_argument(
        "--contribution",
        nargs="+",
        metavar="ID",
        help="With --dataset: train on these contributions only, by id or label (default: "
        "every training contribution)",
    )
    # A published dataset (§8.3 CSV rows, e.g. the MIOpen perf DB) has no engine binding or
    # UED, so these state what the binding would decide, as `train` takes them.
    parser.add_argument(
        "--target",
        help="Published dataset: the label column (default: the --metric's label)",
    )
    parser.add_argument(
        "--objective",
        choices=("min", "max"),
        help="Published dataset: whether the label is minimised or maximised "
        "(default: the --metric's direction)",
    )
    parser.add_argument(
        "--group-by-feature",
        help="Published dataset: train a two-layer model, grouping on this feature first "
        "(e.g. kernel.solver_id: a solver, then its configuration)",
    )
    parser.add_argument(
        "--descriptor-name", help="File stem of the written UHD descriptor"
    )
    parser.add_argument("--model-version", help="Version recorded in the written UHD")
    parser.add_argument(
        "--eval-benchmarks",
        metavar="FILE",
        help="JSON list of graph ids (benchmark) to hold out, on every device, instead of "
        "drawing --eval-fraction of the problems. Fixed when a corpus is generated, so the "
        "same graphs score every model trained from it however its collections grow",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--num-boost-round",
        type=int,
        default=500,
        help="The most boosting rounds of train's LightGBM fits and, with "
        "--feature-search, of the search's for any --adapter (default: 500)",
    )
    parser.add_argument(
        "--early-stopping",
        type=int,
        default=50,
        help="Early stopping patience of train's LightGBM fits and, with "
        "--feature-search, of the search's for any --adapter; 0 or less keeps every "
        "round, and the search's fits then hold no graph out (default: 50)",
    )
    add_model_encoding_arguments(parser)
    add_adapter_arguments(parser)
    parser.add_argument("--name", default="Generated UHD")
    parser.add_argument(
        "--arch", help="Promotion arch; otherwise infer one observed architecture"
    )
    parser.add_argument(
        "--uhd-id",
        action="append",
        default=[],
        dest="uhd_ids",
        metavar="METRIC=UUID",
        help="UHD id for one metric's model (repeatable). A bare UUID names the "
        "model of a single-metric run. An engine with no UED reads only the "
        "ids its provider declares per metric: those default to the id its "
        "description reports, and are required when it reports none",
    )
    parser.add_argument(
        "--max-graph-failures",
        type=float,
        default=0.05,
        metavar="FRACTION",
        help="Fraction of graphs whose collection may fail and be skipped (each is "
        "recorded in generation_manifest.json); more fails the run with the "
        "list (default: 0.05)",
    )
    parser.add_argument("--role", default="sort_kernel_catalog", choices=ROLES)
    parser.add_argument(
        "--metric",
        nargs="+",
        action="extend",
        choices=tuple(RANKING_METRICS),
        help="Ranking metric(s) to train, one UHD per metric from the same "
        f"collection (repeatable; default: {DEFAULT_RANKING_METRIC})",
    )
    parser.add_argument(
        "--no-promote",
        action="store_true",
        help="Validate installation but leave shipping descriptors untouched",
    )


def _label_objective(declared: str | None) -> str:
    """The direction of the label a (possibly metric-less) model trains on."""
    return RANKING_METRICS[declared].objective if declared else "min"


def _absent_as_null(value):
    """Raw collected rows, with every non-finite float replaced by null.

    A missing optional field (`stddevMs`, `iters`) arrives as NaN through pandas and means
    "absent"; left as NaN, `allow_nan=False` would refuse the whole log at the final write.
    """
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _absent_as_null(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_absent_as_null(item) for item in value]
    return value


#: The recorded form of one measuring run, converted into a dataset by
#: `python -m uhd_gen.dataset add --collection`.
COLLECTION_SCHEMA = "uhd_gen.collection/1"
COLLECTION_MANIFEST = "collection_manifest.json"


def _corpus_name(sources: list, source) -> str:
    """One corpus per metric source, named plainly when there is only one."""
    return "corpus" if len(sources) == 1 else f"corpus_{source}"


def _eval_benchmarks(path: str) -> set[str]:
    """The graph ids `--eval-benchmarks` names: a JSON list, or an object whose `benchmarks`
    is one (the evaluation slice a corpus records)."""
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    listed = document.get("benchmarks") if isinstance(document, dict) else document
    if not isinstance(listed, list) or not all(
        isinstance(b, str) and b for b in listed
    ):
        raise ValueError(f"{path}: --eval-benchmarks needs a list of graph ids")
    if not listed:
        raise ValueError(f"{path}: --eval-benchmarks names no graph")
    return set(listed)


def _join_provenance(
    provenance: dict | None, collections: list
) -> tuple[dict, str | None]:
    """The provenance a run's immediate metric collections were measured under, and a
    warning when their code objects come from different compilers.

    `collections` holds what `training_binding` returns for each collection. Each
    keeps the hard provenance (`hard_provenance`) of the first and of `provenance`, a
    dataset's when the rows come from one (`load_dataset`), whose contributions have
    already decided its `codegen_revision`. Otherwise every row decides it at once
    (`measured_provenance`).
    """
    first = (
        provenance if provenance is not None else collections[0][1]["trained_against"]
    )
    if any(
        hard_provenance(binding["trained_against"]) != hard_provenance(first)
        for _, binding, _ in collections
    ):
        raise ValueError(
            "the engine's descriptor provenance changed between metric collections"
        )
    if provenance is not None:
        return provenance, None
    return measured_provenance(pd.concat([frame for frame, _, _ in collections]))


def _as_trained(frame: pd.DataFrame, provenance: dict) -> pd.DataFrame:
    """`frame` with every row's binding recording the `codegen_revision` of `provenance`,
    the run's, so the model `train` fits on these rows records what the run does."""
    codegen = provenance.get(CODEGEN_REVISION)

    def recorded(text: str) -> str:
        binding = json.loads(text)
        trained = hard_provenance(binding["trained_against"])
        binding["trained_against"] = (
            trained if codegen is None else {**trained, CODEGEN_REVISION: codegen}
        )
        return json.dumps(binding)

    # Rows share a handful of bindings: rewrite each distinct one once.
    rewritten = {text: recorded(text) for text in frame["binding"].unique()}
    return frame.assign(binding=frame["binding"].map(rewritten))


def write_collection(
    stage: Path,
    *,
    collected_at: str,
    role: str,
    engine: str | None,
    engine_id: int,
    sources: list,
    rows: dict,
    published: set,
    commands: list,
    graph_inputs: list,
    provenance,
    knob_encodings: dict,
    shipping_knobs: list,
    collection_knobs: list,
    kernel_fields: set,
    shard: str | None = None,
    failed_graphs: list | None = None,
) -> dict:
    """Write what a measuring run produced, for conversion into a dataset to train from.

    Records measurements only, no training decisions. An immediate collection's binding is
    checked now, so a run mixing selector revisions is refused before any merge.
    """
    immediate = role == ROLE
    selector_revision = None
    if immediate:
        collections = [
            training_binding(normalize_corpus(pd.DataFrame(rows[source]), repeats=True))
            for source in sources
        ]
        provenance, warning = _join_provenance(provenance, collections)
        if warning:
            logger.warning("%s", warning)
        selector_revision = collections[-1][1]["selector_revision"]
    for source in sources:
        frame = pd.DataFrame(rows[source])
        name = _corpus_name(sources, source)
        frame.to_csv(stage / f"{name}.csv", index=False, lineterminator="\n")
        write_json(stage / f"{name}.json", _absent_as_null(rows[source]))
    every = [row for source in sources for row in rows[source]]
    manifest = {
        "schema": COLLECTION_SCHEMA,
        "collected_at": collected_at,
        "role": role,
        "engine": engine,
        "engine_id": engine_id,
        "engine_name": next(
            (row.get("engine_name") for row in every if row.get("engine_name")), None
        ),
        "sources": sources,
        "trained_against": provenance,
        "selector_revision": selector_revision,
        "arches": sorted({row["arch"] for row in every}),
        "devices": sorted({str(row["device"]) for row in every}),
        "graph_count": len({row["benchmark"] for row in every}),
        "row_counts": {str(source): len(rows[source]) for source in sources},
        "published": sorted(published),
        "kernel_fields": sorted(kernel_fields),
        "knob_encodings": knob_encodings,
        "shipping_knobs": shipping_knobs,
        "collection_knobs": collection_knobs,
        "graphs": graph_inputs,
        "commands": commands,
        # Graphs skipped within the --max-graph-failures budget, each with its error.
        "failed_graphs": list(failed_graphs or []),
    }
    if shard:
        # N shards of one corpus are N collections; only together are they the corpus.
        manifest["shard"] = shard
    write_json(stage / COLLECTION_MANIFEST, manifest)
    return manifest


def parse_shard(text: str) -> tuple[int, int]:
    """`K/N` -> (K, N), with 0 <= K < N."""
    try:
        index, count = (int(part) for part in str(text).split("/"))
    except ValueError:
        raise ValueError(f"--shard takes K/N, not {text!r}") from None
    if count < 1 or not 0 <= index < count:
        raise ValueError(f"--shard {text}: need 0 <= K < N")
    return index, count


def best_measurements(measured: list) -> tuple[list, int, dict[str, int]]:
    """`(session, row)` pairs, oldest first, reduced to what training reads (`best_per_shape`):
    the kept pairs, the usable repeats set aside, and the rows removed per reason."""
    kept, superseded, excluded = best_per_shape(measured)
    return [measured[index] for index in kept], superseded, excluded


def dataset_contributions(
    directory, *, role: str, purposes: tuple = ("training",), only=None
) -> tuple[Path, list]:
    """(resolved dataset directory, its contributions of `purposes`, oldest first).

    Ordered by `collected_at`, not the order named. `only` narrows to the named
    contribution ids; an id the dataset does not hold is refused.
    """
    from .dataset.store import read_manifest

    directory = Path(directory).resolve()
    manifest = read_manifest(directory)
    if manifest is None:
        raise ValueError(f"{directory} holds no dataset")
    if manifest["role"] != role:
        raise ValueError(
            f"{directory} was collected for {manifest['role']}, not {role}"
        )
    chosen = sorted(
        (
            c
            for c in manifest["contributions"]
            if c.get("purpose", "training") in purposes
        ),
        key=lambda c: (c["collected_at"], c["contribution_id"]),
    )
    if only is not None:
        from .dataset.store import select

        chosen, unknown = select(chosen, only)
        if unknown:
            raise ValueError(
                f"{directory} holds no {'/'.join(purposes)} contribution {unknown}"
            )
    if not chosen:
        raise ValueError(f"{directory} holds no {'/'.join(purposes)} contribution")
    return directory, chosen


def dataset_measurements(directory: Path, chosen: list, sources: list) -> dict:
    """source -> [((contribution order, device), record)], in the order measured: every
    measurement the chosen contributions hold, each record exactly as its collection wrote it.
    """
    from .dataset.store import measurements, read_rows

    return {
        source: [(session, record) for session, record, _ in measured]
        for source, measured in measurements(
            read_rows(directory), chosen, sources
        ).items()
    }


def _training_rows(directory: Path, chosen: list, sources: list, only, purposes):
    """source -> rows training reads, the usable repeats set aside, and the rows removed per
    reason: from `training.parquet` when it is the table the manifest describes and was built
    from exactly `chosen`, else computed from every stored row the same way
    (`best_per_shape`)."""
    from .dataset.store import (
        measurements,
        read_manifest,
        read_training_rows,
        training_view_matches,
    )

    manifest = read_manifest(directory)
    view = manifest.get("training_view") or {}
    current = (
        only is None
        and training_view_matches(directory, manifest)
        and tuple(purposes) == ("training",)
        and view.get("contributions") == [c["contribution_id"] for c in chosen]
        and all(str(source) in view.get("sources", {}) for source in sources)
    )
    rows, superseded, excluded = {}, 0, {}
    if current:
        stored = read_training_rows(directory)
        for source, measured in measurements(stored, chosen, sources).items():
            rows[source] = [record for _, record, _ in measured]
            summary = view["sources"][str(source)]
            superseded += summary["superseded"]
            for reason, count in summary["excluded"].items():
                excluded[reason] = excluded.get(reason, 0) + count
        return rows, superseded, excluded
    for source, measured in dataset_measurements(directory, chosen, sources).items():
        kept, dropped, removed = best_measurements(measured)
        rows[source] = [record for _, record in kept]
        superseded += dropped
        for reason, count in removed.items():
            excluded[reason] = excluded.get(reason, 0) + count
    return rows, superseded, excluded


def slot_view(measured: dict, slot: str, provenance: dict) -> dict:
    """`load_dataset`'s result as one slot's ranker sees it: the slot's reference rows
    (`slot_training_rows`), its kernel fields, knobs and knob numbering named by field, and
    `provenance`, the descriptors it ranks for (`snapshot_provenance` with the slot).
    """
    own = slot + "."

    def field(name: str) -> str | None:
        prefix = "kernel." if name.startswith("kernel.") else ""
        bare = name[len(prefix) :]
        return prefix + bare[len(own) :] if bare.startswith(own) else None

    return {
        **measured,
        "provenance": provenance,
        "rows": {
            source: slot_training_rows(rows, slot)
            for source, rows in measured["rows"].items()
        },
        "kernel_fields": {
            named for name in measured["kernel_fields"] if (named := field(name))
        },
        "shipping_knobs": [
            named for name in measured["shipping_knobs"] if (named := field(name))
        ],
        "collection_knobs": [
            named for name in measured["collection_knobs"] if (named := field(name))
        ],
        "knob_encodings": addressing.for_slot(measured["knob_encodings"], slot),
    }


def _all_published(chosen: list) -> bool:
    kinds = {(c.get("origin") or {}).get("kind") for c in chosen}
    if "csv" in kinds and kinds != {"csv"}:
        raise ValueError(
            "a dataset mixing published CSV contributions with collected ones cannot train "
            "as one: the two carry different evidence of their binding"
        )
    return kinds == {"csv"}


def load_dataset(
    directory,
    *,
    role: str,
    sources: list,
    purposes: tuple = ("training",),
    only=None,
) -> dict:
    """The training rows of a stored dataset: its usable measurements, one per configuration
    per shape, the best (`training_table.best_per_shape`).

    Contributions are read oldest to newest by `collected_at`, only those whose purpose is in
    `purposes`; the counts of repeats set aside and of rows removed are returned. Binding mismatches are refused when a contribution is added; this refuses
    another role, an unmeasured metric, or contradicting knob addressing.

    `provenance` records a `codegen_revision` only when every chosen contribution records
    the same one; contributions measured with different compilers train together, and
    `warnings` says so.
    """
    directory, chosen = dataset_contributions(
        directory, role=role, purposes=purposes, only=only
    )
    for contribution in chosen:
        missing = [s for s in sources if s not in contribution["sources"]]
        if missing:
            raise ValueError(
                f"contribution {contribution['contribution_id']} did not measure {missing}; "
                f"it holds {contribution['sources']}"
            )
    # Each contribution records only the ordinals its candidates showed (shards split them);
    # merging refuses a pin two contributions read differently.
    try:
        knob_encodings = addressing.merge_manifests(
            c.get("knob_encodings") for c in chosen
        )
    except ValueError as error:
        raise ValueError(
            f"contributions disagree on knob addressing: {error}"
        ) from None
    rows, superseded, excluded = _training_rows(
        directory, chosen, sources, only, purposes
    )
    published = set()
    for contribution in chosen:
        published.update(contribution["published"])
    first = chosen[0]
    # The binding is the one every contribution shares; their code objects may differ.
    provenance, warning = shared_provenance(c["trained_against"] for c in chosen)
    return {
        "rows": rows,
        "published": published,
        "superseded_rows": superseded,
        "excluded_rows": excluded,
        "provenance": provenance,
        "warnings": [warning] if warning else [],
        "knob_encodings": knob_encodings,
        "shipping_knobs": first["shipping_knobs"],
        "collection_knobs": first["collection_knobs"],
        "kernel_fields": set(first["kernel_fields"]),
        "engine_id": first["engine_id"],
        "graphs": [
            dict(graph, contribution=c["contribution_id"])
            for c in chosen
            for graph in c.get("graphs") or []
        ],
        "commands": [
            dict(command, contribution=c["contribution_id"])
            for c in chosen
            for command in c.get("commands") or []
        ],
        "failed_graphs": [
            dict(failure, contribution=c["contribution_id"])
            for c in chosen
            for failure in c.get("failed_graphs") or []
        ],
        "dataset": str(directory),
        # Every contribution came from §8.3 CSV: no engine binding, trained as `train` does.
        "from_published": _all_published(chosen),
        "training_options": [c.get("training_options") for c in chosen],
        "collections": [
            {
                "contribution_id": c["contribution_id"],
                "label": c.get("label"),
                # Where it was converted from: a collection's directory, for lineage.
                "path": (c.get("origin") or {}).get("path"),
                "origin": c.get("origin"),
                "collected_at": c["collected_at"],
                "devices": c["devices"],
                "rows": c["row_counts"],
            }
            for c in chosen
        ],
    }


def _descriptor(tree: Path, suffix: str, identity: str) -> tuple[Path, dict]:
    matches = []
    for path in sorted(tree.rglob("*" + suffix)):
        document = json.loads(path.read_text(encoding="utf-8"))
        if document.get("id") == identity:
            matches.append((path, document))
    if not matches:
        raise ValueError(f"descriptor {identity} ({suffix}) does not resolve in {tree}")
    if any(document != matches[0][1] for _, document in matches[1:]):
        raise ValueError(f"descriptor {identity} has conflicting definitions")
    return matches[0]


# Seconds the output pipes may stay open once the bench has finished or been killed. A process
# that left the bench's process tree can still hold them, and a run must return anyway.
_PIPE_DRAIN_SECONDS = 5.0
# Longest single wait for the bench's output or exit: an interruption is handled between
# waits, and a blocked wait on Windows does not see Ctrl+C until it returns.
_WAIT_SLICE_SECONDS = 0.5


def _kill_tree(process: subprocess.Popen) -> None:
    """Kill `process` and every process it started: a `--bench` wrapper that does not `exec`
    leaves the bench as its child, and either may have started helpers that hold the pipes.
    """
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(process.pid)],
            capture_output=True,
            check=False,
        )
    else:
        try:
            # `_run_bench` starts the bench in a session of its own, whose id is its pid.
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    process.kill()


def _communicate(
    process: subprocess.Popen, timeout: float | None, per_line: bool
) -> tuple[bool, str, str]:
    """Read `process`'s streams to their end, killing its process tree once `timeout` seconds
    pass: since it started, or with `per_line` since it last wrote a line to stdout. Returns
    whether it was killed, and the output read until then. An interruption (Ctrl+C) kills the
    tree too: on POSIX the bench runs in a session of its own and does not receive it.
    """
    lines: queue.Queue = queue.Queue()
    errors: list[str] = []

    def pump_stdout() -> None:
        try:
            for line in process.stdout:
                lines.put(line)
        finally:
            lines.put(None)

    pumps = [
        threading.Thread(target=pump_stdout, daemon=True),
        threading.Thread(
            target=lambda: errors.append(process.stderr.read()), daemon=True
        ),
    ]
    for pump in pumps:
        pump.start()
    output: list[str] = []
    deadline = None if timeout is None else time.monotonic() + timeout

    def wait_slice() -> float | None:
        """Seconds to block next (at most `_WAIT_SLICE_SECONDS`), or None once the deadline
        has passed."""
        if deadline is None:
            return _WAIT_SLICE_SECONDS
        remaining = deadline - time.monotonic()
        return None if remaining <= 0 else min(remaining, _WAIT_SLICE_SECONDS)

    killed = False
    try:
        while True:
            wait = wait_slice()
            if wait is None:
                killed = True
                break
            try:
                line = lines.get(timeout=wait)
            except queue.Empty:
                continue
            if line is None:
                break
            output.append(line)
            if per_line and timeout is not None:
                deadline = time.monotonic() + timeout
        while not killed:
            wait = wait_slice()
            if wait is None:
                killed = True
                break
            try:
                process.wait(timeout=wait)
                break
            except subprocess.TimeoutExpired:
                continue
    except BaseException:
        _kill_tree(process)
        raise
    if killed:
        _kill_tree(process)
    drained = time.monotonic() + _PIPE_DRAIN_SECONDS
    for pump in pumps:
        pump.join(max(0.0, drained - time.monotonic()))
    process.wait()
    return killed, "".join(output), "".join(errors)


def _run_bench(
    command: list[str],
    environment: dict,
    log_dir: Path,
    ordinal: int,
    commands: list,
    timeout: float | None = None,
    record: dict | None = None,
    *,
    per_line: bool = False,
) -> tuple[int | None, str, str]:
    """Run one bench command; return its (exit status, stdout, stderr), None for a run
    killed after `timeout` seconds (with `per_line`, seconds without a line of stdout: a
    `--graph-list` run writes one per graph). Both streams are kept under `log_dir`, and the
    command, with `record` merged in, is appended to `commands`.

    A run gets an empty `HIPDNN_CACHE_DIR` of its own, inside the one `environment` names: a
    benchmark winner record outranks the engine's own pick, and a run can write one, so a
    record one run left must not decide the next run's kernel.
    """
    entry = {
        "argv": command,
        "environment": {
            key: environment.get(key)
            for key in (
                "HIPDNN_DESCRIPTOR_PATH",
                "HIPDNN_DESCRIPTOR_DIR",
                "HIPDNN_DESCRIPTOR_RUNTIME_DIR",
                "HIP_VISIBLE_DEVICES",
            )
        },
        **(record or {}),
    }
    cache_root = environment.get("HIPDNN_CACHE_DIR")
    scratch = None
    run_environment = environment
    if cache_root is not None:
        Path(cache_root).mkdir(parents=True, exist_ok=True)
        scratch = tempfile.TemporaryDirectory(prefix="run-", dir=cache_root)
        run_environment = {**environment, "HIPDNN_CACHE_DIR": scratch.name}
    try:
        process = subprocess.Popen(
            command,
            env=run_environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            # A session of its own, so a timeout can kill the bench with everything it started.
            start_new_session=os.name != "nt",
        )
        killed, stdout, stderr = _communicate(process, timeout, per_line)
        returncode = None if killed else process.returncode
    finally:
        if scratch is not None:
            scratch.cleanup()
    entry["returncode"] = returncode
    if returncode is None:
        entry["timed_out_after_seconds"] = timeout
    commands.append(entry)
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / f"{ordinal:06d}.stdout.json").write_text(stdout, encoding="utf-8")
    (log_dir / f"{ordinal:06d}.stderr.txt").write_text(stderr, encoding="utf-8")
    return returncode, stdout, stderr


def _run_json(
    command: list[str],
    environment: dict,
    log_dir: Path,
    ordinal: int,
    commands: list,
    timeout: float | None = None,
) -> dict:
    """Run one bench command (`_run_bench`) and return its one JSON response. A run that
    outlasts `timeout` seconds is killed and refused like any other failed run.
    """
    returncode, stdout, stderr = _run_bench(
        command, environment, log_dir, ordinal, commands, timeout
    )
    if returncode is None:
        raise ValueError(
            f"hipdnn_bench timed out after {timeout:g} s (see --bench-timeout): "
            f"{stderr.strip()}"
        )
    if returncode:
        raise ValueError(f"hipdnn_bench failed ({returncode}): {stderr.strip()}")
    try:
        response = json.loads(stdout)
    except ValueError as error:
        raise ValueError(
            "hipdnn_bench did not emit one JSON response; see captured command output"
        ) from error
    if not isinstance(response, dict):
        raise ValueError("hipdnn_bench response must be an object")
    return response


def _identity(response: dict) -> tuple:
    identity = tuple(
        response.get(key)
        for key in (
            "engine_id",
            "graph_key",
            "device_id",
            "device_arch",
            "engine_descriptor_id",
            "engine_name",
        )
    )
    if any(value is None or value == "" for value in identity):
        raise ValueError("benchmark response lacks engine/graph/device identity")
    return identity


def _feature_map(response: dict, key: str) -> dict:
    mapping = response.get(key)
    if not isinstance(mapping, dict) or any(
        not isinstance(name, str) or not name or name.startswith("$")
        for name in mapping
    ):
        raise ValueError(f"{key} must contain canonical published names without '$'")
    return mapping


def _knob_tuple(candidate: dict) -> tuple:
    knobs = candidate.get("knob_settings")
    if not isinstance(knobs, dict) or any(
        not isinstance(name, str)
        or not name
        or isinstance(value, bool)
        or not isinstance(value, int)
        for name, value in knobs.items()
    ):
        raise ValueError("candidate lacks an integer-valued enrolled knob tuple")
    return tuple(sorted(knobs.items()))


def _finite_positive(value) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and value > 0
    )


def collect_graph(
    command: list[str],
    environment: dict,
    log_dir: Path,
    commands: list,
    *,
    engine_descriptor_id: str,
    addressing_table: dict | None = None,
    timeout: float | None = None,
) -> tuple[list[dict], set[str]]:
    """One bench `--sweep --json` run per graph: enumerate and time in one process.

    RFC 0019 §13.2: one process amortises plugin load, graph build and kernel compilation.
    """
    measured = _run_json(
        [*command, "--sweep", "--json"],
        environment,
        log_dir,
        len(commands),
        commands,
        timeout=timeout,
    )
    return _sweep_rows(
        measured,
        command,
        engine_descriptor_id=engine_descriptor_id,
        addressing_table=addressing_table,
    )


def _sweep_rows(
    measured: dict,
    command: list[str],
    *,
    engine_descriptor_id: str,
    addressing_table: dict | None,
) -> tuple[list[dict], set[str]]:
    """The training rows of one graph's `--sweep --json` response and the feature names it
    publishes, once the sweep is shown to have timed exactly the catalog it enumerated.
    """
    candidates: list[dict] = []
    seen_ids: set[str] = set()
    seen_tuples: set[tuple] = set()
    first = measured
    identity = _identity(measured)
    if str(identity[0]) != command[command.index("--engine-id") + 1]:
        raise ValueError("the sweep returned another engine's catalog")
    if identity[4] != engine_descriptor_id:
        raise ValueError("swept engine does not own the recorded UED provenance")
    total = measured.get("total_count")
    if not isinstance(total, int) or total < 0:
        raise ValueError("the sweep lacks a bounded total_count")
    batch = measured.get("candidates")
    if not isinstance(batch, list):
        raise ValueError(
            "the sweep lacks a candidates array; it must report what it timed"
        )
    # A sweep has no continuation, but a page limit truncating the catalog would silently
    # train on a subset, so the count is still checked.
    if measured.get("next_offset") is not None or len(batch) != total:
        raise ValueError(
            "the sweep did not time the whole catalog; refusing silent truncation"
        )
    for candidate in batch:
        candidate_id = candidate.get("id")
        knobs = _knob_tuple(candidate)
        if not candidate_id or candidate_id in seen_ids or knobs in seen_tuples:
            raise ValueError(
                "candidate identities and complete enrolled knob tuples must be unique"
            )
        seen_ids.add(candidate_id)
        seen_tuples.add(knobs)
        _feature_map(candidate, "kernel_features")
        candidates.append(candidate)
    if not candidates:
        raise ValueError(f"no matched candidates for graph {measured.get('graph_key')}")
    # Accumulated across graphs: one graph's catalog shows only the values its
    # candidates carry.
    if addressing_table is not None:
        addressing.observe(candidates, addressing_table)
    rows = []
    published = set(_feature_map(first, "problem_features")) | set(
        _feature_map(first, "device_features")
    )
    # A crashing kernel loses the whole graph's rows; one that fails to build or run is
    # reported as an unsucceeded result and still reaches the corpus.
    results = measured.get("results")
    if not isinstance(results, list):
        raise ValueError("sweep response lacks a results array")
    by_id = {}
    for result in results:
        identity = result.get("candidate_id")
        if identity in by_id:
            raise ValueError("one enrolled tuple must time exactly one candidate")
        by_id[identity] = result
    # Must be a bijection with the enumerated catalog: a subset silently drops rows, and
    # anything else was not the catalog that was enumerated.
    if set(by_id) != {candidate["id"] for candidate in candidates}:
        raise ValueError("the sweep did not time exactly the catalog it reported")
    for candidate in candidates:
        result = by_id[candidate["id"]]
        if _knob_tuple(result) != _knob_tuple(candidate):
            raise ValueError("timed knobs did not resolve to the enrolled candidate")
        if _feature_map(result, "kernel_features") != _feature_map(
            candidate, "kernel_features"
        ):
            raise ValueError("timing kernel metadata differs from enrolled candidate")
        if not isinstance(result.get("is_valid"), bool):
            raise ValueError(
                "timing response must preserve the benchmark's is_valid verdict"
            )
        # RFC 0019 §13.2: the verdict is required, not defaulted; a missing one means no
        # check ran. `null` means the check could decide nothing.
        if VERDICT not in result or not isinstance(result.get(REASON), str):
            raise ValueError(
                "timing response must carry a numerical-validation verdict "
                "(RFC 0019 §13.2); this benchmark performed no correctness check"
            )
        verdict = numerical_verdict(result[VERDICT])
        elapsed = result.get("robust_time_ms")
        if result.get("succeeded") and (
            not isinstance(elapsed, (int, float))
            or not math.isfinite(elapsed)
            or elapsed <= 0
        ):
            raise ValueError(
                "successful timing requires a positive finite robust_time_ms"
            )
        row = {
            "benchmark": graph_key(first),
            "device": first["device_id"],
            "arch": first["device_arch"].split(":", 1)[0],
            "device_arch": first["device_arch"],
            "engine": first["engine_id"],
            "kernel": candidate["id"],
            "is_valid": result["is_valid"],
            # Separate from `is_valid` ("a measurement was obtained", §8.1): a wrong
            # answer and a run that never happened are different facts (§13.2).
            VERDICT: verdict,
            REASON: result[REASON],
            "succeeded": result.get("succeeded"),
            "skip_reason": result.get("skip_reason"),
            "robustMeanMs": elapsed,
            "minTimeMs": result.get("min_time_ms"),
            "avgTimeMs": result.get("avg_time_ms"),
            # RFC 0019.13 §8.3/§8.5; `evaluate`'s tie band keys on these two names.
            "stddevMs": result.get("stddev_ms"),
            "iters": result.get("iterations"),
            "knob_settings": json.dumps(candidate["knob_settings"], sort_keys=True),
            # The revision the plugin computed the problem features at (RFC 0019 §6.9):
            # recorded for whoever trains on the row, never checked here.
            "feature_semantics_revision": first.get("feature_semantics_revision"),
        }
        if not result["is_valid"]:
            # Not timed, so no timings: a bench that wrote zeros for them would otherwise
            # store a failure that is also a measurement (§8.3).
            for column in ("robustMeanMs", "minTimeMs", "avgTimeMs", "stddevMs"):
                row[column] = None
        if verdict is False:
            # §13.2: suppressed here, where the row is built, so every consumer sees it
            # suppressed; otherwise a wrong-but-fast kernel becomes the label.
            suppress_timings(row)
        for mapping in (
            first["problem_features"],
            first["device_features"],
            candidate["kernel_features"],
        ):
            collision = set(row) & set(mapping)
            if collision:
                raise ValueError(
                    f"published feature names collide with envelope fields: {sorted(collision)}"
                )
            row.update(mapping)
            published.update(mapping)
        # RFC 0019.13 §8.3: throughput = flops / time. The mean, not the robust mean,
        # because §11.2 pins a calibrated score to `avgTimeMs`.
        work, average = row.get("graph.flops"), row["avgTimeMs"]
        if _finite_positive(work) and _finite_positive(average):
            row["tflops"] = work / (average * 1e9)
        rows.append(row)
    return rows, published


def collect_immediate_graph(
    command: list[str],
    environment: dict,
    log_dir: Path,
    commands: list,
    *,
    metric: str,
    timeout: float | None = None,
) -> tuple[list[dict], set[str]]:
    """Measure one engine's ordinary no-search selection without inspecting its catalog.

    The engine picks its kernel for the request's metric (RFC 0019 §11.4), so the metric is
    part of the request.
    """
    if "--knob" in command or "enumerate" in command:
        raise ValueError("L1 collection cannot pin knobs or enumerate candidates")
    response = _run_json(
        [*command, "--collect-immediate", "--ranking-metric", metric, "--json"],
        environment,
        log_dir,
        len(commands),
        commands,
        timeout=timeout,
    )
    return _immediate_rows(response, metric, command[command.index("--engine-id") + 1])


def _immediate_rows(
    response: dict, metric: str, engine_id: str
) -> tuple[list[dict], set[str]]:
    """The training row of one immediate measurement and the feature names it publishes."""
    if response.get("metric") != metric:
        raise ValueError(
            f"immediate measurement was taken for metric {response.get('metric')!r}, "
            f"not the requested {metric!r}"
        )
    graph_key(response)
    row = normalize_row(response)
    if str(row["engine"]) != engine_id:
        raise ValueError("immediate measurement returned another engine")
    return [row], set(json.loads(row["features"]))


def _collect_batch(
    command: list[str],
    graphs: list[Path],
    mode: list[str],
    environment: dict,
    log_dir: Path,
    commands: list,
    *,
    timeout: float | None,
    needs_solo: Callable[[dict], bool],
    measure_one: Callable[[Path], tuple[list[dict], set[str]]],
    parse: Callable[[dict], tuple[list[dict], set[str]]],
) -> list[tuple[list[dict], set[str]] | ValueError]:
    """Run `graphs` through `--graph-list` in `mode`, isolating failures and re-batching
    the untouched tail after a crash or stall."""
    results: list[tuple[list[dict], set[str]] | ValueError] = []
    pending = list(graphs)
    while pending:
        if len(pending) == 1:
            try:
                results.append(measure_one(pending[0]))
            except ValueError as error:
                results.append(error)
            break
        answered = _run_graph_list(
            command,
            pending,
            mode,
            environment,
            log_dir,
            commands,
            timeout=timeout,
        )
        tail: list[Path] = []
        for index, graph in enumerate(pending):
            response = answered.get(str(graph))
            if response is None:
                try:
                    results.append(measure_one(graph))
                except ValueError as error:
                    results.append(error)
                tail = pending[index + 1 :]
                break
            try:
                if needs_solo(response):
                    results.append(measure_one(graph))
                else:
                    results.append(parse(response))
            except ValueError as error:
                results.append(error)
        pending = tail
    return results


def collect_immediate_batch(
    command: list[str],
    graphs: list[Path],
    environment: dict,
    log_dir: Path,
    commands: list,
    *,
    metric: str,
    timeout: float | None = None,
) -> list[tuple[list[dict], set[str]] | ValueError]:
    """`collect_immediate_graph` for each of `graphs`, through one hipdnn_bench process.

    `command` is the bench and its options without `--graph`. The process gets the graphs
    as a `--graph-list` and `timeout` seconds per graph: it is killed once it goes that long
    without answering one. If it crashes or stalls on a graph, that graph is measured alone
    and the untouched tail is re-batched into a fresh `--graph-list` run; a graph it answers
    with a failure (an earlier graph may have left the device or the handle broken) is also
    measured again alone, so a graph is recorded as failed only when it fails in a process
    of its own. Returns, in order, each graph's rows and published names, or the error that
    failed it.
    """
    if "--knob" in command or "enumerate" in command or "--graph" in command:
        raise ValueError("L1 collection cannot pin knobs or enumerate candidates")
    engine_id = command[command.index("--engine-id") + 1]
    return _collect_batch(
        command,
        graphs,
        ["--collect-immediate", "--ranking-metric", metric, "--json"],
        environment,
        log_dir,
        commands,
        timeout=timeout,
        needs_solo=lambda response: response.get("skip_reason") is not None,
        measure_one=lambda graph: collect_immediate_graph(
            [*command, "--graph", str(graph)],
            environment,
            log_dir,
            commands,
            metric=metric,
            timeout=timeout,
        ),
        parse=lambda response: _immediate_rows(response, metric, engine_id),
    )


def collect_catalog_batch(
    command: list[str],
    graphs: list[Path],
    environment: dict,
    log_dir: Path,
    commands: list,
    *,
    engine_descriptor_id: str,
    addressing_table: dict | None = None,
    timeout: float | None = None,
) -> list[tuple[list[dict], set[str]] | ValueError]:
    """`collect_graph` for each of `graphs`, through one hipdnn_bench process sweeping each
    graph's catalog in turn.

    As `collect_immediate_batch`: a graph that crashes or stalls the process is swept alone
    and the untouched tail is re-batched; a graph answered with a failure or whose every
    candidate failed is swept again alone, since an earlier graph may have left the device
    broken and a sweep stores failed candidates as rows. Returns, in order, each graph's
    rows and published names, or the error that failed it.
    """
    if "enumerate" in command or "--graph" in command:
        raise ValueError("a catalog sweep cannot enumerate a page or name one graph")
    return _collect_batch(
        command,
        graphs,
        ["--sweep", "--json"],
        environment,
        log_dir,
        commands,
        timeout=timeout,
        needs_solo=lambda response: (
            response.get("skip_reason") is not None
            or not _any_candidate_succeeded(response)
        ),
        measure_one=lambda graph: collect_graph(
            [*command, "--graph", str(graph)],
            environment,
            log_dir,
            commands,
            engine_descriptor_id=engine_descriptor_id,
            addressing_table=addressing_table,
            timeout=timeout,
        ),
        parse=lambda response: _sweep_rows(
            response,
            command,
            engine_descriptor_id=engine_descriptor_id,
            addressing_table=addressing_table,
        ),
    )


def _any_candidate_succeeded(response: dict) -> bool:
    """Whether a sweep response timed at least one candidate."""
    results = response.get("results")
    return isinstance(results, list) and any(
        isinstance(result, dict) and result.get("succeeded") for result in results
    )


def _run_graph_list(
    command: list[str],
    graphs: list[Path],
    mode: list[str],
    environment: dict,
    log_dir: Path,
    commands: list,
    *,
    timeout: float | None,
) -> dict[str, dict]:
    """Run one hipdnn_bench process over `graphs` as a `--graph-list` in `mode`, and return
    each answered graph's JSON line by its `graph_path`.

    `command` is the bench and its options without `--graph`. The process gets `timeout`
    seconds per graph: it is killed once it goes that long without answering one.
    """
    ordinal = len(commands)
    log_dir.mkdir(parents=True, exist_ok=True)
    graph_list = log_dir / f"{ordinal:06d}.graphs.txt"
    graph_list.write_text("".join(f"{graph}\n" for graph in graphs), encoding="utf-8")
    _, stdout, _ = _run_bench(
        [*command, "--graph-list", str(graph_list), *mode],
        environment,
        log_dir,
        ordinal,
        commands,
        timeout=timeout,
        record={"graphs": [str(graph) for graph in graphs]},
        per_line=True,
    )
    answered: dict[str, dict] = {}
    for line in stdout.splitlines():
        try:
            response = json.loads(line)
        except ValueError:
            continue
        if isinstance(response, dict) and isinstance(response.get("graph_path"), str):
            answered.setdefault(response["graph_path"], response)
    return answered


def _catalog_label(
    metric: str, usable: pd.DataFrame, defaulted: bool, role: str
) -> tuple:
    """(declared metric, target, calibrated, timing statistic) for a catalog ranker.

    RFC 0019 §13.4: the metric fixes the label; this only checks the corpus supplies it.
    """
    label = ranking_metric(metric).label
    if label in usable.columns and bool(
        pd.to_numeric(usable[label], errors="coerce").gt(0).all()
    ):
        # Calibrated, so usable cross-engine (RFC 0019 §11.1, §11.2). `avgTimeMs`, not the
        # robust mean, because §11.2 pins a calibrated score to the mean.
        return metric, label, True, LABEL_STATISTIC
    if not defaulted:
        raise ValueError(
            f"--metric {metric} needs a positive {label!r} on every measured candidate, and "
            "this corpus does not carry one (tflops needs the engine to publish graph.flops)"
        )
    # Fallback: a millisecond score still ranks this engine's catalog (RFC 0019.13 §2.5)
    # but forfeits the cross-engine role, so it declares no metric (RFC 0019 §3.1).
    logger.warning(
        "Not every measured candidate carries a positive graph.flops and avgTimeMs, so "
        "%s is trained on robustMeanMs/min with no score.metric and score.calibrated=false. "
        "That ranks this engine's catalog correctly (RFC 0019.13 §2.5, §15.1) but forfeits "
        "the cross-engine role RFC 0019 §11.1 gives it: the score is not comparable with "
        "another engine's, so §11.2's `B only` ranking row does not apply and the thorough "
        "policy falls back to this engine's L1 prediction instead of its configuration score.",
        role,
    )
    return None, "robustMeanMs", False, "robustMeanMs"


def read_regime_manifest(manifest: Path) -> dict:
    """benchmark -> its regime columns, from one `hipdnn_corpus_gen` manifest.csv.

    Facet columns run from after `regime` up to `source`; they become envelope columns
    (`regime`, `regime.<facet>`, `regime.operation`, and `source` as `SOURCE_COLUMN`),
    never features.
    """
    labels: dict = {}
    with Path(manifest).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames or []
        if "benchmark" not in columns or "regime" not in columns:
            return labels
        end = (
            columns.index("source")
            if "source" in columns
            else columns.index("regime") + 1
        )
        facets = columns[columns.index("regime") + 1 : end]
        for record in reader:
            labels[record["benchmark"]] = {
                "regime": record["regime"],
                **{f"regime.{facet}": record[facet] for facet in facets},
                # Two operations may share a regime label, so record which one.
                **({"regime.operation": record["op"]} if record.get("op") else {}),
                # Model-sourced vs synthetic shapes, for `evaluate`'s per-source table.
                **({SOURCE_COLUMN: record["source"]} if record.get("source") else {}),
            }
    return labels


def corpus_regimes(graph_paths) -> dict:
    """Each graph's regime, from its corpus's `manifest.csv`: benchmark -> columns.

    Feeds `evaluate`'s per-regime and per-source tables (RFC 0019.13 §11.2).
    """
    labels: dict = {}
    for directory in sorted(
        {
            parent
            for path in graph_paths
            for parent in (Path(path).parent, Path(path).parent.parent)
        }
    ):
        if (directory / "manifest.csv").is_file():
            labels.update(read_regime_manifest(directory / "manifest.csv"))
    return labels


def _measure(
    args: argparse.Namespace, tree: Path, stage: Path, sources: list, immediate: bool
) -> dict:
    """Run the benchmark over `--graphs` into `stage`: the measuring half of generate.

    Returns exactly what training reads, which a dataset converted from `--collect-only`
    output (`--dataset`) can later hand back.
    """
    if args.engine_id is None:
        raise ValueError("--engine-id is required to measure")
    bench = shutil.which(args.bench)
    if bench is None:
        raise ValueError(f"hipdnn_bench executable {args.bench!r} was not found")
    graphs = discover_graphs(args.graphs)
    if args.shard:
        index, count = parse_shard(args.shard)
        # Strided, not contiguous: a corpus is written regime by regime.
        total = len(graphs)
        graphs = graphs[index::count]
        if not graphs:
            raise ValueError(f"shard {args.shard} of {total} graph(s) is empty")
    collected_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    provenance, ued, exposed, kernel_fields, ordinals = None, {}, {}, set(), {}
    if not immediate:
        provenance = snapshot_provenance(tree, args.engine, args.arch)
        if "kmds" in provenance:
            raise ValueError(
                "generate measures an engine that declares no slots; a slotted engine is "
                "swept with hipdnn_bench --sweep, added to a dataset, and trained one slot at "
                "a time with --dataset and --slot"
            )
        ued_path, ued = _descriptor(tree, ".ued.json", provenance["ued"]["id"])
        _, kmd = _descriptor(tree, ".kmd.json", provenance["kmd"]["id"])
        kernel_fields = {"kernel." + field["name"] for field in kmd["fields"]}
    # The bench loads only the measured tree, from an empty cache of its own, untuned: an
    # L1 label is the engine's own pick, not a caller's winner record (bench_env.py).
    # Outside the stage, which becomes the output; removed when measuring ends.
    bench_cache = tempfile.TemporaryDirectory(prefix="uhd-bench-cache-")
    environment = bench_environment(
        descriptor_dir=tree, cache_dir=Path(bench_cache.name)
    )
    if not immediate:
        collection_tree = stage / "collection_descriptors"
        shutil.copytree(tree, collection_tree)
        exposed = dict(ued)
        # RFC 0019 §13.2: expose every KMD field so each catalog entry has a unique knob
        # tuple. The engine numbers non-int fields; addressing.observe reads that
        # numbering back rather than re-deriving it.
        exposed["knobs"] = [field["name"] for field in kmd["fields"]]
        write_json(collection_tree / ued_path.relative_to(tree), exposed)
        write_json(stage / "shipping_ued.json", ued)
        environment["HIPDNN_DESCRIPTOR_DIR"] = str(collection_tree)
    rows = {source: [] for source in sources}
    commands, graph_inputs, failed_graphs = [], [], []
    published = set()

    def skip(graph: Path, graph_input: dict, error: ValueError) -> None:
        # A failing graph is skipped whole (every device and metric, so all corpora cover
        # one problem set); `run_generate`'s failure budget catches systematic failures.
        failed_graphs.append({**graph_input, "error": str(error)})
        logger.warning("graph %s skipped: %s", graph, error)

    prepared = []
    for graph_index, graph in enumerate(graphs):
        payload = graph.read_bytes()
        # The bench detects the format by content, not extension; keep the source's form.
        binary = not payload.lstrip().startswith(b"{")
        saved_graph = (
            stage / "graphs" / f"{graph_index:06d}{'.fb' if binary else '.json'}"
        )
        saved_graph.parent.mkdir(exist_ok=True)
        graph_input = {
            "source": str(graph),
            "copy": str(saved_graph.relative_to(stage)),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
        graph_inputs.append(graph_input)
        try:
            if immediate and not binary:
                graph_document = json.loads(payload.decode("utf-8"))
                if not isinstance(graph_document, dict):
                    raise ValueError("graph input must be a JSON object")
                if not graph_document.get("id"):
                    canonical = json.dumps(
                        graph_document,
                        sort_keys=True,
                        separators=(",", ":"),
                        allow_nan=False,
                    )
                    graph_document["id"] = str(
                        uuid.uuid5(uuid.NAMESPACE_URL, "hipdnn:graph:" + canonical)
                    )
                write_json(saved_graph, graph_document)
            else:
                # A serialized graph carries its own id, which the bench preserves and
                # reports as `graph_id`.
                saved_graph.write_bytes(payload)
        except ValueError as error:
            skip(graph, graph_input, error)
            continue
        prepared.append((graph, saved_graph, graph_input))

    command = [bench, "--engine-id", str(args.engine_id)]
    if args.plugin_dir:
        command.extend(["--plugin-dir", str(Path(args.plugin_dir).resolve())])
    for knob in args.knob:
        command.extend(["--knob", knob])

    def measure_one(saved_graph: Path, run_env: dict, source):
        try:
            if immediate:
                return collect_immediate_graph(
                    [*command, "--graph", str(saved_graph)],
                    run_env,
                    stage / "commands",
                    commands,
                    metric=source,
                    timeout=args.bench_timeout,
                )
            return collect_graph(
                [*command, "--graph", str(saved_graph)],
                run_env,
                stage / "commands",
                commands,
                addressing_table=ordinals,
                engine_descriptor_id=ued["id"],
                timeout=args.bench_timeout,
            )
        except ValueError as error:
            return error

    batch = args.bench_batch
    # A training L1 run checks the UHD id the engine reads on its first measured graph
    # (below), so graphs are measured alone until one produces rows: a refusal costs one
    # graph, not a batch.
    pos = 0
    while pos < len(prepared):
        size = (
            1
            if immediate and not args.collect_only and not any(rows.values())
            else batch
        )
        chunk = prepared[pos : pos + size]
        pos += len(chunk)
        graph_rows = [{source: [] for source in sources} for _ in chunk]
        graph_names = [set() for _ in chunk]
        errors: dict[int, ValueError] = {}
        for device in args.device or [environment.get("HIP_VISIBLE_DEVICES")]:
            run_env = dict(environment)
            if device is not None:
                run_env["HIP_VISIBLE_DEVICES"] = device
            for source in sources:
                # A graph that failed once is not measured again on another device/metric.
                live = [index for index in range(len(chunk)) if index not in errors]
                if len(live) > 1:
                    graphs_live = [chunk[index][1] for index in live]
                    outcomes = (
                        collect_immediate_batch(
                            command,
                            graphs_live,
                            run_env,
                            stage / "commands",
                            commands,
                            metric=source,
                            timeout=args.bench_timeout,
                        )
                        if immediate
                        else collect_catalog_batch(
                            command,
                            graphs_live,
                            run_env,
                            stage / "commands",
                            commands,
                            engine_descriptor_id=ued["id"],
                            addressing_table=ordinals,
                            timeout=args.bench_timeout,
                        )
                    )
                else:
                    outcomes = [
                        measure_one(chunk[index][1], run_env, source) for index in live
                    ]
                for index, outcome in zip(live, outcomes):
                    if isinstance(outcome, ValueError):
                        errors[index] = outcome
                        continue
                    collected, names = outcome
                    graph_rows[index][source].extend(collected)
                    graph_names[index].update(names)
        for index, (graph, _, graph_input) in enumerate(chunk):
            if index in errors:
                skip(graph, graph_input, errors[index])
                continue
            if immediate and not args.collect_only and not any(rows.values()):
                # The id an opaque engine reads does not vary by graph, so check it on the
                # first graph rather than after the corpus. Collect-only trains nothing.
                requested = _requested_uhd_ids(args.uhd_ids, list(sources))
                for source in sources:
                    if graph_rows[index][source]:
                        _declared_uhd_id(
                            json.loads(graph_rows[index][source][0]["binding"]),
                            source,
                            requested.get(source),
                        )
            for source in sources:
                rows[source].extend(graph_rows[index][source])
            published.update(graph_names[index])
    regimes = corpus_regimes(graphs)
    for source in sources:
        for row in rows[source]:
            row.update(regimes.get(str(row["benchmark"]), {}))
    bench_cache.cleanup()
    return {
        "collected_at": collected_at,
        "rows": rows,
        "published": published,
        "commands": commands,
        "graph_inputs": graph_inputs,
        "provenance": provenance,
        "kernel_fields": kernel_fields,
        "knob_encodings": addressing.as_manifest(ordinals),
        "shipping_knobs": ued.get("knobs", []),
        "collection_knobs": exposed.get("knobs", []),
        "failed_graphs": failed_graphs,
    }


def _over_budget(
    failed_graphs: list, graph_count: int, budget: float, saved: bool
) -> ValueError:
    """The refusal of a run whose failed graphs exceed `--max-graph-failures`, listing them.

    `saved`: the graphs that did measure were written as a collection in the stage.
    """
    listed = "\n".join(
        f"  {failure['source']}: {failure['error']}" for failure in failed_graphs[:10]
    )
    more = (
        f"\n  ... and {len(failed_graphs) - 10} more" if len(failed_graphs) > 10 else ""
    )
    recovery = (
        "\nThe measured graphs are kept as a collection; `python -m uhd_gen.dataset add "
        "--collection` converts it for `generate --dataset` without measuring again"
        if saved
        else ""
    )
    return ValueError(
        f"{len(failed_graphs)} of {graph_count} graph(s) failed collection, over "
        f"the --max-graph-failures budget of {budget:g}:\n{listed}{more}{recovery}"
    )


def discover_graphs(supplied: list[str]) -> list[Path]:
    """The graph files `--graphs` names, sorted and each once.

    A `hipdnn_corpus_gen` root is read through its `manifest.json` graph list rather than
    searched (the manifest is JSON but not a graph); a listed graph that is missing is an
    error.
    """
    graphs = set()
    for text in supplied:
        path = Path(text).resolve()
        manifest = (
            path / MANIFEST
            if path.is_dir()
            else path if path.name == MANIFEST else None
        )
        if manifest is not None and manifest.is_file():
            graphs.update(_manifest_graphs(manifest))
        elif path.is_dir():
            # `hipdnn_corpus_gen` writes binary FlatBuffers (`graphs/*.fb`); a nested
            # corpus root's manifest is not a graph.
            graphs.update(
                found
                for found in [*path.rglob("*.json"), *path.rglob("*.fb")]
                if found.name != MANIFEST
            )
        else:
            graphs.add(path)
    if not graphs or any(not path.is_file() for path in graphs):
        raise ValueError("--graphs must identify existing graph .json or .fb files")
    return sorted(graphs)


def _manifest_graphs(manifest: Path) -> list[Path]:
    document = json.loads(manifest.read_text(encoding="utf-8"))
    rows = document.get("graphs") if isinstance(document, dict) else document
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{manifest}: expected a nonempty graphs list")
    graphs = []
    for row in rows:
        named = row.get("file") if isinstance(row, dict) else None
        if not isinstance(named, str) or not named:
            raise ValueError(f"{manifest}: every graphs entry must name its file")
        graph = (manifest.parent / named).resolve()
        if not graph.is_file():
            raise ValueError(f"{manifest} lists {named}, which does not exist")
        graphs.append(graph)
    return graphs


def _requested_uhd_ids(values: list[str], metrics: list[str]) -> dict[str, str]:
    """`--uhd-id` as requested metric -> UUID for this run's metrics."""
    from .promote import parse_uhd_ids

    ids = parse_uhd_ids(values)
    if None in ids:
        if len(metrics) != 1:
            raise ValueError(
                "a bare --uhd-id names one UHD, and this run emits one per metric; "
                "name each as METRIC=UUID"
            )
        return {metrics[0]: ids[None]}
    unrequested = sorted(set(ids) - set(metrics))
    if unrequested:
        raise ValueError(
            f"--uhd-id names {', '.join(unrequested)}, which --metric does not request"
        )
    return ids


def _declared_uhd_id(binding: dict, metric: str, requested: str | None) -> str | None:
    """The id an L1 model for `metric` must carry, or None to mint one.

    A UED-less engine reads only the per-metric id its provider declares
    (`binding.uhd_id`): a contradicting --uhd-id is refused, and with neither the run
    stops rather than minting an id the engine never reads.
    """
    declared = binding.get("uhd_id")
    if "ued" in binding["trained_against"]:
        # A UED role map binds whatever id promotion writes into it.
        return requested
    if declared is not None:
        declared = descriptor_id(declared, "binding.uhd_id")
        if requested is not None and requested != declared:
            raise ValueError(
                f"--uhd-id {metric}={requested} contradicts the id "
                f"{binding['engine']} declares for {metric} ({declared})"
            )
        return declared
    if requested is None:
        raise ValueError(
            f"{binding['engine']} owns no UED, so it reads only the UHD ids its provider "
            f"declares per metric, and its description reports none for {metric}. Pass "
            f"--uhd-id {metric}=<uuid> naming the id the provider declares; a minted id would "
            "install a model the engine never reads"
        )
    return requested


def withheld_kernel_fields(
    kmd_fields: list[str], knobs: list[str], published
) -> list[dict]:
    """The KMD fields generation never offers as `$kernel.*` features, each with why.

    The runtime admits a `$kernel.*` axis only if it is a knob of the shipping UED; a
    graph-bound field is still readable through its problem-side twin.
    """
    twins = graph_bound_twins(published)
    withheld = []
    for field in kmd_fields:
        if field in knobs:
            continue
        if field in twins:
            withheld.append(
                {
                    "field": field,
                    "reason": "graph_bound",
                    "read_instead": twins[field],
                    "detail": "the matcher binds it from the graph, so the problem column "
                    "carries the same value",
                }
            )
        else:
            withheld.append(
                {
                    "field": field,
                    "reason": "not_a_shipping_knob",
                    "detail": "the shipping UED does not expose it, so the runtime would "
                    "refuse a model ranking on it",
                }
            )
    return withheld


#: The value a defaulted feature takes on a graph whose operation has no such field. Outside
#: every real extent, stride and padding, so a tree can tell "not this kind of operation" apart.
ABSENT_FIELD_VALUE = -1


def _operation_fields(train_frame: pd.DataFrame, published: set[str]) -> list[str]:
    """Numeric problem fields some operations publish and others lack (a convolution's stride
    beside a batchnorm): present in every row of each operation that has them, absent from
    every row of each that does not. A field missing at random is not one of them.

    An operation is the corpus's `regime.operation` where rows carry it, else the graph's node
    types, which every collected row publishes."""
    if "regime.operation" in train_frame.columns:
        operations = train_frame["regime.operation"].astype(str)
    else:
        node_types = [
            name
            for name in sorted(train_frame.columns)
            if name.startswith("graph.nodes[") and name.endswith("].type")
        ]
        if not node_types:
            return []
        types = train_frame[node_types].fillna("").astype(str)
        operations = types[node_types[0]]
        for name in node_types[1:]:
            operations = operations + "|" + types[name]
    fields = []
    for name in sorted(published):
        if name.startswith(("kernel.", "device.")):
            continue
        present = train_frame[name].notna()
        if present.all() or not present.any():
            continue
        by_operation = present.groupby(operations)
        if not (by_operation.all() == by_operation.any()).all():
            continue
        values = train_frame.loc[present, name]
        if values.map(
            lambda value: isinstance(value, (int, float))
            and not isinstance(value, bool)
        ).all():
            fields.append(name)
    return fields


def feature_recipe(
    train_frame: pd.DataFrame,
    published: set[str],
    authored: list | None,
    kmd_fields: list[str] | None,
    knobs: list[str],
    pairs: list[tuple[str, str]],
    optional: tuple = (),
) -> tuple[list, list]:
    """(signature, omitted proposals): the authored recipe, or one proposed from the corpus.

    `kmd_fields` is None for an engine-level run. For a catalog run, `$kernel.*` axes must
    be shipping UED knobs, checked here before training rather than at promotion. A proposal
    reads a tensor identifier only through its `presence_flag`; an authored recipe is taken
    as written. A column some rows leave unbound is proposed if it is one of hipDNN's
    `optional` features, which training reads through value_or_default, or if some operations
    always publish it and others never do (`_operation_fields`: a convolution's stride beside
    a batchnorm), read as value_or_default with `ABSENT_FIELD_VALUE` so one model over several
    operations keeps each one's own fields; any other gap (a rank some rows' tensor lacks)
    leaves the column out. A proposal then adds the derived features
    (`physics.derived_features`) of each operation the corpus holds, specialized to the fields
    the engine publishes.
    """
    omitted = []
    if authored is not None:
        signature = authored
    else:
        scalar_columns, identifiers, legal_kernel_fields, excluded = proposal_columns(
            train_frame, published, kmd_fields, knobs, optional
        )
        # A field only some operations publish is read with ABSENT_FIELD_VALUE below, so it
        # is not also proposed as an optional feature. The exclusion rules and the identifier
        # rule apply to it as to any other column.
        settled = set(identifiers) | {entry["expression"][1:] for entry in excluded}
        operation_fields = []
        operation_identifiers = []
        for name in _operation_fields(train_frame, published):
            if name in settled:
                continue
            if (reason := exclusion_reason(name)) is not None:
                excluded.append({"expression": "$" + name, "reason": reason})
            elif is_tensor_identifier(name):
                operation_identifiers.append(name)
            else:
                operation_fields.append(name)
        scalar_columns = [
            name for name in scalar_columns if name not in operation_fields
        ]
        signature, omitted = propose_features(
            train_frame[scalar_columns], legal_kernel_fields, pairs
        )
        guards = {
            name: default_for("$" + name, found)
            for name in identifiers
            if (found := optional_feature_of(name, optional)) is not None
        }
        guards.update({name: ABSENT_FIELD_VALUE for name in operation_identifiers})
        identifiers = identifiers + operation_identifiers
        signature = (
            signature
            + [presence_flag(name, guards.get(name)) for name in identifiers]
            + [
                guarded_read("$" + name, ABSENT_FIELD_VALUE)
                for name in operation_fields
            ]
            + list(derived_features(train_frame, published).values())
        )
        omitted = excluded + omitted + identifier_omissions(identifiers, guards)
    if not isinstance(signature, list) or not signature:
        raise ValueError("the feature recipe must be a nonempty canonical array")
    if kmd_fields is not None:
        require_admissible_kernel_axes(
            signature, knobs, kmd_fields, "the feature recipe"
        )
    return signature, omitted


def _drop_slice_warning(report: dict) -> None:
    """Generate scores a slice it has just verified held out, at --eval-fraction 1.0 because
    the slice is the whole input: evaluate's "no held-out slice" warning does not apply.
    """
    report["warnings"] = [
        warning
        for warning in report.get("warnings", [])
        if not warning.startswith("NO HELD-OUT SLICE")
    ]


def _relocate_stage(stage: Path, output: Path) -> None:
    """Recorded paths must refer to the final output rather than the staging directory."""
    old_root = str(stage)

    def relocate(value):
        if isinstance(value, str):
            return (
                str(output) + value[len(old_root) :]
                if value.startswith(old_root)
                else value
            )
        if isinstance(value, list):
            return [relocate(item) for item in value]
        if isinstance(value, dict):
            return {key: relocate(item) for key, item in value.items()}
        return value

    # Only the JSON generate wrote: `commands/` holds the bench's raw stdout, which a
    # crashed graph can leave empty or truncated.
    for path in stage.rglob("*.json"):
        if {"collection_descriptors", "graphs", "commands"} & set(
            path.relative_to(stage).parts
        ):
            continue
        write_json(path, relocate(json.loads(path.read_text(encoding="utf-8"))))


def _train_and_score(
    train_args: list[str],
    eval_args: list[str],
    model_dir: Path,
    what: str,
    slot: str | None = None,
) -> tuple[Path, dict]:
    """Train a model into `model_dir` and score it: `uhd_gen train <train_args>`, then
    `uhd_gen evaluate <eval_args>`. Returns the evaluation report and its path.

    A `slot` ranker must be metric-less (RFC 0021 §7): the loader drops the whole engine
    for one that declares `score.metric`, so a model that does is refused here.
    """
    from .__main__ import main, train

    if train(train_args):
        raise ValueError(f"training {what} failed; no model was published")
    if slot is not None:
        trained = json.loads(
            (model_dir / "heuristic.uhd.json").read_text(encoding="utf-8")
        )
        metric = trained.get("score", {}).get("metric")
        if metric:
            raise ValueError(
                f"slot '{slot}' ranker declares score.metric '{metric}'; a slot ranker "
                "must be metric-less: train it on a timing column with --target <column> "
                "--objective min and no --metric tflops"
            )
    if main(["evaluate", *eval_args]):
        raise ValueError(f"evaluating {what} failed; no model was published")
    report_path = model_dir / "eval_report.json"
    return report_path, json.loads(report_path.read_text(encoding="utf-8"))


def _generate_published(
    args: argparse.Namespace, measured: dict, stage: Path, output: Path, metrics: list
) -> int:
    """Train and score a model from a published dataset, as `train` and `evaluate` would.

    Published rows carry no engine binding and no UED, so the features, label and direction
    are stated rather than inferred, and `generate` leaves installing it to `promote`. With
    `--slot` the model's provenance is the slot's, from `--descriptor-tree`, so `promote`
    accepts it. The holdout is generate's own: `--eval-benchmarks`, `--eval-fraction`, or
    `--recall`.
    """
    from .__main__ import adapter_args, model_encoding_args

    if args.role == ROLE:
        raise ValueError(
            "a published dataset is a measured catalog; train it as a catalog ranker, "
            "not as an engine estimate"
        )
    if not args.no_promote:
        raise ValueError(
            "a published dataset's engine has no UED to install into; pass --no-promote"
        )
    if args.feature_search:
        raise ValueError(
            "--feature-search is not supported for a published dataset; pass --features "
            "or --feature-signature"
        )
    if not (args.features or args.feature_signature):
        raise ValueError(
            "a published dataset names no feature recipe; pass --features or --feature-signature"
        )
    named = ranking_metric(metrics[0]) if args.metric else None
    target = args.target or (named.label if named else None)
    objective = args.objective or (named.objective if named else None)
    if not target or not objective:
        raise ValueError(
            "a published dataset carries no binding to name its label: pass --target and "
            "--objective, or --metric"
        )
    rows = measured["rows"][None]
    frame = pd.DataFrame(rows)
    if target not in frame.columns:
        raise ValueError(f"the dataset has no {target!r} column to train on")
    write_json(stage / "provenance.json", measured["provenance"])
    frame.to_csv(stage / "corpus.csv", index=False, lineterminator="\n")
    write_json(stage / "corpus.json", _absent_as_null(rows))
    grouping = resolve_grouping(frame)
    keys = problem_keys(frame, grouping)
    held = _eval_benchmarks(args.eval_benchmarks) if args.eval_benchmarks else None
    if args.recall:
        in_eval = pd.Series(True, index=frame.index)
    elif held is not None:
        in_eval = frame[BENCHMARK_COLUMN].astype(str).isin(held)
        if not in_eval.any():
            raise ValueError(
                f"none of the {len(held)} --eval-benchmarks graphs is in this dataset; "
                "there is nothing to evaluate on"
            )
    else:
        split = split_problems(
            keys, args.eval_fraction, args.seed, finite_values(frame, keys)
        )
        in_eval = keys.isin(split.eval_problems)
    train_frame = frame if args.recall else frame[~in_eval]
    eval_frame = frame[in_eval]
    if len(set(problem_keys(train_frame, grouping))) < 5:
        raise ValueError(
            "generation needs at least five training problems plus held-out ones"
        )
    train_path, eval_path = stage / "train.json", stage / "eval_corpus.json"
    train_frame.to_csv(stage / "train.csv", index=False, lineterminator="\n")
    write_json(train_path, _absent_as_null(train_frame.to_dict(orient="records")))
    write_json(eval_path, _absent_as_null(eval_frame.to_dict(orient="records")))
    arches = (
        sorted(frame["arch"].astype(str).unique()) if "arch" in frame.columns else []
    )
    model_dir = stage / "model"
    features = (
        ["--feature-signature", str(Path(args.feature_signature).resolve())]
        if args.feature_signature
        else ["--features", *args.features]
    )
    train_args = [
        "--input",
        str(train_path),
        *features,
        "--provenance",
        str(stage / "provenance.json"),
        "--target",
        target,
        "--objective",
        objective,
        "--role",
        args.role,
        "--group-by",
        *grouping.columns,
        "--output-dir",
        str(model_dir),
        "--name",
        args.name,
        "--num-boost-round",
        str(args.num_boost_round),
        "--early-stopping",
        str(args.early_stopping),
        *model_encoding_args(args),
        *adapter_args(args),
        # An mlp_data artifact names its metric, so `train` must be told it. A tree_data
        # model stays what --target/--objective make it: `--metric time` there only picks the
        # label, and a slot ranker has to stay metric-less.
        *(["--metric", named.name] if args.adapter == "mlp_data" else []),
    ]
    if arches:
        train_args += ["--training-arches", *arches]
    for flag, value in (
        ("--group-by-feature", args.group_by_feature),
        ("--descriptor-name", args.descriptor_name),
        ("--model-version", args.model_version),
        ("--engine", args.engine),
        ("--arch", args.arch),
        ("--feature-evaluator", args.feature_evaluator),
    ):
        if value:
            train_args += [flag, str(value)]
    if args.uhd_ids:
        # One model: a bare id, or the one METRIC=UUID entry, names it.
        train_args += ["--uhd-id", args.uhd_ids[0].split("=", 1)[-1]]
    eval_args = [
        "--input",
        str(eval_path),
        "--model-dir",
        str(model_dir),
        "--eval-fraction",
        "1.0",
        "--seed",
        str(args.seed),
        "--include-per-problem",
        "--target",
        target,
        "--objective",
        objective,
    ]
    if args.feature_evaluator:
        eval_args += ["--feature-evaluator", args.feature_evaluator]
    report_path, report = _train_and_score(
        train_args, eval_args, model_dir, "the published dataset", args.slot
    )
    training_keys = set(problem_keys(train_frame, grouping))
    evaluated_keys = set(problem_keys(eval_frame, grouping))
    if not args.recall and training_keys & evaluated_keys:
        raise ValueError("evaluation includes a problem seen during training")
    report["holdout_integrity"] = {
        "status": "recall" if args.recall else "held_out",
        "detail": "Training and evaluation problem identities recorded and compared",
    }
    if not args.recall:
        _drop_slice_warning(report)
    write_json(report_path, report)
    evaluation = (
        "recall" if args.recall else ("eval_set" if held is not None else "holdout")
    )
    write_json(
        stage / "generation_manifest.json",
        {
            "schema": "uhd_gen.generation/2",
            "trained_against": measured["provenance"],
            "collections": measured["collections"],
            "superseded_rows": measured["superseded_rows"],
            "excluded_rows": measured["excluded_rows"],
            "published_dataset": True,
            "training_options": measured["training_options"],
            "models": [
                {
                    "metric": named.name if named else None,
                    "requested_metric": named.name if named else None,
                    "target": target,
                    "objective": objective,
                    "uhd_id": (
                        args.uhd_ids[0].split("=", 1)[-1] if args.uhd_ids else None
                    ),
                    "model_dir": str(model_dir),
                    "corpus": str(stage / "corpus.json"),
                    "training_arguments": ["train", *train_args],
                    "evaluation_arguments": ["evaluate", *eval_args],
                    "training_problem_keys": sorted(training_keys),
                    "eval_problem_keys": sorted(evaluated_keys),
                }
            ],
            "seed": args.seed,
            "eval_fraction": (
                None if args.recall or held is not None else args.eval_fraction
            ),
            "evaluation": evaluation,
            "eval_benchmarks": (
                None
                if held is None
                else {
                    "path": str(Path(args.eval_benchmarks).resolve()),
                    "listed": len(held),
                    "measured": int(eval_frame[BENCHMARK_COLUMN].astype(str).nunique()),
                }
            ),
            "engine_id": measured["engine_id"],
            "training_arches": arches,
            "promotion_role": args.role,
        },
    )
    _relocate_stage(stage, output)
    stage.rename(output)
    print(f"Generated installable UHD: {output / 'model'}")
    return 0


def _check_generate_arguments(
    args: argparse.Namespace, immediate: bool, output: Path, tree: Path
) -> None:
    """Refuse a `generate` request that cannot be honoured, before anything is measured."""
    from .__main__ import check_adapter_options

    check_adapter_options(args)
    if args.feature_search and (args.features or args.feature_signature):
        raise ValueError(
            "--feature-search searches for a recipe and "
            f"{'--features' if args.features else '--feature-signature'} supplies one; "
            "pass one or the other"
        )
    if args.feature_search:
        if args.adapter not in SEARCH_ADAPTERS:
            raise ValueError(
                f"--feature-search scores its candidates for a {' or '.join(SEARCH_ADAPTERS)} "
                f"model, not --adapter {args.adapter}"
            )
        if len(set(args.metric or ())) > 1:
            raise ValueError(
                "--feature-search is scored for one metric's label and every metric shares "
                "the recipe it finds; pass one --metric"
            )
    _dim_tile_pairs(args)
    if not 0 <= args.max_graph_failures < 1:
        raise ValueError("--max-graph-failures must be a fraction in [0, 1)")
    if output.exists():
        raise ValueError(
            "--output-dir must not exist; generation never overwrites a previous run"
        )
    if tree == output or tree in output.parents:
        raise ValueError("--output-dir must be outside the shipping descriptor tree")
    if args.eval_benchmarks and args.recall:
        raise ValueError(
            "--eval-benchmarks holds graphs out; --recall trains on every one of them"
        )
    if not args.recall and not args.eval_benchmarks and not 0 < args.eval_fraction < 1:
        raise ValueError(
            "generate requires a true problem holdout: 0 < --eval-fraction < 1 "
            "(or --recall for an engine whose shape space is closed)"
        )
    if args.shard and not args.collect_only:
        raise ValueError("--shard slices a collection; it needs --collect-only")
    if args.bench_batch < 1:
        raise ValueError("--bench-batch must be at least 1")
    if args.collect_only and args.dataset:
        raise ValueError(
            "--collect-only measures --graphs; it cannot also read --dataset"
        )
    if args.slot and not args.dataset:
        raise ValueError(
            "--slot selects one slot's rows of a slotted sweep; it needs --dataset"
        )
    if args.adapter == "mlp_data":
        if args.slot:
            raise ValueError(
                f"--slot {args.slot} trains a slot ranker, and a slot has no time of its own, "
                "so a slot ranker must be metric-less (RFC 0021 §7); an mlp_data model "
                "always names the metric it predicts. Train a slot ranker with tree_data or "
                "linear_data; mlp_data may be the L1 (--role predict_engine) of a slotted "
                "engine"
            )
        if args.metric is None and not immediate:
            raise ValueError(
                "an mlp_data model names the metric it predicts, and without --metric "
                "generate cannot know before measuring that the corpus supplies the label "
                "(an engine that publishes no graph.flops would fall back to a metric-less "
                "robustMeanMs label, which mlp_data cannot train): pass --metric tflops or "
                "--metric time"
            )
    if args.dataset and (args.knob or args.device or args.workspace_limit is not None):
        raise ValueError(
            "--knob, --device and --workspace-limit shape a measurement, and a "
            "--dataset run measures nothing"
        )
    if immediate:
        if args.knob or args.dim_tile:
            raise ValueError(
                "L1 generation cannot use kernel knobs or dimension/tile candidate features"
            )
        if not tree.is_dir():
            raise ValueError(
                "--descriptor-tree must be an existing descriptor root (it may be empty)"
            )


def _usable_rows(
    frames: dict, immediate: bool, engine: str | None, slot: str | None = None
) -> tuple[dict, CatalogDensity | None]:
    """Each source's rows that may label training, and a catalog's candidate density.

    A deterministic catalog is refused here, naming the cause, rather than after training
    on the "no evaluable candidate ranking" symptom.
    """
    # The §13.2 label gate ran when the rows were chosen (`best_per_shape`): every row here
    # ran, was measured, and was not shown wrong.
    usable = {source: frame.copy() for source, frame in frames.items()}
    if any(candidates.empty for candidates in usable.values()):
        raise ValueError("the benchmark produced no successful valid timings")
    # Such an engine wants the L1 role, and the preserved stage keeps its measurements for
    # that run.
    density = None
    if not immediate:
        density = candidate_density(usable[None])
        if density.deterministic:
            raise DeterministicCatalogError(density.diagnosis(engine, slot))
        thin = density.near_deterministic_warning()
        if thin:
            logger.warning("%s", thin)
    return usable, density


def _split_for_training(
    args: argparse.Namespace,
    rows: dict,
    frames: dict,
    usable: dict,
    sources: list,
    grouping,
    stage: Path,
    staged,
) -> tuple[set | None, dict, dict]:
    """The graphs held out, each source's evaluation corpus when they are named, and each
    source's training rows. `--recall` holds nothing out; `--eval-benchmarks` holds out
    exactly the graphs it lists; otherwise a seeded fraction of problems is drawn.
    """
    held = _eval_benchmarks(args.eval_benchmarks) if args.eval_benchmarks else None
    eval_corpora = {}
    if held is not None:
        measured = set(frames[sources[0]][BENCHMARK_COLUMN].astype(str)) & held
        if not measured:
            raise ValueError(
                f"none of the {len(held)} --eval-benchmarks graphs was measured in this "
                "corpus; there is nothing to evaluate on"
            )
        # The graphs scored are exactly the ones named, every row of them on every device:
        # evaluate scores the whole of this file rather than drawing its own split.
        for source in sources:
            eval_corpora[source] = stage / f"{staged('eval_corpus', source)}.json"
            write_json(
                eval_corpora[source],
                _absent_as_null(
                    [
                        row
                        for row in rows[source]
                        if str(row.get(BENCHMARK_COLUMN)) in held
                    ]
                ),
            )
    train_frames = {}
    for source in sources:
        candidates = usable[source]
        if args.recall:
            # A closed shape space: holding shapes out would hide ones the model will
            # certainly meet.
            train_frames[source] = candidates
        elif held is not None:
            train_frames[source] = candidates[
                ~candidates[BENCHMARK_COLUMN].astype(str).isin(held)
            ]
        else:
            source_keys = problem_keys(frames[source], grouping)
            split = split_problems(
                source_keys,
                args.eval_fraction,
                args.seed,
                finite_values(frames[source], source_keys),
            )
            train_frames[source] = candidates[
                ~problem_keys(candidates, grouping).isin(split.eval_problems)
            ]
        if len(set(problem_keys(train_frames[source], grouping))) < 5:
            raise ValueError(
                "generation needs at least five training graph/device groups plus held-out problems"
            )
    return held, eval_corpora, train_frames


def _mlp_options(args: argparse.Namespace) -> dict:
    """The `fit_mlp` options the caller gave `--mlp-*`, for the search's gate, which fits the
    ensemble the model will be (its members included) and seeds each fit itself."""
    from .__main__ import mlp_fit_options

    return {
        option: value
        for option, value in mlp_fit_options(args).items()
        if option != "seed"
    }


def _dim_tile_pairs(args: argparse.Namespace) -> list[tuple[str, str]]:
    """The `--dim-tile` pairs, (dimension, kernel field), without a leading `$`."""
    pairs = []
    for pair in args.dim_tile:
        parts = pair.split("=", 1)
        if len(parts) != 2:
            raise ValueError("--dim-tile requires DIMENSION=KERNEL_FIELD")
        pairs.append(tuple(part.removeprefix("$") for part in parts))
    return pairs


def _search_recipe(
    args: argparse.Namespace,
    train_frame: pd.DataFrame,
    published: set,
    kmd_fields: list | None,
    knobs: list,
    label: tuple,
    grouping,
    tree: Path,
    stage: Path,
    proposal: list,
    proposal_omitted: list,
    immediate: bool,
) -> dict:
    """What `--feature-search` adds to `proposal` on the training rows (never the evaluation
    slice), for the label of the run's one metric: the recipe, the proposals omitted, and the
    summary the manifest records. The search reads the proposal as `train` reads it (its
    optional features guarded for the metric) and records the proposal's omissions: it reads
    no column the proposal does not, and the recipe keeps every proposal entry, so an entry
    the search alone leaves out (an `optional_categorical` column the proposal reads) would
    name a column the recipe reads. The report and `recipe.json` are written under `stage`.
    """
    from .feature_search import (
        catalog_values_from_tree,
        search_features,
        search_summary,
        write_search,
    )

    declared, target = label[0], label[1]
    columns, identifiers, guards, _ = search_inputs(
        train_frame, published, kmd_fields, knobs, declared, args.feature_evaluator
    )
    report = search_features(
        train_frame,
        columns=columns,
        presence_columns=identifiers,
        guards=guards,
        target=target,
        objective=_label_objective(declared),
        # Folds hold whole graphs, as `train` validates: a graph's rows on several devices
        # stay on one side. Stripped as `problem_keys` strips, so a problem is in one graph.
        groups=train_frame[grouping.columns[0]].astype(str).str.strip(),
        # A catalog ranker is judged by the regret within each problem, as `evaluate`
        # groups one; an engine estimate by its error.
        problems=None if immediate else problem_keys(train_frame, grouping),
        baseline=proposal,
        catalog_values=catalog_values_from_tree(tree, args.engine),
        catalog_source=str(tree),
        seed=args.seed,
        max_candidates=args.max_candidates,
        omitted=proposal_omitted,
        feature_evaluator=args.feature_evaluator,
        adapter=args.adapter,
        boost_rounds=args.num_boost_round,
        early_stopping_rounds=args.early_stopping,
        mlp_options=_mlp_options(args),
        metric=declared,
    )
    paths = write_search(report, stage / "feature_search")
    return {
        "recipe": report["recipe"],
        # What the search read: the report's exclusions name a flag read instead only if
        # the recipe kept it.
        "omitted": report["exclusions"],
        "summary": search_summary(report, paths),
    }


def _feature_signature(
    args: argparse.Namespace,
    train_frame: pd.DataFrame,
    published: set,
    kmd_fields: list | None,
    knobs: list,
    immediate: bool,
    searched: dict | None = None,
) -> tuple[list, list, list]:
    """The one feature recipe every metric shares: authored (`--feature-signature`,
    `--features`) or proposed from the training rows, checked against what the engine
    publishes. Returns it, the proposals omitted, and the KMD fields withheld."""
    pairs = _dim_tile_pairs(args)
    if args.feature_signature:
        authored = json.loads(Path(args.feature_signature).read_text(encoding="utf-8"))
    elif args.features:
        authored = build_features_signature(args.features)
    elif searched is not None:
        authored = searched["recipe"]
    else:
        authored = None
    signature, omitted = feature_recipe(
        train_frame,
        published,
        authored,
        kmd_fields,
        knobs,
        pairs,
        optional_features(args.feature_evaluator),
    )
    if searched is not None:
        omitted = searched["omitted"]
    withheld = withheld_kernel_fields(kmd_fields or [], knobs, published)
    if immediate:
        # Leakage only; whether each entry evaluates on the published features is
        # the shared evaluator's check during training.
        validate_signature(signature)
    unknown = {ref[1:] for ref in signature_references(signature)} - published
    if unknown:
        raise ValueError(
            f"features are not published by this engine: {sorted(unknown)}"
        )
    return signature, omitted, withheld


def _recipe(
    args: argparse.Namespace,
    train_frame: pd.DataFrame,
    published: set,
    kmd_fields: list | None,
    knobs: list,
    immediate: bool,
    label: tuple,
    grouping,
    tree: Path,
    stage: Path,
) -> tuple[list, list, list, dict | None]:
    """The recipe the run trains, the proposals omitted, the KMD fields withheld, and the
    search (None without `--feature-search`). The search adds to the proposal, `--dim-tile`
    pairs included, records the proposal's omissions, and keeps the proposal whenever the
    gate does not pass."""
    search = None
    if args.feature_search:
        proposal, proposal_omitted, _ = _feature_signature(
            args, train_frame, published, kmd_fields, knobs, immediate
        )
        search = _search_recipe(
            args,
            train_frame,
            published,
            kmd_fields,
            knobs,
            label,
            grouping,
            tree,
            stage,
            proposal,
            proposal_omitted,
            immediate,
        )
    signature, omitted, withheld = _feature_signature(
        args, train_frame, published, kmd_fields, knobs, immediate, search
    )
    return signature, omitted, withheld, search


def _promote_all(
    args: argparse.Namespace,
    published_models: list,
    tree: Path,
    arch: str,
    output: Path,
) -> None:
    """Install each published model into `tree`, in order."""
    from .promote import add_promote_arguments, run_promote

    parser = argparse.ArgumentParser()
    add_promote_arguments(parser)
    # Sequentially, each against the role map the previous one wrote; promotion
    # replaces only its own metric's UHD.
    for model_dir, corpus, identity in published_models:
        promote_args = [
            "--model-dir",
            str(model_dir),
            "--descriptor-tree",
            str(tree),
            "--role",
            args.role,
            "--arch",
            arch,
            "--corpus",
            str(corpus),
        ]
        if args.engine:
            promote_args.extend(["--engine", args.engine])
        if identity:
            promote_args.extend(["--uhd-id", identity])
        if args.feature_evaluator:
            promote_args.extend(["--feature-evaluator", args.feature_evaluator])
        if run_promote(parser.parse_args(promote_args)):
            raise ValueError(
                f"promotion failed; validated model and reproducible collection remain at {output}"
            )


def run_generate(args: argparse.Namespace) -> int:
    from .__main__ import adapter_args, install_hint, model_encoding_args
    from .promote import PromoteError, build_plan

    stage = None
    immediate = args.role == ROLE
    # A workspace limit is a query constraint: engine-level (L1) measurements take none, so
    # `hipdnn_bench` refuses it, and a configuration-level row is not an L1 row.
    if args.workspace_limit is not None or (
        immediate
        and any(
            knob.split("=", 1)[0] == "global.workspace_size_limit" for knob in args.knob
        )
    ):
        logger.error(
            "--workspace-limit and --knob global.workspace_size_limit are not supported: "
            "engine-level (%s) measurements take no workspace constraint",
            ROLE,
        )
        return 1
    # One UHD per metric (RFC 0019 §13.4); the first metric named proposes the shared
    # feature recipe.
    metrics = list(dict.fromkeys(args.metric or [DEFAULT_RANKING_METRIC]))
    single = len(metrics) == 1
    try:
        uhd_ids = _requested_uhd_ids(args.uhd_ids, metrics)
        output = Path(args.output_dir).resolve()
        tree = Path(args.descriptor_tree).resolve()
        _check_generate_arguments(args, immediate, output, tree)
        # One catalog sweep feeds every metric's label (RFC 0019 §13.4); an immediate
        # run's kernel choice follows the metric, so each metric is measured separately.
        sources = metrics if immediate else [None]
        output.parent.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix=".uhd-generate-", dir=output.parent))
        superseded, excluded, collections = 0, {}, None
        if args.graphs:
            measured = _measure(args, tree, stage, sources, immediate)
            engine_id = args.engine_id
            failed_graphs = measured["failed_graphs"]
            graph_count = len(measured["graph_inputs"])
            over_budget = len(failed_graphs) > args.max_graph_failures * graph_count
            # An over-budget run still records what it measured, as a collection in the
            # preserved stage, so a dataset can take it without measuring again.
            saved = (args.collect_only and not over_budget) or (
                over_budget and any(measured["rows"].values())
            )
            if saved:
                manifest = write_collection(
                    stage,
                    collected_at=measured["collected_at"],
                    role=args.role,
                    engine=args.engine,
                    engine_id=engine_id,
                    sources=sources,
                    rows=measured["rows"],
                    published=measured["published"],
                    commands=measured["commands"],
                    graph_inputs=measured["graph_inputs"],
                    provenance=measured["provenance"],
                    knob_encodings=measured["knob_encodings"],
                    shipping_knobs=measured["shipping_knobs"],
                    collection_knobs=measured["collection_knobs"],
                    kernel_fields=measured["kernel_fields"],
                    shard=args.shard,
                    failed_graphs=failed_graphs,
                )
            if over_budget:
                write_json(stage / "failed_graphs.json", failed_graphs)
                raise _over_budget(
                    failed_graphs, graph_count, args.max_graph_failures, saved
                )
            if args.collect_only:
                stage.rename(output)
                stage = None
                print(
                    f"Collected {sum(manifest['row_counts'].values())} measurement(s) of "
                    f"{manifest['graph_count']} graph(s): {output}"
                )
                return 0
            graph_inputs = measured["graph_inputs"]
            # measurements.json keeps every measurement this run made; training reads the
            # usable ones, one per configuration per shape, the best.
            recorded = {source: list(measured["rows"][source]) for source in sources}
            for source in sources:
                kept, dropped, removed = best_measurements(
                    [(str(row["device"]), row) for row in measured["rows"][source]]
                )
                measured["rows"][source] = [row for _, row in kept]
                superseded += dropped
                for reason, count in removed.items():
                    excluded[reason] = excluded.get(reason, 0) + count
        else:
            # Rows and everything training reads come back from the dataset.
            measured = load_dataset(
                args.dataset, role=args.role, sources=sources, only=args.contribution
            )
            if args.slot:
                measured = slot_view(
                    measured,
                    args.slot,
                    snapshot_provenance(tree, args.engine, args.arch, args.slot),
                )
            if measured["from_published"]:
                code = _generate_published(args, measured, stage, output, metrics)
                stage = None if code == 0 else stage
                return code
            engine_id = (
                args.engine_id if args.engine_id is not None else measured["engine_id"]
            )
            graph_inputs = measured["graphs"]
            superseded, excluded, collections = (
                measured["superseded_rows"],
                measured["excluded_rows"],
                measured["collections"],
            )
            logger.info(
                "training from %d collection(s); %d row(s) set aside for a better "
                "measurement of the same configuration on the same shape, %d removed as "
                "unusable %s",
                len(collections),
                superseded,
                sum(excluded.values()),
                excluded,
            )
            for warning in measured["warnings"]:
                logger.warning("%s", warning)
        rows, published, commands = (
            measured["rows"],
            measured["published"],
            measured["commands"],
        )
        provenance, kernel_fields = measured["provenance"], measured["kernel_fields"]
        knob_encodings = measured["knob_encodings"]
        shipping_knobs, collection_knobs = (
            measured["shipping_knobs"],
            measured["collection_knobs"],
        )
        # Shipping UED knobs and KMD fields as recorded; feature_recipe checks the recipe
        # against both.
        knobs = list(shipping_knobs)
        kmd_fields = (
            None
            if immediate
            else sorted(f.removeprefix("kernel.") for f in kernel_fields)
        )
        failed_graphs = measured.get("failed_graphs", [])
        if immediate:
            for source in sources:
                if rows[source]:
                    # The declared id does not vary by graph, so each metric's first row
                    # settles it.
                    uhd_ids[source] = _declared_uhd_id(
                        json.loads(rows[source][0]["binding"]),
                        source,
                        uhd_ids.get(source),
                    )

        # One corpus per source, named plainly when there is only one.
        def staged(stem: str, source) -> str:
            return stem if len(sources) == 1 else f"{stem}_{source}"

        frames, corpora = {}, {}
        if args.graphs:
            # Everything measured, failures and repeats included; the corpus files hold
            # what training read. (A dataset keeps its own.)
            for source in sources:
                write_json(
                    stage / f"{staged('measurements', source)}.json",
                    _absent_as_null(recorded[source]),
                )
        if any(not rows[source] for source in sources):
            raise ValueError("the benchmark produced no successful valid timings")
        warnings = list(measured.get("warnings", []))
        if immediate:
            measured_bindings = {
                source: training_binding(normalize_corpus(pd.DataFrame(rows[source])))
                for source in sources
            }
            provenance, warning = _join_provenance(
                provenance, list(measured_bindings.values())
            )
            if warning:
                logger.warning("%s", warning)
                warnings.append(warning)
            if args.engine and any(
                args.engine
                not in (binding["engine"], provenance.get("ued", {}).get("id"))
                for _, binding, _ in measured_bindings.values()
            ):
                raise ValueError("--engine does not match the collected engine binding")
        for source in sources:
            frame = pd.DataFrame(rows[source])
            if immediate:
                frame = _as_trained(measured_bindings[source][0], provenance)
            elif frame.duplicated(["benchmark", "device", "kernel"]).any():
                raise ValueError(
                    "the graph/device corpus contains duplicate candidate measurements"
                )
            frame.to_csv(
                stage / f"{staged('corpus', source)}.csv",
                index=False,
                lineterminator="\n",
            )
            corpora[source] = stage / f"{staged('corpus', source)}.json"
            write_json(corpora[source], _absent_as_null(rows[source]))
            frames[source] = frame
        write_json(stage / "provenance.json", provenance)
        usable, density = _usable_rows(frames, immediate, args.engine, args.slot)
        # (declared metric, target, calibrated, timing statistic, source) per UHD emitted.
        # L1 is always calibrated, and every calibrated label comes from `avgTimeMs`.
        labels = []
        for metric in metrics:
            if immediate:
                labels.append(
                    (
                        metric,
                        ranking_metric(metric).label,
                        True,
                        LABEL_STATISTIC,
                        metric,
                    )
                )
            else:
                labels.append(
                    (
                        *_catalog_label(
                            metric, usable[None], args.metric is None, args.role
                        ),
                        None,
                    )
                )
        grouping = resolve_grouping(frames[sources[0]])
        held, eval_corpora, train_frames = _split_for_training(
            args, rows, frames, usable, sources, grouping, stage, staged
        )
        # The first source proposes (or searches) and checks the one feature recipe every
        # metric shares.
        train_frame = train_frames[sources[0]]
        # What needs no recipe is refused before the search spends its time.
        coverage = device_field_coverage(train_frame)
        arches = sorted(usable[sources[0]]["arch"].unique())
        if args.arch not in (None, "default") and args.arch not in arches:
            raise ValueError(
                "promotion arch is absent from the observed device architectures"
            )
        if args.arch is None and len(arches) != 1:
            raise ValueError(
                "multiple observed architectures require an explicit --arch promotion target"
            )
        signature, omitted, withheld, search = _recipe(
            args,
            train_frame,
            published,
            kmd_fields,
            knobs,
            immediate,
            labels[0],
            grouping,
            tree,
            stage,
        )
        enforce_device_coverage(signature, coverage)
        write_json(stage / "features.json", signature)
        models = []
        # Named for the requested metric, even when a metric-less fallback serves it.
        for requested, (declared, target, calibrated, statistic, source) in zip(
            metrics, labels
        ):
            model_dir = stage / ("model" if single else f"model_{requested}")
            source_train = train_frames[source]
            train_path = stage / f"{staged('train', source)}.json"
            source_train.to_csv(
                stage / f"{staged('train', source)}.csv",
                index=False,
                lineterminator="\n",
            )
            write_json(
                train_path, _absent_as_null(source_train.to_dict(orient="records"))
            )
            train_args = [
                "--input",
                str(train_path),
                "--feature-signature",
                str(stage / "features.json"),
                "--provenance",
                str(stage / "provenance.json"),
                *(
                    # A linear_data model estimates no metric: it trains on the metric's
                    # label, in that metric's direction.
                    ["--target", target, "--objective", _label_objective(declared)]
                    if args.adapter == "linear_data"
                    else (
                        ["--metric", declared]
                        if declared
                        else ["--target", target, "--objective", "min"]
                    )
                ),
                "--timing-statistic",
                statistic,
                "--role",
                args.role,
                "--group-by",
                *grouping.columns,
                "--output-dir",
                str(model_dir),
                "--name",
                args.name if single else f"{args.name} ({requested})",
                "--num-boost-round",
                str(args.num_boost_round),
                "--early-stopping",
                str(args.early_stopping),
                *model_encoding_args(args),
                *adapter_args(args),
                "--training-arches",
                *arches,
            ]
            if calibrated and args.adapter != "linear_data":
                train_args.append("--calibrated")
            if immediate:
                train_args.extend(["--arch", args.arch or arches[0]])
            if uhd_ids.get(requested):
                train_args.extend(["--uhd-id", uhd_ids[requested]])
            if args.feature_evaluator:
                train_args.extend(["--feature-evaluator", args.feature_evaluator])
            for flag, value in (
                ("--descriptor-name", args.descriptor_name),
                ("--model-version", args.model_version),
            ):
                if value:
                    train_args.extend([flag, value])
            # Recall scores every (trained) shape: fit to the served space, not
            # extrapolation.
            eval_args = [
                "--input",
                str(eval_corpora.get(source, corpora[source])),
                "--model-dir",
                str(model_dir),
                "--eval-fraction",
                "1.0" if args.recall or held is not None else str(args.eval_fraction),
                "--seed",
                str(args.seed),
                "--include-per-problem",
            ]
            if args.feature_evaluator:
                eval_args.extend(["--feature-evaluator", args.feature_evaluator])
            report_path, report = _train_and_score(
                train_args, eval_args, model_dir, requested, args.slot
            )
            if not report["metrics"]["problems_scored"]:
                # A wholly deterministic catalog was refused above, so this is a thin
                # holdout, not an inert engine; say which, as the remedies differ.
                if report["metrics"].get("deterministic_catalog"):
                    raise DeterministicCatalogError(
                        "every held-out problem has a single candidate, though the corpus as a "
                        "whole does not: the evaluation slice landed entirely on problems with "
                        "nothing to rank. Collect more contested problems, or -- if this engine "
                        f"pins its kernel choice by design -- train --role {ROLE}."
                    )
                raise ValueError(
                    "held-out corpus has no evaluable immediate predictions"
                    if immediate
                    else "held-out corpus has no evaluable candidate ranking"
                )
            evaluated_keys = {
                tuple(key) for key in report["split"]["eval_problem_keys"]
            }
            training_keys = set(problem_keys(source_train, grouping))
            # Only a holdout run must keep evaluation disjoint from training.
            if not args.recall and training_keys & evaluated_keys:
                raise ValueError("evaluation includes a problem seen during training")
            report["holdout_integrity"] = (
                {
                    "status": "recall",
                    "detail": "--recall trains on and scores every shape of a closed shape space",
                }
                if args.recall
                else {
                    "status": "held_out",
                    "detail": "Verified disjoint graph/device identities in recorded training and evaluation slices",
                }
            )
            if not args.recall:
                _drop_slice_warning(report)
            # What the measurements, or the dataset's contributions, say about how they
            # were measured.
            report["warnings"] = [*report.get("warnings", []), *warnings]
            write_json(report_path, report)
            models.append(
                {
                    "metric": declared,
                    "requested_metric": requested,
                    "uhd_id": uhd_ids.get(requested),
                    "model_dir": str(model_dir),
                    "corpus": str(corpora[source]),
                    "training_arguments": ["train", *train_args],
                    "evaluation_arguments": ["evaluate", *eval_args],
                    "training_problem_keys": sorted(training_keys),
                    "eval_problem_keys": sorted(evaluated_keys),
                }
            )
        write_json(
            stage / "generation_manifest.json",
            {
                "schema": "uhd_gen.generation/2",
                "trained_against": provenance,
                "graphs": graph_inputs,
                # Source collections (when nothing was measured), repeats set aside for a
                # better measurement, and rows removed as unusable, per reason.
                "collections": collections,
                "superseded_rows": superseded,
                "excluded_rows": excluded,
                # Graphs skipped within the --max-graph-failures budget, each with its
                # error; their staged copies stay under graphs/.
                "failed_graphs": failed_graphs,
                "max_graph_failures": args.max_graph_failures,
                "commands": commands,
                "features_signature": signature,
                "omitted_proposals": omitted,
                # The search's report path and summary, or null when the recipe was
                # authored or proposed.
                "feature_search": None if search is None else search["summary"],
                # KMD fields never offered as `$kernel.*` features, and why.
                "withheld_kernel_fields": withheld,
                # One entry per UHD: its metric (null if metric-less), model dir, and the
                # exact train/evaluate commands.
                "models": models,
                "device_coverage": coverage,
                # How much of the corpus is contested; the metrics alone don't say how
                # many problems the ranker actually learned from.
                "catalog_density": density.as_dict() if density else None,
                "seed": args.seed,
                "eval_fraction": (
                    None if args.recall or held is not None else args.eval_fraction
                ),
                # "recall": trained on every shape and scored on all of them (a closed shape
                # space); "holdout": scored on a drawn fraction of shapes the model never saw;
                # "eval_set": scored on the named graphs, fixed when their corpus was made.
                "evaluation": (
                    "recall"
                    if args.recall
                    else ("eval_set" if held is not None else "holdout")
                ),
                "eval_benchmarks": (
                    None
                    if held is None
                    else {
                        "path": str(Path(args.eval_benchmarks).resolve()),
                        "listed": len(held),
                        "measured": len(
                            set(frames[sources[0]][BENCHMARK_COLUMN].astype(str)) & held
                        ),
                    }
                ),
                "shipping_knobs": shipping_knobs,
                "collection_knobs": collection_knobs,
                # Each knob ordinal's value as the engine reported it; for reading only,
                # since the runtime derives its own numbering.
                "knob_encodings": knob_encodings,
                "engine_id": engine_id,
                "training_arches": arches,
                "promotion_role": args.role,
                "promotion_arch": args.arch or arches[0],
            },
        )
        # Validate installation against the original tree before publishing any artifacts.
        for model in models:
            build_plan(
                Path(model["model_dir"]),
                tree,
                args.engine,
                role=args.role,
                arch=args.arch or arches[0],
                corpus=Path(model["corpus"]),
                uhd_ids={None: model["uhd_id"]} if model["uhd_id"] else None,
                feature_evaluator=args.feature_evaluator,
            )
        # Where each model and its corpus land once the stage is renamed into place.
        published_models = [
            (
                output / Path(model["model_dir"]).relative_to(stage),
                output / Path(model["corpus"]).relative_to(stage),
                model["uhd_id"],
            )
            for model in models
        ]
        _relocate_stage(stage, output)
        stage.rename(output)
        stage = None
        if not args.no_promote:
            _promote_all(args, published_models, tree, args.arch or arches[0], output)
        for model_dir, _, identity in published_models:
            print(
                f"Generated {'installable' if args.no_promote else 'installed'} UHD: {model_dir}"
            )
            if args.no_promote:
                print(
                    install_hint(model_dir, args.role, args.arch or arches[0], identity)
                )
        return 0
    except (OSError, TypeError, ValueError, KeyError, PromoteError) as error:
        # RFC 0019.13 §8.7: measurements outlive the strategy, so a failure after
        # collection reports the preserved stage instead of deleting it.
        if stage is not None and stage.exists():
            logger.error(
                "%s; the collected corpus and any trained model are preserved at %s "
                "(delete it once you no longer need the measurements)",
                error,
                stage,
            )
        else:
            logger.error("%s", error)
        return 1
