# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""A feature semantics revision is re-stamped only on proof the model's inputs did not move."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest

pytest.importorskip("pandas")

from uhd_gen.features import compute_features_hash
from uhd_gen.provenance import validate_provenance
from uhd_gen.restamp import restamp
from uhd_gen.restamp_semantics import LATEST_REVISION, REVISION_CHANGES

FEATURE_SEMANTICS_HPP = (
    Path(__file__).resolve().parents[3]
    / "plugin_sdk/include/hipdnn_plugin_sdk/heuristics/FeatureSemantics.hpp"
)
UED = {"id": "f7ea7021-d005-538d-8db5-22a9ea6d9cd3", "revision": "1.0"}
KMD = {"id": "331def97-6b65-540e-abda-13651841e429", "revision": "1.0"}
UMD = [{"id": "c0dc7bc9-320c-5d76-845a-7ca30d9ce116", "revision": "1.0"}]


def _write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    return path


def _model(tmp_path, signature, *, metric="time", revision=1, features_hash=None):
    trained = {"ued": UED, "kmd": KMD, "umd": UMD}
    if revision is not None:
        trained["feature_semantics_revision"] = revision
    document = {
        "version": "1.0",
        "id": "727e5401-3b99-49ff-a2fc-68fd4eedbb54",
        "name": "l1",
        "adapter": "mlp_data",
        "features_signature": signature,
        "trained_against": trained,
        "objective": "min" if metric == "time" else "max",
        "score": {"metric": metric, "calibrated": True, "transform": "log"},
        "mlp_data": {"artifact": "model.bin"},
    }
    if features_hash is not None:
        document["features_hash"] = features_hash
    return _write(tmp_path / "model.uhd.json", document)


def _rows(tmp_path, name, features, graphs=30):
    """Rows of graphs `g0`.. publishing `features(i)` in the `features` map, two devices
    each, as a collection holds them."""
    rows = [
        {"benchmark": f"g{i}", "device": device, "features": features(i)}
        for i in range(graphs)
        for device in ("0", "1")
    ]
    return _write(tmp_path / f"{name}.json", rows)


def _forward(i):
    return {"graph.flops": 1e9 * (i + 1), "graph.logical_bytes": 1e6 * (i + 1)}


def _moved(i):
    """An MLA backward graph: revision 2 counts its work on each head dimension."""
    return {**_forward(i), "graph.flops": 1.04e9} if i == 7 else _forward(i)


def test_the_change_table_follows_feature_semantics_hpp():
    # Every revision after 1 says what it changed, and the newest is the build's.
    built = int(
        re.search(
            r"FEATURE_SEMANTICS_REVISION\s*=\s*(\d+)",
            FEATURE_SEMANTICS_HPP.read_text(encoding="utf-8"),
        ).group(1)
    )
    assert LATEST_REVISION == built
    assert sorted(REVISION_CHANGES) == list(range(2, built + 1))


def test_a_model_reading_no_changed_feature_is_restamped_without_rows(tmp_path):
    path = _model(tmp_path, ["$rmsnorm.rows", "$graph.nodes[0].x.dims[1]"])
    before = path.read_text(encoding="utf-8")
    report = restamp(path, write=True)
    assert report["passed"] and report["written"]
    assert report["semantics"]["proof"] == "unread"
    trained = json.loads(path.read_text(encoding="utf-8"))["trained_against"]
    assert trained["feature_semantics_revision"] == LATEST_REVISION
    assert trained["x-restamps"] == [
        {
            "member": "feature_semantics_revision",
            "from": 1,
            "to": LATEST_REVISION,
            "proof": "unread",
            "compared": [],
        }
    ]
    # The proof is extension data: provenance reads the model as before plus the revision.
    assert validate_provenance(trained)["feature_semantics_revision"] == LATEST_REVISION
    assert "x-restamps" not in validate_provenance(trained)
    # Only trained_against changed, in the file's own layout.
    original = json.loads(before)
    rewritten = json.loads(path.read_text(encoding="utf-8"))
    del original["trained_against"], rewritten["trained_against"]
    assert original == rewritten


def test_an_absent_revision_is_revision_one(tmp_path):
    path = _model(tmp_path, ["$rmsnorm.rows"], revision=None)
    report = restamp(path, write=False)
    assert report["passed"] and report["semantics"]["from"] == 1
    assert not report["written"]
    assert (
        "feature_semantics_revision"
        not in json.loads(path.read_text(encoding="utf-8"))["trained_against"]
    )


def test_a_model_without_a_signature_has_no_semantics_to_restamp(tmp_path):
    # The loader checks the revision only of a model with a features_signature.
    report = restamp(_model(tmp_path, [], metric="tflops"), write=True)
    assert report["passed"] and report["already_current"] and not report["written"]
    assert report["semantics"] is None


def test_a_tflops_label_reads_graph_flops(tmp_path):
    # No changed feature in the signature, but the label is graph.flops over time.
    path = _model(tmp_path, ["$rmsnorm.rows"], metric="tflops")
    report = restamp(path, write=True)
    assert not report["passed"] and not report["written"]
    assert report["semantics"]["reads"] == ["graph.flops"]
    assert "--rows-before" in report["problems"][0]


def test_changed_features_are_found_inside_expressions(tmp_path):
    signature = [
        "$graph.nodes[0].flops",
        {"/": ["$graph.flops_by_type.SdpaBackwardAttributes", "$graph.logical_bytes"]},
        "$graph.flops_by_type.SdpaAttributes",
    ]
    report = restamp(_model(tmp_path, signature), write=False)
    assert report["semantics"]["reads"] == [
        "graph.flops_by_type.SdpaBackwardAttributes",
        "graph.logical_bytes",
        "graph.nodes[0].flops",
    ]


def test_identical_features_at_both_revisions_restamp(tmp_path):
    path = _model(tmp_path, ["$graph.flops", "$graph.logical_bytes"], metric="tflops")
    before = _rows(tmp_path, "before", _forward)
    after = _rows(tmp_path, "after", _forward)
    report = restamp(path, rows_before=before, rows_after=after, write=True)
    assert report["passed"] and report["semantics"]["proof"] == "measured-identity"
    identity = report["semantics"]["identity"]
    assert identity["graphs"] == 30 and identity["moved"] == 0
    entry = json.loads(path.read_text(encoding="utf-8"))["trained_against"][
        "x-restamps"
    ][0]
    assert entry["compared"] == ["graph.flops", "graph.logical_bytes"]
    assert entry["identity"]["graphs"] == 30


def test_flattened_rows_are_read_by_column(tmp_path):
    path = _model(tmp_path, ["$graph.flops"])
    rows = [{"benchmark": f"g{i}", "graph.flops": 1e9 * (i + 1)} for i in range(30)]
    before = _write(tmp_path / "before.json", rows)
    after = _write(tmp_path / "after.json", rows)
    assert restamp(path, rows_before=before, rows_after=after, write=False)["passed"]


def test_a_moved_value_refuses(tmp_path):
    path = _model(tmp_path, ["$graph.flops"])
    before = _rows(tmp_path, "before", _forward)
    after = _rows(tmp_path, "after", _moved)
    original = path.read_text(encoding="utf-8")
    report = restamp(path, rows_before=before, rows_after=after, write=True)
    assert not report["passed"] and not report["written"]
    assert report["semantics"]["identity"]["moved"] == 1
    assert "graph.flops of graph g7" in report["problems"][0]
    assert "retrain" in report["problems"][0]
    assert path.read_text(encoding="utf-8") == original


def test_a_feature_published_at_one_revision_only_refuses(tmp_path):
    path = _model(tmp_path, ["$graph.logical_bytes"])
    before = _rows(tmp_path, "before", _forward)
    after = _rows(
        tmp_path,
        "after",
        lambda i: (
            {"graph.flops": _forward(i)["graph.flops"]} if i == 0 else _forward(i)
        ),
    )
    report = restamp(path, rows_before=before, rows_after=after, write=False)
    assert not report["passed"] and report["semantics"]["identity"]["moved"] == 1


def test_too_few_shared_graphs_refuse(tmp_path):
    path = _model(tmp_path, ["$graph.flops"])
    before = _rows(tmp_path, "before", _forward)
    after = _rows(tmp_path, "after", _forward, graphs=29)
    report = restamp(path, rows_before=before, rows_after=after, write=False)
    assert not report["passed"]
    assert report["semantics"]["identity"] == {
        "graphs": 29,
        "unpublished": 0,
        "unmatched": 1,
        "moved": 0,
        "relative_tolerance": 1e-12,
        "min_graphs": 30,
        "revisions": {"before": {"unrecorded": 60}, "after": {"unrecorded": 58}},
    }


def test_rows_disagreeing_within_one_corpus_cannot_be_judged(tmp_path):
    path = _model(tmp_path, ["$graph.flops"])
    rows = [
        {"benchmark": "g0", "features": {"graph.flops": 1.0}},
        {"benchmark": "g0", "features": {"graph.flops": 2.0}},
    ]
    before = _write(tmp_path / "before.json", rows)
    report = restamp(path, rows_before=before, rows_after=before, write=False)
    assert (
        not report["passed"] and "not collected by one build" in report["problems"][0]
    )


# Every feature revision 2 changed (FeatureSemantics.hpp), as a model reads it, and features
# it did not change.
@pytest.mark.parametrize(
    "feature, changed",
    [
        ("graph.flops", True),
        ("graph.nodes[3].flops", True),
        ("graph.flops_by_type.SdpaBackwardAttributes", True),
        ("graph.flops_by_type.ResampleBwdAttributes", True),
        ("graph.logical_bytes", True),
        ("graph.arithmetic_intensity", True),
        ("graph.flops_by_type.SdpaAttributes", False),
        ("graph.nodes[3].x.dims[1]", False),
    ],
)
def test_each_feature_revision_two_changed_needs_proof(tmp_path, feature, changed):
    report = restamp(_model(tmp_path, [f"${feature}"]), write=False)
    assert report["semantics"]["reads"] == ([feature] if changed else [])
    assert report["passed"] is not changed


def test_rows_publishing_features_as_json_text_are_compared(tmp_path):
    # uhd_gen's own collections store the `features` map as JSON text.
    path = _model(tmp_path, ["$graph.flops"])

    def text_rows(name, features):
        rows = [
            {"benchmark": f"g{i}", "features": json.dumps(features(i))}
            for i in range(30)
        ]
        return _write(tmp_path / f"{name}.json", rows)

    before = text_rows("before", _forward)
    assert restamp(
        path, rows_before=before, rows_after=text_rows("same", _forward), write=False
    )["passed"]
    moved = restamp(
        path, rows_before=before, rows_after=text_rows("moved", _moved), write=False
    )
    assert not moved["passed"] and moved["semantics"]["identity"]["moved"] == 1


def test_a_value_empty_on_both_sides_of_a_flattened_corpus_is_equal(tmp_path):
    # An empty CSV cell reads as NaN: absent, like a graph that publishes no such value.
    path = _model(tmp_path, ["$graph.flops", "$graph.logical_bytes"])
    lines = ["benchmark,graph.flops,graph.logical_bytes"] + [
        f"g{i},{1e9 * (i + 1)},{'' if i == 3 else 1e6 * (i + 1)}" for i in range(30)
    ]
    rows = tmp_path / "rows.csv"
    rows.write_text("\n".join(lines) + "\n", encoding="utf-8")
    report = restamp(path, rows_before=rows, rows_after=rows, write=False)
    assert report["passed"] and report["semantics"]["identity"]["graphs"] == 30


@pytest.mark.parametrize(
    "features, problem",
    [
        # Rows that publish nothing the model reads.
        (lambda i: {"rmsnorm.rows": i}, "only 0 graphs"),
        # The read features on one graph only.
        (lambda i: _forward(i) if i == 0 else {"rmsnorm.rows": i}, "only 1 graphs"),
        # One read feature published nowhere.
        (lambda i: {"graph.flops": 1e9 * (i + 1)}, "publishes graph.logical_bytes"),
    ],
    ids=["nothing", "one_graph", "one_feature"],
)
def test_identity_needs_graphs_that_publish_what_the_model_reads(
    tmp_path, features, problem
):
    path = _model(tmp_path, ["$graph.flops", "$graph.logical_bytes"])
    rows = _rows(tmp_path, "rows", features)
    report = restamp(path, rows_before=rows, rows_after=rows, write=True)
    assert not report["passed"] and not report["written"]
    assert any(problem in item for item in report["problems"])


def test_identity_needs_at_least_one_graph(tmp_path):
    path = _model(tmp_path, ["$graph.flops"])
    rows = _rows(tmp_path, "rows", _forward)
    report = restamp(
        path,
        rows_before=rows,
        rows_after=rows,
        thresholds={"min_graphs": 0},
        write=True,
    )
    assert not report["passed"] and "at least 1" in report["problems"][0]


def test_identity_records_the_revision_each_corpus_was_collected_at(tmp_path, caplog):
    # Recorded, not judged: rows claiming the wrong revision are named in a warning.
    path = _model(tmp_path, ["$graph.flops"])

    def collected(name, revision):
        binding = {} if revision is None else {"feature_semantics_revision": revision}
        rows = [
            {
                "benchmark": f"g{i}",
                "binding": json.dumps(binding),
                "features": _forward(i),
            }
            for i in range(30)
        ]
        return _write(tmp_path / f"{name}.json", rows)

    report = restamp(
        path,
        rows_before=collected("before", None),
        rows_after=collected("after", 1),
        write=False,
    )
    assert report["passed"]
    assert report["semantics"]["identity"]["revisions"] == {
        "before": {"unrecorded": 30},
        "after": {"1": 30},
    }
    assert "--rows-after: 30 at revision 1 of 30 row(s)" in caplog.text
    assert "--rows-before" not in caplog.text


def test_a_restamp_takes_the_training_manifest_beside_the_model_along(tmp_path):
    # promote refuses a model whose manifest records other provenance than the model.
    path = _model(tmp_path, ["$rmsnorm.rows"])
    text = path.read_text(encoding="utf-8")
    model = json.loads(text)
    manifest_path = _write(
        tmp_path / "train_manifest.json",
        {
            "uhd_id": model["id"],
            "trained_against": model["trained_against"],
            "uhd_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        },
    )
    report = restamp(path, write=True)
    assert report["passed"] and report["manifest"] == str(manifest_path)
    restamped = path.read_text(encoding="utf-8")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["trained_against"] == json.loads(restamped)["trained_against"]
    assert (
        manifest["uhd_sha256"] == hashlib.sha256(restamped.encode("utf-8")).hexdigest()
    )


def test_a_manifest_of_another_model_is_left_alone(tmp_path):
    path = _model(tmp_path, ["$rmsnorm.rows"])
    manifest = {
        "uhd_id": "00000000-0000-4000-8000-000000000000",
        "trained_against": json.loads(path.read_text(encoding="utf-8"))[
            "trained_against"
        ],
    }
    manifest_path = _write(tmp_path / "train_manifest.json", manifest)
    original = manifest_path.read_text(encoding="utf-8")
    report = restamp(path, write=True)
    assert report["passed"] and report["written"] and report["manifest"] is None
    assert manifest_path.read_text(encoding="utf-8") == original


def test_current_newer_and_unknown_revisions(tmp_path):
    current = restamp(
        _model(tmp_path, ["$graph.flops"], revision=LATEST_REVISION), write=True
    )
    assert current["passed"] and current["already_current"] and not current["written"]

    newer = restamp(
        _model(tmp_path, ["$rmsnorm.rows"], revision=LATEST_REVISION + 1), write=True
    )
    assert not newer["passed"] and "never re-stamped backwards" in newer["problems"][0]

    unknown = restamp(
        _model(tmp_path, ["$rmsnorm.rows"]),
        semantics_to=LATEST_REVISION + 1,
        write=True,
    )
    assert not unknown["passed"]
    assert f"revision(s) [{LATEST_REVISION + 1}]" in unknown["problems"][0]


def test_force_restamps_a_moved_value(tmp_path, evaluator):
    signature = ["$graph.flops"]
    path = _model(
        tmp_path,
        signature,
        features_hash=compute_features_hash(signature, None, evaluator),
    )
    before = _rows(tmp_path, "before", _forward)
    after = _rows(tmp_path, "after", _moved)

    report = restamp(
        path,
        rows_before=before,
        rows_after=after,
        feature_evaluator=evaluator,
        force=True,
        reason="g7 is one MLA graph out of 30",
        write=True,
    )

    assert report["passed"] and report["forced"] and report["written"]
    trained = json.loads(path.read_text(encoding="utf-8"))["trained_against"]
    assert trained["feature_semantics_revision"] == LATEST_REVISION
    [entry] = trained["x-restamps"]
    assert entry["member"] == "feature_semantics_revision"
    assert entry["proof"] == "forced"
    assert entry["reason"] == "g7 is one MLA graph out of 30"
    assert "graph.flops of graph g7" in entry["unproven"][0]
    assert entry["compared"] == ["graph.flops"] and entry["identity"]["moved"] == 1


def test_force_never_stamps_a_model_whose_features_hash_broke(tmp_path, evaluator):
    signature = ["$graph.flops"]
    stale = compute_features_hash(["$graph.logical_bytes"], None, evaluator)
    path = _model(tmp_path, signature, features_hash=stale)
    original = path.read_bytes()

    report = restamp(
        path, feature_evaluator=evaluator, force=True, reason="try", write=True
    )

    assert not report["passed"] and not report["written"]
    [problem] = report["breaks"]
    assert f"not its recorded features_hash {stale}" in problem
    assert path.read_bytes() == original


def test_force_never_stamps_a_model_whose_signature_does_not_resolve(
    tmp_path, evaluator
):
    path = _model(
        tmp_path,
        ["$graph.flops", {"no_such_operation": 1}],
        features_hash="0" * 16,
    )
    original = path.read_bytes()

    report = restamp(
        path,
        rows_before=_rows(tmp_path, "before", _forward),
        rows_after=_rows(tmp_path, "after", _moved),
        feature_evaluator=evaluator,
        force=True,
        reason="try",
        write=True,
    )

    assert not report["passed"] and not report["written"]
    assert any("does not resolve under this build" in b for b in report["breaks"])
    assert path.read_bytes() == original


def test_force_never_stamps_a_revision_the_build_does_not_compute(
    tmp_path, evaluator, evaluator_reporting
):
    # An undescribed step is forceable only when the build is at that revision.
    signature = ["$rmsnorm.rows"]
    path = _model(
        tmp_path,
        signature,
        revision=LATEST_REVISION,
        features_hash=compute_features_hash(signature, None, evaluator),
    )
    original = path.read_bytes()

    report = restamp(
        path,
        semantics_to=LATEST_REVISION + 1,
        feature_evaluator=evaluator_reporting(LATEST_REVISION),
        force=True,
        reason="try",
        write=True,
    )

    assert not report["passed"] and not report["written"]
    [problem] = report["breaks"]
    assert f"revision {LATEST_REVISION + 1}" in problem
    assert f"computes revision {LATEST_REVISION}" in problem
    assert path.read_bytes() == original


def test_identity_rows_may_name_graphs_by_graph_key(tmp_path):
    path = _model(tmp_path, ["$graph.flops"])
    rows = [{"graph_key": f"g{i}", "features": _forward(i)} for i in range(30)]
    corpus = _write(tmp_path / "rows.json", rows)

    report = restamp(path, rows_before=corpus, rows_after=corpus, write=True)

    assert report["passed"] and report["written"]
    assert report["semantics"]["proof"] == "measured-identity"


def test_the_command_writes_its_report_and_exit_code(tmp_path, capsys):
    # The CLI imports the trainers, which need flatbuffers; the rest of this file does not.
    pytest.importorskip("flatbuffers")
    from uhd_gen.__main__ import main

    path = _model(tmp_path, ["$graph.flops"])
    before = _rows(tmp_path, "before", _forward)
    report_path = tmp_path / "out" / "report.json"
    assert (
        main(
            [
                "restamp",
                str(path),
                "--rows-before",
                str(before),
                "--rows-after",
                str(before),
                "--report",
                str(report_path),
            ]
        )
        == 0
    )
    assert "would be re-stamped (no --write)" in capsys.readouterr().out
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["schema"] == "uhd_gen.restamp_report/3" and report["passed"]

    assert main(["restamp", str(path), "--write"]) == 1
    assert "REFUSED" in capsys.readouterr().out
