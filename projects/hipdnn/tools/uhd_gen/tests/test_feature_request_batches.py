# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Rows beyond the evaluator's request bound go over in batches, in order, one answer."""
import json

import pytest

from uhd_gen import features


def _fake_evaluator(requests, digest="sha256:abc"):
    def run(request, executable=None):
        requests.append(request)
        size = len(json.dumps(request).encode())
        assert size <= features.MAX_REQUEST_BYTES
        return {
            "features_hash": digest,
            "feature_semantics_revision": 2,
            "values": [[float(row["x"])] for row in request["rows"]],
        }

    return run


def test_rows_are_split_and_reassembled_in_order(monkeypatch):
    requests = []
    monkeypatch.setattr(features, "run_evaluator", _fake_evaluator(requests))
    monkeypatch.setattr(features, "MAX_REQUEST_BYTES", 4096)
    rows = [{"x": i, "pad": "p" * 40} for i in range(500)]
    digest, values, revision = features._run_feature_evaluator(["$x"], None, rows, None)
    assert len(requests) > 1
    assert values == [[float(i)] for i in range(500)]
    assert (digest, revision) == ("sha256:abc", 2)


def test_empty_rows_still_ask_once(monkeypatch):
    requests = []
    monkeypatch.setattr(features, "run_evaluator", _fake_evaluator(requests))
    assert features._run_feature_evaluator([], None, [], None) == ("sha256:abc", [], 2)
    assert len(requests) == 1


def test_batches_must_agree_on_digest(monkeypatch):
    digests = iter(["sha256:a", "sha256:b"] * 100)

    def run(request, executable=None):
        return {
            "features_hash": next(digests),
            "values": [[0.0] for _ in request["rows"]],
        }

    monkeypatch.setattr(features, "run_evaluator", run)
    monkeypatch.setattr(features, "MAX_REQUEST_BYTES", 2048)
    with pytest.raises(ValueError, match="disagree"):
        features._run_feature_evaluator(["$x"], None, [{"x": i} for i in range(300)], None)
