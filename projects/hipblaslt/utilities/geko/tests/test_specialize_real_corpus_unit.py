# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Real model-trace excerpts keep every call identity, observation and weight.

Each fixture in test_data/specialize_calls/real_corpus holds the first three
mask-128 records of a bf16 vLLM run (Llama-3.1-8B, Qwen2.5-72B, Qwen3-32B, with
the AITER GEMM path on or off); expected.json holds their call identities,
observations and counts from an independent mask-128 parser.
Break: omit an identity field, lose observation weights, or merge distinct calls.
"""
import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest

from geko.specialize.calls import UNKNOWN, load_calls

DATA = Path(__file__).parent / "test_data/specialize_calls/real_corpus"
EXPECTED = json.loads((DATA / "expected.json").read_text())


def table_counts(table):
    return Counter({tuple(sorted((k, v) for k, v in identity.items() if v is not UNKNOWN)): entry.call_count
                    for identity, entry in table.items()})


@pytest.mark.parametrize("fixture", sorted(EXPECTED), ids=lambda name: name[:-5])
def test_real_excerpts_preserve_complete_call_identities_observations_and_counts(fixture):
    trace = DATA / fixture
    records = EXPECTED[fixture]
    digest = hashlib.sha256(trace.read_bytes()).hexdigest()
    expected = {tuple(sorted(record["identity"].items())): record["call_count"] for record in records}
    table = load_calls(trace)
    assert table_counts(table) == expected, "real excerpt call identity or weight changed"
    for record in records:
        key = tuple(sorted(record["identity"].items()))
        entry = next(entry for identity, entry in table.items()
                     if tuple(sorted((k, v) for k, v in identity.items() if v is not UNKNOWN)) == key)
        assert entry.observations == {tuple(record["observation"]): record["call_count"]}
        assert entry.sources == {(str(trace), digest): record["call_count"]}
