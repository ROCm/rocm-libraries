# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""``combine()`` of the dense QK-lookahead benchmark refuses runs that are not
independent (a repeated seed) or not measured the same way (a differing method,
or a provenance with no method or seed). Provenance files only: nothing
allocates, compiles or launches."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest

_BENCH = (
    Path(__file__).resolve().parents[1]
    / "benchmarks/gfx942/attention/prefill/bench_dense_qkla_vs_aiter.py"
)


@pytest.fixture(scope="module")
def bench():
    spec = importlib.util.spec_from_file_location("_bench_dense_qkla_combine", _BENCH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_METHOD = {"warmup": 10, "iters": 20}


def _run(tmp_path, name, *, method="default", seed=None):
    """A run directory with the smallest provenance ``combine`` accepts: a clean
    checkout at one HEAD with one source hash. ``method`` is the method dict
    without its seed (``None``: no method at all); ``seed`` is added when given."""
    d = tmp_path / name
    d.mkdir()
    prov = {
        "git": {"head_sha": "a" * 40, "working_tree_dirty": False},
        "source_sha256": {"kernel.py": "b" * 64},
        "dirty_checkout_allowed": False,
    }
    if method is not None:
        prov["method"] = dict(_METHOD if method == "default" else method)
        if seed is not None:
            prov["method"]["seed"] = seed
    (d / "provenance.json").write_text(json.dumps(prov))
    (d / "ratios.csv").write_text(
        "shape,baseline,candidate,speedup\n" f"s,base,cand,{1.0 + (seed or 0) / 100}\n"
    )
    return d


def _refusal(text):
    return f"^{re.escape(text)}$"


def test_combine_refuses_a_run_without_method_or_seed(bench, tmp_path):
    no_method = _run(tmp_path, "no_method", method=None)
    with pytest.raises(
        SystemExit,
        match=_refusal(
            f"refusing to combine {no_method}: provenance.json lacks method or "
            "method.seed"
        ),
    ):
        bench.combine([no_method])
    no_seed = _run(tmp_path, "no_seed")
    with pytest.raises(
        SystemExit,
        match=_refusal(
            f"refusing to combine {no_seed}: provenance.json lacks method or "
            "method.seed"
        ),
    ):
        bench.combine([no_seed])


def test_combine_refuses_a_repeated_seed(bench, tmp_path):
    first = _run(tmp_path, "first", seed=7)
    second = _run(tmp_path, "second", seed=7)
    with pytest.raises(
        SystemExit,
        match=_refusal(f"refusing to combine duplicate seed 7: {first} vs {second}"),
    ):
        bench.combine([first, second])


def test_combine_refuses_runs_with_a_differing_method(bench, tmp_path):
    first = _run(tmp_path, "first", seed=1)
    second = _run(tmp_path, "second", method={"warmup": 10, "iters": 99}, seed=2)
    with pytest.raises(
        SystemExit,
        match=_refusal(
            f"refusing to combine runs with differing method ({first} vs {second}): "
            "iters"
        ),
    ):
        bench.combine([first, second])


def test_combine_admits_distinct_seeds_with_the_same_method(bench, tmp_path, capsys):
    first = _run(tmp_path, "first", seed=1)
    second = _run(tmp_path, "second", seed=2)
    assert bench.combine([first, second]) == 0
    assert "n=2" in capsys.readouterr().out
