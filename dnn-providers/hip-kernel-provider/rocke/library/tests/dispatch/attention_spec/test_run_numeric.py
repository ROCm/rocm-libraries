# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""``run()`` on a GPU: every example spec launches and matches the reference.

Each example runs twice:

- at its own (production) size: the launch completes and every output is
  finite;
- shrunk (batch <= 2, sequences <= 384, same mask, features, page size and
  ``Sq = 1`` decode) with ``check=True``: every output is within tolerance of
  the float64 reference (``rocke.numeric.sdpa_reference``). Full-size float64
  references would take minutes per spec on the host.

A direction the device's dispatcher declines, or that ``run`` cannot launch
yet, is skipped with the reason (``-rs`` lists them), so the file runs on any
arch. Enrolled in ``rocke_library_gpu_pytest`` (``tests/ctest_lists.cmake``).
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from dispatch.attention_spec import load_spec, load_spec_list
from dispatch.attention_spec.explain import explain
from dispatch.attention_spec.spec import SeqLen, Varlen
from dispatch.attention_spec.target import detected_arch

_ARCH = detected_arch()

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(_ARCH is None, reason="needs a HIP device"),
]

EXAMPLES = (
    Path(__file__).resolve().parents[3] / "dispatch" / "attention_spec" / "examples"
)

_MAX_SEQ = 384
_MAX_BATCH = 2
_MAX_VARLEN_SEQS = 3


def _examples():
    out = []
    for path in sorted(EXAMPLES.glob("*.json")):
        if path.name.startswith("spec_list"):
            out += [(f"{path.stem}:{s.id}", s) for s in load_spec_list(path).specs]
        else:
            out.append((path.stem, load_spec(path)))
    return out


CASES = _examples()


def _shrunk(spec):
    """``spec`` at a size a float64 reference checks in seconds."""
    if spec.varlen is not None:
        q = tuple(min(n, _MAX_SEQ) for n in spec.varlen.seq_lens_q)[:_MAX_VARLEN_SEQS]
        kv = spec.varlen.seq_lens_kv
        kv = None if kv is None else tuple(min(n, _MAX_SEQ) for n in kv)[: len(q)]
        return dataclasses.replace(spec, varlen=Varlen(seq_lens_q=q, seq_lens_kv=kv))
    seq = spec.seq_len
    sq = 1 if seq.q == 1 else min(seq.q, _MAX_SEQ)
    skv = sq if seq.q == seq.kv else min(int(seq.kv), _MAX_SEQ)
    mask = spec.mask
    if mask.left is not None and mask.left >= skv:
        mask = dataclasses.replace(mask, left=max(1, skv // 4))
    return dataclasses.replace(
        spec,
        batch=min(spec.batch, _MAX_BATCH),
        seq_len=SeqLen(q=sq, kv=skv),
        mask=mask,
    )


def _run_or_skip(spec, **kw):
    from dispatch.attention_spec.run import run

    for direction, info in explain(spec, arch=_ARCH).items():
        if not info["supported"]:
            pytest.skip(f"{direction} declined on {_ARCH}: {info['reason'][:200]}")
    try:
        return run(spec, **kw)
    except NotImplementedError as exc:
        pytest.skip(f"run() cannot launch it yet: {exc}")


_OUTPUTS = {"fwd": ("out", "lse"), "bwd": ("dq", "dk", "dv")}


@pytest.mark.parametrize("name, spec", CASES, ids=[n for n, _ in CASES])
class TestExamples:
    def test_full_size_launches_and_is_finite(self, name, spec):
        for direction, res in _run_or_skip(spec).items():
            for out in _OUTPUTS[direction]:
                values = res.outputs.get(out)
                if values is None:
                    continue
                if out == "lse":  # an empty row's LSE is -inf by contract
                    values = values[np.isfinite(values) | np.isnan(values)]
                assert np.isfinite(values).all(), f"{name} [{direction}] {out}"

    def test_shrunk_matches_the_reference(self, name, spec):
        for direction, res in _run_or_skip(_shrunk(spec), check=True).items():
            assert res.passed, (
                f"{name} [{direction}] {res.candidate}: max_abs {dict(res.max_abs)} "
                f"> {res.tolerance}"
            )


def test_a_training_step_feeds_forward_into_backward():
    """A spec with both blocks runs backward on the forward's own O and LSE."""
    name, spec = next((n, s) for n, s in CASES if set(s.directions) == {"fwd", "bwd"})
    results = _run_or_skip(_shrunk(spec), check=True)
    assert np.array_equal(results["bwd"].outputs["lse"], results["fwd"].outputs["lse"])
    assert results["fwd"].passed and results["bwd"].passed, name


def test_caller_inputs_are_used():
    """Given ``q`` / ``k`` / ``v`` are what the kernel reads (rounded to bf16)."""
    from dispatch.attention_spec.run import logical_shapes

    spec = load_spec(
        {
            "schema_version": 1, "dtype": "bf16", "batch": 1,
            "heads": {"q": 8, "kv": 2}, "seq_len": {"q": 128}, "head_dim": 128,
            "mask": "causal", "fwd": {},
        }
    )  # fmt: skip
    shapes = logical_shapes(spec)
    rng = np.random.default_rng(3)
    tensors = {n: rng.standard_normal(shapes.shape(n)) for n in ("q", "k", "v")}
    results = _run_or_skip(spec, tensors=tensors, check=True)
    assert np.allclose(results["fwd"].outputs["q"], tensors["q"], atol=2e-2)
    assert results["fwd"].passed
