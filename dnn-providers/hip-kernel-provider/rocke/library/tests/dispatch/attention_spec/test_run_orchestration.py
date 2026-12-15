# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""``run()`` without a GPU: its refusals, the order it runs directions in, the
``check`` gate on wrong outputs, ``_time`` and the CLI's ``run`` exit codes.

The launches (``_run_fwd`` / ``_run_bwd``) and the timer are stubbed; what is
checked is everything around them. ``test_run_numeric.py`` launches for real.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from dispatch.attention_spec import cli, load_spec
from dispatch.attention_spec import run as R
from dispatch.attention_spec.spec import SpecError

ARCH = "gfx950"


def _spec(**over):
    body = {
        "schema_version": 1,
        "dtype": "bf16",
        "batch": 1,
        "heads": {"q": 2},
        "seq_len": {"q": 16},
        "head_dim": 64,
        "mask": "causal",
        "fwd": {},
        "target": {"arch": ARCH},
    }
    body.update(over)
    return load_spec(body)


@pytest.fixture
def on_device(monkeypatch):
    """The local device is ``ARCH``."""
    monkeypatch.setattr(R, "detected_arch", lambda: ARCH)


def _direction_run(direction="fwd", outputs=None, **over):
    fields = {
        "direction": direction,
        "candidate": "stub",
        "algorithm": "stub",
        "path": "2d",
        "kernels": ("stub",),
        "us": None,
        "max_abs": {},
        "tolerance": {},
        "passed": None,
        "outputs": outputs or {},
    }
    fields.update(over)
    return R.DirectionRun(**fields)


def _inputs(spec, seed=0, **given):
    shapes = R.logical_shapes(spec)
    names = {"q": spec.dtype, "k": spec.dtype, "v": spec.dtype}
    if spec.sinks:
        names["sinks"] = spec.dtype
    return shapes, R._inputs(spec, shapes, given, names, seed=seed)


def _reference_run(spec, logical, *, band_spec=None, sinks=True):
    """A forward run whose outputs are the reference's, for ``band_spec``'s mask
    (default: the spec's) and with or without the sinks."""
    shapes = R.logical_shapes(spec)
    seen = dict(logical)
    if not sinks:
        seen.pop("sinks", None)
    scale = 1.0 / np.sqrt(spec.head_dim.qk)
    o, lse = R._reference_fwd(band_spec or spec, shapes, seen, scale)
    outputs = dict(logical, out=shapes.from_tokens(o.astype(np.float32), "out"))
    if spec.fwd is not None and spec.fwd.lse:
        outputs["lse"] = shapes.lse_from_tokens(lse.astype(np.float32))
    return shapes, scale, _direction_run(outputs=outputs)


class TestRefusals:
    def test_another_arch_than_the_device_is_refused(self, monkeypatch):
        monkeypatch.setattr(R, "detected_arch", lambda: "gfx942")
        with pytest.raises(SpecError, match=r"local device \(gfx942\)"):
            R.run(_spec())

    def test_the_arch_argument_is_checked_too(self, on_device):
        with pytest.raises(SpecError, match="target.arch"):
            R.run(_spec(), arch="gfx942")

    def test_no_device_is_refused(self, monkeypatch):
        monkeypatch.setattr(R, "detected_arch", lambda: None)
        with pytest.raises(SpecError, match="found none"):
            R.run(_spec())

    def test_a_direction_the_spec_lacks_is_refused(self, on_device):
        with pytest.raises(SpecError, match="no such block"):
            R.run(_spec(), arch=ARCH, num_cus=256, directions=["bwd"])

    def test_a_declined_direction_raises_its_reason(self, on_device):
        with pytest.raises(SpecError, match="dropout"):
            R.run(_spec(dropout={"p": 0.1}))

    @pytest.mark.parametrize(
        "tensors, match",
        [
            ({"Q": np.zeros(1)}, "'Q'"),
            ({"sinks": np.zeros(2)}, "'sinks'"),
            ({"do": np.zeros(1)}, "'do'"),
            ({"q": None}, "None"),
        ],
        ids=["typo", "sinks_without_sinks", "bwd_input_on_fwd", "none"],
    )
    def test_a_tensor_the_run_does_not_read_is_refused(self, on_device, tensors, match):
        with pytest.raises(ValueError, match=match):
            R.run(_spec(), tensors)

    def test_backward_inputs_are_taken_on_a_backward_run(self):
        spec = _spec(fwd=None, bwd={})
        given = R._given_tensors(spec, {"bwd"}, {"do": 1, "out": 2, "lse": 3})
        assert set(given) == {"do", "out", "lse"}


class TestOrchestration:
    def _stub(self, monkeypatch, fwd_run=None):
        calls = []

        def run_fwd(tailored, shapes, given, **kw):
            calls.append(("fwd", kw["seed"]))
            if fwd_run is not None:
                return fwd_run
            return _direction_run(outputs={"marker": np.zeros(1)})

        def run_bwd(tailored, shapes, given, fwd, **kw):
            calls.append(("bwd", fwd))
            return _direction_run("bwd")

        monkeypatch.setattr(R, "_run_fwd", run_fwd)
        monkeypatch.setattr(R, "_run_bwd", run_bwd)
        return calls

    def test_forward_feeds_backward(self, monkeypatch, on_device):
        calls = self._stub(monkeypatch)
        results = R.run(_spec(bwd={}), seed=7)
        assert list(results) == ["fwd", "bwd"]
        assert calls[0] == ("fwd", 7)
        assert calls[1] == ("bwd", results["fwd"])

    def test_directions_picks_the_blocks_to_run(self, monkeypatch, on_device):
        calls = self._stub(monkeypatch)
        assert list(R.run(_spec(bwd={}), directions=["bwd"])) == ["bwd"]
        assert calls == [("bwd", None)]

    def test_the_seed_defaults_to_the_spec_inputs_seed(self, monkeypatch, on_device):
        calls = self._stub(monkeypatch)
        R.run(_spec(inputs={"seed": 11}))
        assert calls == [("fwd", 11)]

    def test_check_grades_the_returned_outputs(self, monkeypatch, on_device):
        spec = _spec()
        _shapes, logical = _inputs(spec)
        _s, _scale, good = _reference_run(spec, logical)
        self._stub(monkeypatch, fwd_run=good)
        assert R.run(spec, check=True)["fwd"].passed is True
        bad = dataclasses.replace(
            good, outputs=dict(good.outputs, out=good.outputs["out"] + 0.5)
        )
        self._stub(monkeypatch, fwd_run=bad)
        res = R.run(spec, check=True)["fwd"]
        assert res.passed is False
        assert res.max_abs["out"] > res.tolerance["out"]


class TestCheckCatchesWrongOutputs:
    """Each mutant of a correct output fails ``check``; the correct one passes."""

    def _check(self, spec, run, scale):
        return R._check_fwd(spec, R.logical_shapes(spec), run, scale)

    def test_the_reference_itself_passes(self):
        spec = _spec(fwd={"lse": True})
        _shapes, logical = _inputs(spec)
        shapes, scale, run = _reference_run(spec, logical)
        assert self._check(spec, run, scale).passed

    @pytest.mark.parametrize("mutant", ["zeros", "v_mean"])
    def test_an_uninformative_decode_output_fails(self, mutant):
        # Long-KV decode: the output is a small average, under any fixed
        # absolute tolerance of the old gate.
        spec = _spec(batch=2, heads={"q": 4, "kv": 1}, seq_len={"q": 1, "kv": 4096})
        _shapes, logical = _inputs(spec)
        shapes, scale, run = _reference_run(spec, logical)
        out = run.outputs["out"]
        if mutant == "zeros":
            wrong = np.zeros_like(out)
        else:
            mean = logical["v"].mean(axis=1, keepdims=True)  # [B, 1, Hkv, D]
            wrong = np.broadcast_to(mean, out.shape).copy()
        run = dataclasses.replace(run, outputs=dict(run.outputs, out=wrong))
        assert not self._check(spec, run, scale).passed

    def test_ignoring_the_sinks_fails(self):
        spec = _spec(seq_len={"q": 8}, sinks=True)
        _shapes, logical = _inputs(spec, sinks=np.full(2, 2.0))
        _s, scale, run = _reference_run(spec, logical, sinks=False)
        assert not self._check(spec, run, scale).passed

    def test_a_window_off_by_one_fails(self):
        spec = _spec(mask={"type": "sliding_window", "left": 4})
        wider = _spec(mask={"type": "sliding_window", "left": 5})
        _shapes, logical = _inputs(spec)
        _s, scale, run = _reference_run(spec, logical, band_spec=wider)
        assert not self._check(spec, run, scale).passed

    @pytest.mark.parametrize("value", [np.nan, np.inf, 0.0])
    def test_a_wrong_empty_row_lse_fails(self, value):
        # Bottom-right causal with Sq > Skv: the first rows see no key, so their
        # LSE is -inf.
        spec = _spec(seq_len={"q": 8, "kv": 4}, fwd={"lse": True})
        _shapes, logical = _inputs(spec)
        _s, scale, run = _reference_run(spec, logical)
        lse = run.outputs["lse"].copy()
        assert np.isneginf(lse[0, 0, 0])
        lse[0, 0, 0] = value
        run = dataclasses.replace(run, outputs=dict(run.outputs, lse=lse))
        checked = self._check(spec, run, scale)
        assert not checked.passed
        assert checked.max_abs["lse"] == float("inf")


class TestTime:
    def _time(self, monkeypatch, ms, **kw):
        import rocke.runtime

        values = iter(ms)
        monkeypatch.setattr(
            rocke.runtime, "time_launches", lambda launch, **_kw: next(values)
        )
        return R._time(lambda: None, **kw)

    def test_the_first_batch_is_dropped_and_the_median_kept(self, monkeypatch):
        us, samples = self._time(
            monkeypatch, [10.0, 1.0, 3.0, 2.0], iters=5, warmup=1, batches=4
        )
        assert samples == (10000.0, 1000.0, 3000.0, 2000.0)
        assert us == 2000.0

    def test_an_even_count_averages_the_middle_two(self, monkeypatch):
        us, _ = self._time(monkeypatch, [9.0, 1.0, 3.0], iters=5, warmup=1, batches=3)
        assert us == 2000.0

    def test_one_batch_is_kept(self, monkeypatch):
        us, samples = self._time(monkeypatch, [4.0], iters=5, warmup=1, batches=1)
        assert (us, samples) == (4000.0, (4000.0,))

    def test_no_iterations_is_not_timed(self):
        assert R._time(lambda: None, iters=0, warmup=3, batches=2) == (None, ())


class TestCliRun:
    @pytest.fixture
    def spec_file(self, tmp_path):
        path = tmp_path / "fwd.json"
        path.write_text(
            '{"schema_version": 1, "dtype": "bf16", "batch": 1, "heads": {"q": 2},'
            ' "seq_len": {"q": 16}, "head_dim": 64, "fwd": {}}'
        )
        return str(path)

    def _stub(self, monkeypatch, outcome):
        def run(spec, **kw):
            if isinstance(outcome, Exception):
                raise outcome
            return {"fwd": outcome}

        monkeypatch.setattr(R, "run", run)

    @pytest.mark.parametrize(
        "outcome, code",
        [
            (_direction_run(passed=True, max_abs={"out": 0.0},
                            tolerance={"out": 1.0}), cli.EXIT_OK),
            (_direction_run(passed=False, max_abs={"out": 2.0},
                            tolerance={"out": 1.0}), cli.EXIT_FAILED),
            (R.NotRunnable("alibi: not yet"), cli.EXIT_FAILED),
            (SpecError("fwd", "declined"), cli.EXIT_FAILED),
        ],
        ids=["passed", "failed_check", "not_runnable", "declined"],
    )  # fmt: skip
    def test_exit_codes(self, monkeypatch, capsys, spec_file, outcome, code):
        self._stub(monkeypatch, outcome)
        assert cli.main(["run", spec_file, "--check"]) == code

    def test_a_failed_check_names_each_output_and_bound(
        self, monkeypatch, capsys, spec_file
    ):
        res = _direction_run(passed=False, max_abs={"out": 2.0}, tolerance={"out": 1.0})
        self._stub(monkeypatch, res)
        cli.main(["run", spec_file, "--check"])
        assert "out max_abs=2 (tol 1) FAIL" in capsys.readouterr().out

    def test_the_scalar_fallback_is_shown(self, monkeypatch, capsys, spec_file):
        self._stub(monkeypatch, _direction_run(path="scalar", fallback=True))
        cli.main(["run", spec_file])
        assert "path=scalar (fallback)" in capsys.readouterr().out

    def test_a_direction_the_spec_lacks_fails(self, monkeypatch, capsys, spec_file):
        self._stub(monkeypatch, AssertionError("run() must not be called"))
        assert cli.main(["run", spec_file, "--direction", "bwd", "--check"]) == (
            cli.EXIT_FAILED
        )
        assert "no bwd block" in capsys.readouterr().out
