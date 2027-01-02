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
    return shapes, R._inputs(shapes, given, names, seed=seed)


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


def _reference_bwd_run(spec, seed=0):
    """A backward run whose gradients are the reference's, on the reference
    forward's O and LSE."""
    from rocke.numeric.sdpa_reference import sdpa_reference_bwd

    shapes = R.logical_shapes(spec)
    names = dict.fromkeys(("q", "k", "v", "do"), spec.dtype)
    logical = R._inputs(shapes, {}, names, seed=seed)
    scale = 1.0 / np.sqrt(spec.head_dim.qk)
    o, lse = R._reference_fwd(spec, shapes, logical, scale)
    logical["out"] = shapes.from_tokens(o.astype(np.float32), "out")
    logical["lse"] = shapes.lse_from_tokens(lse.astype(np.float32))
    ref = sdpa_reference_bwd(
        *(shapes.tokens(logical[n], n) for n in ("q", "k", "v", "out", "do")),
        shapes.lse_tokens(logical["lse"]),
        scale=scale, q_offsets=shapes.cu_q, kv_offsets=shapes.cu_kv,
        **R.reference_band(spec),
    )  # fmt: skip
    grads = {
        n: shapes.from_tokens(getattr(ref, n).astype(np.float32), n)
        for n in ("dq", "dk", "dv")
    }
    return shapes, scale, _direction_run("bwd", outputs=dict(logical, **grads))


class TestRefusals:
    @pytest.mark.parametrize(
        "counts",
        [
            {"iters": -1}, {"warmup": -1}, {"batches": 0}, {"iters": 1.5},
            {"iters": True}, {"batches": True}, {"seed": 1.9}, {"seed": -1},
            {"seed": False},
        ],
        ids=["iters", "warmup", "batches", "not_an_int", "bool_iters",
             "bool_batches", "float_seed", "negative_seed", "bool_seed"],
    )  # fmt: skip
    def test_bad_counts_are_refused(self, on_device, counts):
        name = next(iter(counts))
        with pytest.raises(ValueError, match=name):
            R.run(_spec(), **counts)

    def test_nothing_launches_when_a_later_direction_cannot_run(
        self, monkeypatch, on_device
    ):
        """fwd + bwd where the backward cannot launch: it is refused before the
        forward launches, not after."""
        calls = []
        monkeypatch.setattr(R, "_run_fwd", lambda *a, **kw: calls.append("fwd"))
        monkeypatch.setattr(R, "_run_bwd", lambda *a, **kw: calls.append("bwd"))

        def refuse(tailored):
            raise R.NotRunnable("bwd: no builder")

        monkeypatch.setattr(R, "_bwd_runnable", refuse)
        spec = _spec(
            bwd={}, kv_cache={"paged": True}, target={"arch": ARCH, "num_cus": 256}
        )
        with pytest.raises(R.NotRunnable, match="no builder"):
            R.run(spec)
        assert calls == []

    def test_a_forward_without_a_builder_is_refused_before_launch(
        self, monkeypatch, on_device
    ):
        calls = []
        monkeypatch.setattr(R, "_run_fwd", lambda *a, **kw: calls.append("fwd"))

        def no_builder(result, arch):
            raise R.NotRunnable("run(): no tensor builder")

        monkeypatch.setattr(R, "_fwd_abi", no_builder)
        with pytest.raises(R.NotRunnable, match="no tensor builder"):
            R.run(_spec())
        assert calls == []

    def test_a_varlen_spec_on_a_non_varlen_dense_kernel_is_refused(
        self, monkeypatch, on_device
    ):
        """The dense candidates admit a ragged request but build a non-varlen
        kernel spec; ``run`` refuses that selection before any launch."""
        calls = []
        monkeypatch.setattr(R, "_run_fwd", lambda *a, **kw: calls.append("fwd"))
        spec = _spec(
            batch=None, seq_len=None, mask="none",
            varlen={"seq_lens_q": [128, 256], "seq_lens_kv": [128, 256]},
            expert={"algorithm": "attention_dense_grid",
                    "spec_id": "gfx950_dense_grid"},
            target={"arch": ARCH, "num_cus": 256},
        )  # fmt: skip
        with pytest.raises(R.NotRunnable, match="non-varlen dense kernel"):
            R.run(spec)
        assert calls == []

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

    @pytest.mark.parametrize(
        "directions, match",
        [([], "at least one block"), ("fwd", "not a string")],
        ids=["empty", "bare_string"],
    )
    def test_directions_must_name_blocks(self, on_device, directions, match):
        with pytest.raises(SpecError, match=match):
            R.run(_spec(), directions=directions)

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

    @pytest.mark.parametrize(
        "extra",
        [
            {"bias": {}},
            {
                "expert": {
                    "algorithm": "attention_dense_grid",
                    "spec_id": "gfx950_dense_grid",
                    "tuning_id": "auto",
                }
            },
        ],
        ids=["unsupported_backward_bias", "forward_only_pin"],
    )
    def test_forward_only_keeps_training_lse_without_checking_backward(
        self, monkeypatch, on_device, extra
    ):
        spec = _spec(bwd={}, seq_len={"q": 128}, **extra)
        seen = {}

        def forward(tailored, shapes, given, *, selection, **kw):
            seen["request"] = tailored.request
            logical = R.baseline_inputs(spec, "fwd", arch=ARCH).arrays
            bufs = R.fwd_buffers(selection[1], spec, shapes, tailored.request, logical)
            seen["buffers"] = bufs
            return _direction_run()

        def backward(*args, **kwargs):
            pytest.fail("unselected backward launched")

        monkeypatch.setattr(R, "_run_fwd", forward)
        monkeypatch.setattr(R, "_run_bwd", backward)
        assert set(R.run(spec, directions=["fwd"])) == {"fwd"}
        assert seen["request"].emit_lse
        assert "lse" in seen["buffers"]
        if "bias" in extra:
            assert "attn_bias" in seen["buffers"]
        else:
            assert seen["request"].spec_id == "gfx950_dense_grid"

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

    @pytest.mark.parametrize("offset", [0.1, -0.1])
    def test_a_finite_lse_offset_fails(self, offset):
        # LSE takes its own log-domain bound, not the gradient-calibrated one.
        spec = _spec(batch=2, seq_len={"q": 64, "kv": 512}, mask="none",
                     fwd={"lse": True})  # fmt: skip
        _shapes, logical = _inputs(spec)
        _s, scale, run = _reference_run(spec, logical)
        lse = run.outputs["lse"] + offset
        run = dataclasses.replace(run, outputs=dict(run.outputs, lse=lse))
        checked = self._check(spec, run, scale)
        assert not checked.passed
        assert checked.max_abs["out"] <= checked.tolerance["out"]
        assert checked.max_abs["lse"] > checked.tolerance["lse"]

    @pytest.mark.parametrize("kv", [4096, 131072])
    def test_an_all_zero_fp8_decode_output_fails_the_check(self, kv):
        # Long-context decode is the main FP8 K / V workload. The forward bound
        # has no KV growth, so a zero output fails whenever max|ref| > 2 * atol,
        # which holds for these references (built at each length).
        spec = _spec(batch=1, heads={"q": 2, "kv": 1}, seq_len={"q": 1, "kv": kv},
                     kv_cache={"paged": True}, fp8={"kv": True})  # fmt: skip
        _shapes, logical = _inputs(spec)
        _s, scale, run = _reference_run(spec, logical)
        zero = np.zeros_like(run.outputs["out"])
        run = dataclasses.replace(run, outputs=dict(run.outputs, out=zero))
        assert not self._check(spec, run, scale).passed

    def test_a_nonzero_fully_masked_row_fails(self):
        # Bottom-right causal with Sq > Skv: rows 0..3 see no key, O is 0.
        spec = _spec(seq_len={"q": 8, "kv": 4})
        _shapes, logical = _inputs(spec)
        _s, scale, run = _reference_run(spec, logical)
        out = run.outputs["out"].copy()
        out[0, 0] = 5e-3
        run = dataclasses.replace(run, outputs=dict(run.outputs, out=out))
        checked = self._check(spec, run, scale)
        assert checked.max_abs["out"] <= checked.tolerance["out"]
        assert not checked.passed
        assert any("fully masked" in p for p in checked.problems)

    def test_the_reference_gradients_pass(self):
        spec = _spec(fwd=None, bwd={}, heads={"q": 2}, seq_len={"q": 64})
        shapes, scale, run = _reference_bwd_run(spec)
        checked = R._check_bwd(spec, shapes, run, scale)
        assert checked.passed, checked.problems

    def test_a_zeroed_key_row_fails_the_row_check(self):
        """A dk row zeroed (a dropped key) passes the tensor-wide bound when
        the row is small next to the tensor's largest, but not its row bound."""
        spec = _spec(fwd=None, bwd={}, heads={"q": 2}, seq_len={"q": 64})
        shapes, scale, run = _reference_bwd_run(spec)
        dk = run.outputs["dk"]  # [B, S, H, D]
        atol, rtol = R.default_tolerance(spec)
        row_max = np.abs(dk).max(axis=-1)
        small = (row_max > 2 * atol) & (row_max < atol + rtol * np.abs(dk).max())
        assert small.any()
        b, t, h = np.argwhere(small)[0]
        wrong = dk.copy()
        wrong[b, t, h] = 0.0
        run = dataclasses.replace(run, outputs=dict(run.outputs, dk=wrong))
        checked = R._check_bwd(spec, shapes, run, scale)
        assert checked.max_abs["dk"] <= checked.tolerance["dk"]
        assert not checked.passed
        assert any(p.startswith("dk: 1 of") for p in checked.problems)

    @pytest.mark.parametrize("kv", [512, 32768])
    def test_half_a_nat_on_the_lse_fails(self, kv):
        spec = _spec(batch=1, heads={"q": 2}, seq_len={"q": 4, "kv": kv},
                     mask="none", fwd={"lse": True})  # fmt: skip
        _shapes, logical = _inputs(spec)
        _s, scale, run = _reference_run(spec, logical)
        lse = run.outputs["lse"] + 0.5
        run = dataclasses.replace(run, outputs=dict(run.outputs, lse=lse))
        checked = self._check(spec, run, scale)
        assert not checked.passed
        assert checked.max_abs["lse"] > checked.tolerance["lse"]


class TestTime:
    def _time(self, monkeypatch, ms, **kw):
        import rocke.runtime

        values = iter(ms)
        self.calls = []

        def time_launches(launch, **kw):
            self.calls.append((launch, kw))
            return next(values)

        monkeypatch.setattr(rocke.runtime, "time_launches", time_launches)
        return R._time(self.launch, **kw)

    @staticmethod
    def launch():
        pass

    def test_the_first_batch_is_dropped_and_the_median_kept(self, monkeypatch):
        us, samples = self._time(
            monkeypatch, [10.0, 1.0, 3.0, 2.0], iters=5, warmup=1, batches=4
        )
        assert samples == (10000.0, 1000.0, 3000.0, 2000.0)
        assert us == 2000.0

    def test_every_batch_times_the_launch_with_the_given_counts(self, monkeypatch):
        self._time(monkeypatch, [1.0, 1.0, 1.0], iters=7, warmup=2, batches=3)
        assert self.calls == [(self.launch, {"warmup": 2, "iters": 7, "stream": 0})] * 3

    def test_an_even_count_averages_the_middle_two(self, monkeypatch):
        us, _ = self._time(monkeypatch, [9.0, 1.0, 3.0], iters=5, warmup=1, batches=3)
        assert us == 2000.0

    def test_one_batch_is_kept(self, monkeypatch):
        us, samples = self._time(monkeypatch, [4.0], iters=5, warmup=1, batches=1)
        assert (us, samples) == (4000.0, (4000.0,))

    def test_no_iterations_is_not_timed(self):
        assert R._time(lambda: None, iters=0, warmup=3, batches=2) == (None, ())


class _FakeGraphRuntime:
    """Records what :func:`R._time_graph` asks of the HIP runtime."""

    def __init__(self, elapsed_ms, fail_capture=False):
        self.log: list = []
        self.elapsed = iter(elapsed_ms)
        self.fail_capture = fail_capture
        runtime = self

        class Graph:
            def launch(self, stream):
                runtime.log.append(("replay", stream))

            def destroy(self):
                runtime.log.append(("graph_destroy",))

        class Event:
            def record(self, stream=0):
                runtime.log.append(("record", stream))

            def synchronize(self):
                pass

            def elapsed_to(self, other):
                return next(runtime.elapsed)

            def destroy(self):
                pass

        self.Graph, self.Event = Graph, Event

    def __call__(self):
        return self

    def create_stream(self, non_blocking=False):
        self.log.append(("create_stream",))
        return 77

    def capture_graph(self, stream, enqueue):
        self.log.append(("capture", stream))
        if self.fail_capture:
            from rocke.runtime.hip_module import HipError

            raise HipError("hipStreamBeginCapture: operation not permitted")
        enqueue()
        return self.Graph()

    def event(self):
        return self.Event()

    def sync(self):
        pass

    def wait_stream(self, stream):
        pass

    def destroy_stream(self, stream):
        self.log.append(("destroy_stream", stream))


class TestTimeGraph:
    def _make(self, launches):
        closed = []

        def make_launch(stream):
            return (lambda: launches.append(stream)), (lambda: closed.append(stream))

        return make_launch, closed

    def test_iters_launches_are_captured_once_and_replayed_per_batch(self, monkeypatch):
        import rocke.runtime.hip_module as hm

        fake = _FakeGraphRuntime([6.0, 2.0, 4.0])
        monkeypatch.setattr(hm, "Runtime", fake)
        launches: list = []
        make_launch, closed = self._make(launches)
        us, samples = R._time_graph(make_launch, iters=4, warmup=2, batches=3)
        # one eager launch outside the capture, then the 4 captured ones
        assert launches == [77] * 5
        assert samples == (1500.0, 500.0, 1000.0)  # ms per graph / iters, in us
        assert us == 750.0  # first batch dropped, median of the rest
        replays = [e for e in fake.log if e[0] == "replay"]
        assert replays == [("replay", 77)] * (2 + 3)  # warmup + one per batch
        assert ("graph_destroy",) in fake.log and closed == [77]
        assert fake.log[-1] == ("destroy_stream", 77)

    def test_a_path_that_cannot_be_captured_is_named_and_cleaned_up(self, monkeypatch):
        import rocke.runtime.hip_module as hm

        fake = _FakeGraphRuntime([], fail_capture=True)
        monkeypatch.setattr(hm, "Runtime", fake)
        make_launch, closed = self._make([])
        with pytest.raises(RuntimeError, match="timing='graph'.*timing='events'"):
            R._time_graph(make_launch, iters=2, warmup=0, batches=1)
        assert closed == [77] and fake.log[-1] == ("destroy_stream", 77)

    def test_no_iterations_is_not_timed(self):
        assert R._time_graph(None, iters=0, warmup=1, batches=1) == (None, ())

    def test_run_refuses_an_unknown_timing(self):
        spec = load_spec(
            {"schema_version": 1, "dtype": "bf16", "batch": 1, "heads": {"q": 2},
             "seq_len": {"q": 16}, "head_dim": 64, "fwd": {}}
        )  # fmt: skip
        with pytest.raises(ValueError, match="timing"):
            R.run(spec, timing="cuda_graph")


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
        calls = []

        def run(spec, **kw):
            calls.append(kw)
            if isinstance(outcome, Exception):
                raise outcome
            return {"fwd": outcome}

        monkeypatch.setattr(R, "run", run)
        return calls

    def test_every_flag_reaches_run(self, monkeypatch, capsys, spec_file):
        calls = self._stub(monkeypatch, _direction_run())
        argv = ["run", spec_file, "--check", "--iters", "4", "--warmup", "2",
                "--batches", "3", "--seed", "9", "--arch", "gfx942",
                "--num-cus", "304", "--direction", "fwd",
                "--timing", "graph"]  # fmt: skip
        assert cli.main(argv) == cli.EXIT_OK
        assert calls == [
            {
                "arch": "gfx942",
                "num_cus": 304,
                "check": True,
                "iters": 4,
                "warmup": 2,
                "batches": 3,
                "seed": 9,
                "directions": ["fwd"],
                "timing": "graph",
            }
        ]

    def test_the_defaults_reach_run(self, monkeypatch, capsys, spec_file):
        calls = self._stub(monkeypatch, _direction_run())
        cli.main(["run", spec_file])
        assert calls == [
            {
                "arch": None,
                "num_cus": None,
                "check": False,
                "iters": 0,
                "warmup": 3,
                "batches": 1,
                "seed": None,
                "directions": ["fwd"],
                "timing": "events",
            }
        ]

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

    def test_a_long_error_is_cut_to_one_line(self, monkeypatch, capsys, spec_file):
        self._stub(monkeypatch, SpecError("target.arch", "x" * 25000))
        cli.main(["run", spec_file])
        out = capsys.readouterr().out
        assert len(out) < 400 and "--json for every reason" in out

    def test_the_json_error_is_whole(self, monkeypatch, capsys, spec_file):
        self._stub(monkeypatch, SpecError("target.arch", "x" * 25000))
        cli.main(["run", spec_file, "--json"])
        assert "x" * 25000 in capsys.readouterr().out

    def test_failed_row_checks_are_named(self, monkeypatch, capsys, spec_file):
        res = _direction_run(passed=False, max_abs={"out": 0.0},
                             tolerance={"out": 1.0},
                             problems=("out: 1 of 8 rows past their bound",))  # fmt: skip
        self._stub(monkeypatch, res)
        cli.main(["run", spec_file, "--check"])
        assert "out: 1 of 8 rows past their bound" in capsys.readouterr().out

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


class _HostArray:
    """A host stand-in for an uploaded buffer: its view, a pointer, and the
    ``info()`` / ``values()`` the launch gates read (on a pretend device 0)."""

    def __init__(self, buf, ptr):
        self.buf, self.ptr = buf, ptr

    def data_ptr(self):
        return self.ptr

    def info(self):
        return self.buf.info(data_ptr=self.ptr, device=0)

    def values(self):
        return self.buf.host


class TestLaunchPathsWithoutAGpu:
    """``_run_fwd`` / ``_run_bwd`` for real: dispatch, the ABI, the buffers, the
    backward tensor check and the kernel naming run on the CPU; only the upload,
    the launchers, the sync and the timer are stand-ins."""

    @pytest.fixture
    def host_device(self, monkeypatch, on_device):
        import rocke.runtime
        import rocke.runtime.device_array as device_array
        from kernels.common import attention_unified

        launches, timed = [], []
        ptrs = iter(range(1 << 30, 1 << 46, 1 << 30))  # apart: no aliasing
        monkeypatch.setattr(
            R.Buffer, "upload", lambda self: _HostArray(self, next(ptrs))
        )
        monkeypatch.setattr(
            R, "_download",
            lambda arrays, bufs, names: {
                n: np.zeros(bufs[n].host.shape, np.float32)
                for n in names if n in arrays
            },
        )  # fmt: skip
        monkeypatch.setattr(
            R, "_raw_view", lambda array: np.zeros(array.buf.view_shape, np.uint16)
        )
        monkeypatch.setattr(
            R, "_decode", lambda stored, dtype: stored.astype(np.float32)
        )
        monkeypatch.setattr(R, "_sync", lambda: None)

        def run_unified(**kw):
            launches.append(("unified", kw["backend"]))

        monkeypatch.setattr(
            attention_unified, "run_unified_attention_torch", run_unified
        )
        self.path = None  # None: the route's own auto_launch_path
        real_path = attention_unified.auto_launch_path
        monkeypatch.setattr(
            attention_unified, "auto_launch_path",
            lambda problem, arch: self.path or real_path(problem, arch),
        )  # fmt: skip

        class _Execution:
            def launch(self):
                launches.append(("unified", "prepared"))

            def close(self):
                launches.append(("close", None))

        monkeypatch.setattr(
            attention_unified, "prepare_unified_attention_torch",
            lambda **kw: _Execution(),
        )  # fmt: skip

        class _Workspace:
            @staticmethod
            def zeros(shape, dtype):
                return _HostArray(None, 0x40)

        monkeypatch.setattr(device_array, "DeviceArray", _Workspace)

        def time_launches(launch, **kw):
            timed.append(kw)
            launch()
            return 0.5

        monkeypatch.setattr(rocke.runtime, "time_launches", time_launches)
        return launches, timed

    def test_forward_names_the_kernel_explain_reports(self, monkeypatch, host_device):
        from dispatch.attention_spec.explain import explain

        launches, timed = host_device
        spec = _spec(target={"arch": ARCH, "num_cus": 256})
        selected = explain(spec)["fwd"]["selected"]
        res = R.run(spec, iters=2, warmup=1, batches=2)["fwd"]
        assert res.candidate == selected["candidate"]
        assert res.kernels == (selected["kernel"],)
        assert res.path == selected["path"]
        assert res.fallback is False
        assert res.us == 500.0
        assert timed == [{"warmup": 1, "iters": 2, "stream": 0}] * 2
        assert launches[0][0] == "unified"
        assert res.outputs["out"].shape == R.logical_shapes(spec).shape("out")

    def test_the_scalar_fallback_is_reported(self, host_device):
        """The route's scalar path is reported as ``path="scalar"`` and
        ``fallback=True``, not as the tiled path dispatch selected."""
        self.path = "scalar"
        res = R.run(_spec(target={"arch": ARCH, "num_cus": 256}))["fwd"]
        assert res.path == "scalar"
        assert res.fallback is True

    def test_backward_dispatches_checks_and_launches(self, monkeypatch, host_device):
        import dispatch.attention_bwd.registry as registry
        from kernels.common.attention_bwd_run import WORKSPACE_ALIGN

        seen = {}

        def launch_bwd(result, *, tensors, workspace, workspace_size, stream, cache):
            seen.update(tensors=tensors, workspace=workspace, stream=stream,
                        workspace_size=workspace_size,
                        plan_bytes=result.spec.workspace_bytes)  # fmt: skip
            return ["bwd_kernel_a", "bwd_kernel_b"]

        monkeypatch.setattr(registry, "launch_attention_bwd", launch_bwd)
        spec = _spec(fwd=None, bwd={}, target={"arch": ARCH, "num_cus": 256})
        res = R.run(spec, iters=1, warmup=0)["bwd"]
        assert res.kernels == ("bwd_kernel_a", "bwd_kernel_b")
        assert {"q", "k", "v", "o", "do", "dq", "dk", "dv"} <= set(seen["tensors"])
        assert seen["workspace"] % WORKSPACE_ALIGN == 0 and seen["stream"] == 0
        assert seen["workspace_size"] == seen["plan_bytes"]
        shapes = R.logical_shapes(spec)
        for name in ("dq", "dk", "dv"):
            assert res.outputs[name].shape == shapes.shape(name)


def test_the_backward_launcher_refuses_an_undersized_workspace():
    """The other side of ``_run_bwd``'s workspace of exactly the plan's size:
    one byte less is refused before anything is compiled or launched."""
    from dispatch.attention_bwd.registry import (
        dispatch_attention_bwd,
        launch_attention_bwd,
    )
    from dispatch.attention_spec.tailor import tailor

    spec = _spec(
        fwd=None, bwd={}, seq_len={"q": 256}, target={"arch": ARCH, "num_cus": 256}
    )
    result = dispatch_attention_bwd(tailor(spec)["bwd"].request)
    size = int(result.spec.workspace_bytes)
    assert size > 0
    with pytest.raises(ValueError, match="smaller than the plan"):
        launch_attention_bwd(result, tensors={}, workspace=0, workspace_size=size - 1)
