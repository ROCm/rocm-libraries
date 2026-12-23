# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import os
import time
from pathlib import Path

import joblib
import pandas as pd
import pytest
import yaml

from geko.bench import bench as bcore
from geko.concurrency.utils import DEFAULT_STALL_TIMEOUT, STALL_TIMEOUT_ENV, MonitoredResult, stale_devices


def _bench_row(**overrides):
    row = {
        "transA": "N",
        "transB": "N",
        "batch_count": 1,
        "m": 16,
        "n": 16,
        "k": 16,
        "a_type": "f16_r",
        "b_type": "f16_r",
        "c_type": "f16_r",
        "d_type": "f16_r",
        "compute_type": "c_f32_r",
        "scaleA": 1,
        "scaleB": 1,
    }
    row.update(overrides)
    return row


def _log_row(**overrides):
    """Build a bench yaml row (LOG_FIELDS convention, uppercase M/N/K)."""
    row = {
        "transA": "N",
        "transB": "N",
        "batch_count": 1,
        "M": 16,
        "N": 16,
        "K": 16,
        "a_type": "f16_r",
        "b_type": "f16_r",
        "c_type": "f16_r",
        "d_type": "f16_r",
        "compute_type": "c_f32_r",
    }
    row.update(overrides)
    return row


def _probe_row(row, us):
    """Build a raw-probe-output-style row (GEMM_FIELDS convention) from a bench yaml row."""
    out = {k.lower() if k in ("M", "N", "K") else k: v for k, v in row.items()}
    out["compute_type"] = out["compute_type"].lstrip("c_")
    out["us"] = us
    return out


def test_run_raises_for_missing_paths(tmp_path: Path) -> None:
    bench_file = tmp_path / "bench.yaml"
    bench_file.write_text("[]\n")
    with pytest.raises(FileNotFoundError, match="hipBLASLt path not found"):
        bcore.run(tmp_path / "missing", bench_file, tmp_path / "out")

    hip = tmp_path / "hip"
    hip.mkdir()
    with pytest.raises(FileNotFoundError, match="Benchmark file does not exist"):
        bcore.run(hip, tmp_path / "missing.yaml", tmp_path / "out")


def test_run_cache_hit_returns_parsed_output(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    hip = tmp_path / "hip"
    hip.mkdir()
    bench_file = tmp_path / "bench.yaml"
    bench_file.write_text("[]\n")
    out_file = tmp_path / "bench.out"

    called = {"verify": 0, "parse": 0}

    monkeypatch.setattr(bcore, "verify_output", lambda *_a, **_k: True)

    def _parse(_path):
        called["parse"] += 1
        return pd.DataFrame([{"ok": 1}])

    monkeypatch.setattr(bcore, "parse_benchmark_output", _parse)

    out = bcore.run(hip, bench_file, out_file, cache=True)
    assert len(out) == 1
    assert called["parse"] == 1


def test_run_single_device_sets_custom_lib_env_and_calls_subprocess(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    hip = tmp_path / "hip"
    (hip / "build/release/clients").mkdir(parents=True)
    bench_file = tmp_path / "bench.yaml"
    bench_file.write_text("[]\n")
    out_file = tmp_path / "bench.out"

    custom_lib = tmp_path / "custom"
    (custom_lib / "library/gfx950").mkdir(parents=True)
    (custom_lib / "library/gfx950/TensileLibrary_lazy_gfx950.dat").write_text("dat\n")

    monkeypatch.setattr(bcore, "verify_output", lambda *_a, **_k: False)
    monkeypatch.setattr(bcore, "parse_benchmark_output", lambda _p: pd.DataFrame([{"ok": 1}]))

    seen = {}

    def _run_monitored(cmd, log_file, env=None, stall_timeout=None, name=None, device=None, **kwargs):
        seen["cmd"] = cmd
        seen["env"] = env
        seen["stall_timeout"] = stall_timeout
        Path(log_file).write_text("ok\n")
        return MonitoredResult(returncode=0, stalled=False, stopped=False)

    monkeypatch.setattr(bcore, "run_monitored", _run_monitored)
    monkeypatch.delenv(STALL_TIMEOUT_ENV, raising=False)

    out = bcore.run(
        hip,
        bench_file,
        out_file,
        custom_lib_dir=custom_lib,
        devices=[2],
        cache=False,
        bench_freq=True,
    )
    assert len(out) == 1
    assert seen["cmd"][1] == "--yaml"
    assert seen["cmd"][3] == "--device"
    assert seen["cmd"][4] == "2"
    assert seen["env"]["HIPBLASLT_BENCH_FREQ"] == "true"
    assert Path(seen["env"]["HIPBLASLT_TENSILE_LIBPATH"]).parts[-2:] == ("library", "gfx950")
    assert seen["stall_timeout"] == DEFAULT_STALL_TIMEOUT, "hang detection must be on by default"


def _single_device_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, result=None, **run_kwargs):
    """Call bench.run on one device with run_monitored replaced; return what it was given."""
    hip = tmp_path / "hip"
    (hip / "build/release/clients").mkdir(parents=True, exist_ok=True)
    bench_file = tmp_path / "bench.yaml"
    bench_file.write_text("[]\n")

    monkeypatch.setattr(bcore, "verify_output", lambda *_a, **_k: False)
    monkeypatch.setattr(bcore, "parse_benchmark_output", lambda _p: pd.DataFrame([{"ok": 1}]))

    seen = {}

    def _run_monitored(cmd, log_file, env=None, stall_timeout=None, name=None, device=None, **kwargs):
        seen["stall_timeout"] = stall_timeout
        return result or MonitoredResult(returncode=0, stalled=False, stopped=False)

    monkeypatch.setattr(bcore, "run_monitored", _run_monitored)
    bcore.run(hip, bench_file, tmp_path / "bench.out", devices=[0], **run_kwargs)
    return seen


@pytest.mark.parametrize(
    "result, message",
    [
        (MonitoredResult(returncode=-15, stalled=True, stopped=False), "hung on device 0"),
        (MonitoredResult(returncode=-15, stalled=False, stopped=True), "was stopped"),
        (MonitoredResult(returncode=None, stalled=False, stopped=True), "was stopped"),
        (MonitoredResult(returncode=1, stalled=False, stopped=False), "failed to run"),
    ],
)
def test_run_raises_when_hipblaslt_bench_hangs_stops_or_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, result: MonitoredResult, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _single_device_run(monkeypatch, tmp_path, result=result)


def test_run_stall_timeout_comes_from_argument_then_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(STALL_TIMEOUT_ENV, "42")
    assert _single_device_run(monkeypatch, tmp_path)["stall_timeout"] == 42.0
    assert _single_device_run(monkeypatch, tmp_path, stall_timeout=7)["stall_timeout"] == 7.0
    assert _single_device_run(monkeypatch, tmp_path, stall_timeout=0)["stall_timeout"] == 0.0


def test_run_rejects_invalid_stall_timeout_before_benchmarking(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="stall_timeout must be >= 0"):
        _single_device_run(monkeypatch, tmp_path, stall_timeout=-1)

    monkeypatch.setenv(STALL_TIMEOUT_ENV, "fifteen minutes")
    with pytest.raises(ValueError, match=STALL_TIMEOUT_ENV):
        _single_device_run(monkeypatch, tmp_path)


def test_run_raises_for_unbuilt_custom_library(tmp_path: Path) -> None:
    hip = tmp_path / "hip"
    hip.mkdir()
    bench_file = tmp_path / "bench.yaml"
    bench_file.write_text("[]\n")
    out_file = tmp_path / "bench.out"
    custom_lib = tmp_path / "custom"
    custom_lib.mkdir()

    with pytest.raises(ValueError, match="is not built"):
        bcore.run(hip, bench_file, out_file, custom_lib_dir=custom_lib)


def test_run_multi_device_chunk_path_aggregates_outputs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    hip = tmp_path / "hip"
    hip.mkdir()
    bench_file = tmp_path / "bench.yaml"
    data = [_bench_row(m=16), _bench_row(m=32), _bench_row(m=64), _bench_row(m=128)]
    yaml.safe_dump(data, bench_file.open("w"), sort_keys=False)
    out_file = tmp_path / "bench.out"

    def _fake_read(_p):
        return data

    def _fake_dump(rows, p):
        yaml.safe_dump(rows, p.open("w"), sort_keys=False)

    class _FakeRunner:
        def __init__(self, items, worker_impl, devices, n_slots, estimate_workload_fn, job_logger_fn):
            self.items = items
            self.worker_impl = worker_impl
            self.devices = devices
            self.not_run = []

        def __call__(self, workdir, silent=False):
            for i, item in enumerate(self.items):
                w = self.worker_impl(item, self.devices[i % len(self.devices)], 0, None, None)
                w.setup()
                assert w.run() is True
                w.teardown()
            return self.items

    monkeypatch.setattr(bcore, "read_bench_yaml", _fake_read)
    monkeypatch.setattr(bcore, "dump_bench_yaml", _fake_dump)
    monkeypatch.setattr(bcore, "Runner", _FakeRunner)
    monkeypatch.setattr(bcore, "verify_output", lambda *_a, **_k: True)

    def _run_monitored(cmd, log_file, env=None, stall_timeout=None, name=None, device=None, **kwargs):
        Path(log_file).write_text("bench output\n")
        return MonitoredResult(returncode=0, stalled=False, stopped=False)

    monkeypatch.setattr(bcore, "run_monitored", _run_monitored)

    monkeypatch.setattr(
        bcore,
        "parse_benchmark_output",
        lambda p: pd.DataFrame([{"rows": len(Path(p).read_text().strip().splitlines())}]),
    )

    out = bcore.run(hip, bench_file, out_file, devices=[0, 1], min_chunk_size=1)
    assert len(out) == 1
    combined = out_file.read_text()
    assert "bench output" in combined


@pytest.mark.skipif(os.name == "nt", reason="uses a POSIX shell script as hipblaslt-bench")
def test_run_multi_device_kills_hung_chunk_and_keeps_the_others(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """End to end with a real subprocess: device 1 hangs, device 0 still delivers."""
    hip = tmp_path / "hip"
    clients = hip / "build/release/clients"
    clients.mkdir(parents=True)
    fake_bench = clients / "hipblaslt-bench"
    # Called as: hipblaslt-bench --yaml FILE --device N
    fake_bench.write_text(
        "#!/bin/sh\n"
        'if [ "$4" = "1" ]; then echo partial; exec sleep 120; fi\n'
        'echo "bench output from device $4"\n'
    )
    fake_bench.chmod(0o755)

    bench_file = tmp_path / "bench.yaml"
    yaml.safe_dump([_bench_row(m=16), _bench_row(m=32)], bench_file.open("w"), sort_keys=False)
    out_file = tmp_path / "bench.out"

    monkeypatch.setattr(bcore, "verify_output", lambda out, _bench: "bench output" in Path(out).read_text())
    monkeypatch.setattr(bcore, "parse_benchmark_output", lambda p: pd.DataFrame([{"text": Path(p).read_text()}]))

    t0 = time.monotonic()
    with joblib.parallel_config(backend="sequential"):
        out = bcore.run(hip, bench_file, out_file, devices=[0, 1], silent=True, stall_timeout=1.0)
    elapsed = time.monotonic() - t0

    assert elapsed < 60, "the hung chunk must be killed at the stall timeout, not waited for"

    assert stale_devices.healthy([0, 1]) == [0, 1]

    # The hung chunk's GEMMs were automatically retried on device 0, so the
    # merged output includes results from both the original chunk and the retry.
    assert out["text"].iloc[0].splitlines().count("bench output from device 0") == 2
    assert "partial" not in out["text"].iloc[0]
    retry_file = bcore.incomplete_file(out_file)
    assert not retry_file.exists(), "auto-retry should have resolved all GEMMs"

    # A different chunk hanging on device 1 retires it.
    yaml.safe_dump([_bench_row(m=16), _bench_row(m=64)], bench_file.open("w"), sort_keys=False)
    with joblib.parallel_config(backend="sequential"):
        out = bcore.run(hip, bench_file, out_file, devices=[0, 1], silent=True, stall_timeout=1.0)
    assert stale_devices.is_stale(1)
    assert out["text"].iloc[0].splitlines().count("bench output from device 0") == 2
    assert not retry_file.exists()

    with pytest.raises(ValueError, match="every requested device .* stale"):
        bcore.run(hip, bench_file, out_file, devices=[1], silent=True, stall_timeout=1.0)


@pytest.mark.parametrize("failed", [{32}, {16, 32, 64, 128}, set()])
def test_only_verified_results_survive_chunk_retries(monkeypatch, tmp_path, failed):
    bench_file, output = tmp_path / "bench.yaml", tmp_path / "bench.out"
    sizes = [16, 32, 64, 128]
    bench_file.write_text(yaml.safe_dump([_log_row(M=m) for m in sizes]))
    marker = bcore.incomplete_file(output)
    marker.write_text("[]")

    def launch(cmd, log_file, **kwargs):
        rows = yaml.safe_load(Path(cmd[2]).read_text())
        size = rows[0]["M"]
        # Both chunks produce a valid prefix but fail verification. A
        # failed single-GEMM attempt can also leave a parseable row.
        Path(log_file).write_text(str(size))
        return MonitoredResult(1 if len(rows) == 1 and size in failed else 0, False, False)

    def parse(path):
        values = Path(path).read_text().split()
        assert values, "empty output should not reach the parser"
        return pd.DataFrame({"m": list(map(int, values))})

    monkeypatch.setattr(bcore, "run_monitored", launch)
    monkeypatch.setattr(bcore, "verify_output", lambda out, cfg: len(yaml.safe_load(cfg.read_text())) == 1)
    monkeypatch.setattr(bcore, "parse_benchmark_output", parse)
    with joblib.parallel_config(backend="sequential"):
        df = bcore.run(tmp_path, bench_file, output, devices=[0, 1])
    assert sorted(df.get("m", [])) == sorted(set(sizes) - failed)
    assert marker.exists() == bool(failed)
    if failed:
        assert sorted(row["M"] for row in yaml.safe_load(marker.read_text())) == sorted(failed)


def test_run_single_device_passes_device_to_monitor(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """bench.run passes its device to run_monitored, which is what records the hang."""
    seen = {}

    def _run_monitored(cmd, log_file, env=None, stall_timeout=None, name=None, device=None, **kwargs):
        seen["device"] = device
        return MonitoredResult(returncode=0, stalled=False, stopped=False)

    hip = tmp_path / "hip"
    (hip / "build/release/clients").mkdir(parents=True)
    bench_file = tmp_path / "bench.yaml"
    bench_file.write_text("[]\n")
    monkeypatch.setattr(bcore, "verify_output", lambda *_a, **_k: False)
    monkeypatch.setattr(bcore, "parse_benchmark_output", lambda _p: pd.DataFrame([{"ok": 1}]))
    monkeypatch.setattr(bcore, "run_monitored", _run_monitored)

    bcore.run(hip, bench_file, tmp_path / "bench.out", devices=[5])
    assert seen["device"] == 5


def test_run_refuses_to_start_on_a_stale_device(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    stale_devices.mark(0, "hung earlier")
    with pytest.raises(ValueError, match="every requested device .* stale"):
        _single_device_run(monkeypatch, tmp_path)


def test_run_cache_hit_clears_a_leftover_retry_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    hip = tmp_path / "hip"
    hip.mkdir()
    bench_file = tmp_path / "bench.yaml"
    bench_file.write_text("[]\n")
    out_file = tmp_path / "bench.out"
    out_file.write_text("cached\n")
    retry_file = bcore.incomplete_file(out_file)
    retry_file.write_text("[]\n")

    monkeypatch.setattr(bcore, "verify_output", lambda *_a, **_k: True)
    monkeypatch.setattr(bcore, "parse_benchmark_output", lambda _p: pd.DataFrame([{"ok": 1}]))
    bcore.run(hip, bench_file, out_file, devices=[0], cache=True)
    assert not retry_file.exists(), "complete cached results leave nothing to retry"


def test_standard_benchmark_validation_and_scaling(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    hip = tmp_path / "hip"
    hip.mkdir()
    bench_file = tmp_path / "bench.yaml"
    row1, row2 = _log_row(M=16), _log_row(M=32)
    yaml.safe_dump([row1, row2], bench_file.open("w"), sort_keys=False)
    out_file = tmp_path / "out.out"

    seen = {"calls": []}

    def _fake_run(_hip, yaml_file, _out, **kwargs):
        seen["calls"].append(Path(yaml_file))
        if "probe" in str(yaml_file):
            # deliberately scrambled relative to the bench rows' order
            return pd.DataFrame([_probe_row(row2, 20.0), _probe_row(row1, 10.0)])
        return pd.DataFrame([{"ok": 1}])

    monkeypatch.setattr(bcore, "run", _fake_run)
    out = bcore.standard_benchmark(hip, bench_file, out_file, duration=0.001, adaptive=False)
    assert len(out) == 1
    assert len(seen["calls"]) == 2


def test_standard_benchmark_adaptive_single_run_without_probe(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    hip = tmp_path / "hip"
    hip.mkdir()
    bench_file = tmp_path / "bench.yaml"
    yaml.safe_dump([_log_row(M=16), _log_row(M=32)], bench_file.open("w"), sort_keys=False)
    out_file = tmp_path / "out.out"

    seen = {"calls": [], "kwargs": []}

    def _fake_run(_hip, yaml_file, _out, **kwargs):
        seen["calls"].append(Path(yaml_file))
        seen["kwargs"].append(kwargs)
        return pd.DataFrame([{"ok": 1}])

    monkeypatch.setattr(bcore, "run", _fake_run)
    out = bcore.standard_benchmark(hip, bench_file, out_file, duration=0.5, bench_freq=True)
    assert len(out) == 1
    assert len(seen["calls"]) == 1
    assert not any("probe" in str(p) for p in seen["calls"])
    assert seen["kwargs"][0]["cache"] is False
    assert seen["kwargs"][0]["bench_freq"] is True

    rows = yaml.safe_load(seen["calls"][0].read_text())
    assert len(rows) == 2
    for row in rows:
        assert row["adaptive"] is True
        assert row["measure_time"] == pytest.approx(500.0)
        assert row["warmup_time"] == pytest.approx(200.0)
        assert row["max_measure_time"] == pytest.approx(2000.0)
        assert row["sample_time"] == pytest.approx(1.0)


def test_standard_benchmark_adaptive_replaces_existing_adaptive_fields(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    hip = tmp_path / "hip"
    hip.mkdir()
    bench_file = tmp_path / "bench.yaml"
    row = _log_row()
    row.update({"adaptive": True, "measure_time": 1.0, "noise_threshold": 0.5})
    yaml.safe_dump([row], bench_file.open("w"), sort_keys=False)

    seen = {}

    def _fake_run(_hip, yaml_file, _out, **kwargs):
        seen["rows"] = yaml.safe_load(Path(yaml_file).read_text())
        return pd.DataFrame([{"ok": 1}])

    monkeypatch.setattr(bcore, "run", _fake_run)
    bcore.standard_benchmark(hip, bench_file, tmp_path / "out.out", duration=0.2)
    assert seen["rows"][0]["measure_time"] == pytest.approx(200.0)
    assert seen["rows"][0]["noise_threshold"] == pytest.approx(0.005)


def test_standard_benchmark_non_adaptive_strips_adaptive_fields(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    hip = tmp_path / "hip"
    hip.mkdir()
    bench_file = tmp_path / "bench.yaml"
    row = _log_row()
    row.update({"adaptive": True, "measure_time": 1.0, "noise_threshold": 0.5})
    yaml.safe_dump([row], bench_file.open("w"), sort_keys=False)

    seen = []

    def _fake_run(_hip, yaml_file, _out, **kwargs):
        rows = yaml.safe_load(Path(yaml_file).read_text())
        seen.append(rows)
        if "probe" in str(yaml_file):
            return pd.DataFrame([_probe_row(row, 10.0)])
        return pd.DataFrame([{"ok": 1}])

    monkeypatch.setattr(bcore, "run", _fake_run)
    bcore.standard_benchmark(hip, bench_file, tmp_path / "out.out", duration=0.001, adaptive=False)
    assert len(seen) == 2
    for rows in seen:
        for key in bcore.log.ADAPTIVE_ROW_KEYS:
            assert key not in rows[0]


@pytest.mark.parametrize("adaptive", [True, False])
def test_standard_benchmark_preserves_all_unstarted_rows(tmp_path, adaptive):
    bench_file = tmp_path / "input.yaml"
    rows = [_log_row(), _log_row(M=32)]
    bench_file.write_text(yaml.safe_dump(rows))
    output = tmp_path / "result.out"
    for device in [0, 1]:
        stale_devices.mark(device, "unavailable")
    result = bcore.standard_benchmark(tmp_path, bench_file, output, devices=[0, 1], adaptive=adaptive)
    assert result.empty
    assert [row["M"] for row in yaml.safe_load(bcore.incomplete_file(output).read_text())] == [16, 32]


def test_standard_benchmark_probe_mismatch_raises(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    hip = tmp_path / "hip"
    hip.mkdir()
    bench_file = tmp_path / "bench.yaml"
    yaml.safe_dump([_log_row(), _log_row(M=32)], bench_file.open("w"), sort_keys=False)

    def _fake_run(*_a, **_k):
        return pd.DataFrame([{"us": 10.0}])

    monkeypatch.setattr(bcore, "run", _fake_run)
    with pytest.raises(ValueError, match="Probe output rows"):
        bcore.standard_benchmark(hip, bench_file, tmp_path / "x.out", adaptive=False)


def test_compare_raises_when_no_libraries(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(bcore.library, "load_collection", lambda _p: [])
    with pytest.raises(ValueError, match="No valid libraries"):
        bcore.compare(tmp_path / "hip", tmp_path / "libs")


def test_compare_happy_path_with_verify(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    hip = tmp_path / "hip"
    (hip / "build/release/device-library").mkdir(parents=True)
    lib_dir = tmp_path / "libs"
    lib_dir.mkdir()
    custom = tmp_path / "custom"
    (custom / "library").mkdir(parents=True)

    class _Lib:
        name = "libA"

        def create_bench_input(self, benchmark_dir, duration, verify, beta, adaptive):
            assert adaptive is True
            bf = Path(benchmark_dir) / "libA_bench.yaml"
            vf = Path(benchmark_dir) / "libA_verify.yaml"
            bf.write_text("[]\n")
            vf.write_text("[]\n")
            return bf, vf

    monkeypatch.setattr(bcore.library, "load_collection", lambda _p: [_Lib()])

    created = {"n": 0}

    def _create(*_a, **_k):
        created["n"] += 1

    monkeypatch.setattr(bcore.library.operations, "create", _create)

    def _update(df, _match):
        return df.assign(lib_source="default")

    monkeypatch.setattr(bcore, "update_lib_source", _update)

    common = {
        "transA": "N",
        "transB": "N",
        "batch_count": 1,
        "m": 16,
        "n": 16,
        "k": 16,
        "a_type": "f16_r",
        "b_type": "f16_r",
        "c_type": "f16_r",
        "d_type": "f16_r",
        "compute_type": "c_f32_r",
        "scaleA": 1,
        "scaleB": 1,
        "kernel": "k",
        "solution": "s",
        "solutionIdx": 7,
        "hipblaslt-Gflops": 1.0,
        "hipblaslt-GB/s": 2.0,
        "us": 10.0,
        "error": 0.0,
        "lib": "x",
        "lib_source": "x",
        "lowest_avg_freq": 0.0,
        "lowest_median_freq": 0.0,
        "avg_MCLK": 0.0,
        "median_MCLK": 0.0,
    }

    def _fake_run(_hip, bench_in, _out, custom_lib_dir=None, **kwargs):
        p = str(bench_in)
        if p.endswith("verify.yaml"):
            return pd.DataFrame([
                {
                    **{k: v for k, v in common.items() if k not in {"kernel", "solution", "solutionIdx", "lib", "lib_source", "error", "hipblaslt-Gflops", "hipblaslt-GB/s", "us", "lowest_avg_freq", "lowest_median_freq", "avg_MCLK", "median_MCLK"}},
                    "norm_error": 1.0,
                    "atol": "failed",
                    "rtol": "ok",
                }
            ])
        base = dict(common)
        if custom_lib_dir is not None:
            base["us"] = 5.0
        return pd.DataFrame([base])

    monkeypatch.setattr(bcore, "run", _fake_run)

    out = bcore.compare(
        hip,
        lib_dir,
        custom_lib_dir=custom,
        benchmark_dir=tmp_path / "bench",
        verify=True,
        cache=False,
        devices=[0],
    )
    assert len(out) == 1
    assert created["n"] == 1
    assert out.iloc[0]["ratio"] == pytest.approx(2.0)
    assert out.iloc[0]["error_tuned"] == pytest.approx(1e6)


ADAPTIVE_OUTPUT_HEADER = (
    "transA,transB,batch_count,m,n,k,a_type,b_type,c_type,d_type,compute_type,"
    "hipblaslt-Gflops,hipblaslt-GB/s,us,batch,samples,hot_iters,mean_us,min_us,cv,rel_iqr,status"
)


def _adaptive_output(us: float, batch: int, samples: int, status: str) -> str:
    """hipblaslt-bench output with adaptive timing columns (their values vary per run)."""
    return (
        f"[0]:{ADAPTIVE_OUTPUT_HEADER}\n"
        f"N,N,1,16,16,16,f16_r,f16_r,f16_r,f16_r,c_f32_r,1.0,2.0,{us},{batch},{samples},"
        f"{samples * batch},{us + 0.1},{us - 0.1},0.01,0.02,{status}\n"
        "--kernel name: k0\n--Solution name: s0\n--Solution index: 7\n"
    )


def test_parse_output_only_adds_known_result_columns(tmp_path: Path) -> None:
    """Every parsed column is a benchmark input or a result listed in UNIQ_COLS.

    A new per-run result column in the hipblaslt-bench output (like the adaptive
    timing ones) that is not in UNIQ_COLS ends up as a merge key in compare().
    """
    f = tmp_path / "a.out"
    f.write_text(_adaptive_output(10.0, 4, 386, "converged"))
    df = bcore.parse_benchmark_output(f)

    inputs = set(ADAPTIVE_OUTPUT_HEADER.split(",hipblaslt-Gflops")[0].split(","))
    parser_added = {"kernel", "solution", "solutionIdx", "scaleA", "scaleB"}
    unclassified = set(df.columns) - inputs - parser_added - set(bcore.UNIQ_COLS)
    assert not unclassified


def _compare_with_runs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, make_df) -> pd.DataFrame:
    """Run compare() with reference and tuned outputs from make_df(is_tuned)."""
    hip = tmp_path / "hip"
    (hip / "build/release/device-library").mkdir(parents=True)
    lib_dir = tmp_path / "libs"
    lib_dir.mkdir()
    custom = tmp_path / "custom"
    (custom / "library").mkdir(parents=True)

    class _Lib:
        name = "libA"

        def create_bench_input(self, benchmark_dir, **_k):
            bf = Path(benchmark_dir) / "libA_bench.yaml"
            bf.write_text("[]\n")
            return bf, None

    monkeypatch.setattr(bcore.library, "load_collection", lambda _p: [_Lib()])
    monkeypatch.setattr(bcore.library.operations, "create", lambda *_a, **_k: None)
    monkeypatch.setattr(bcore, "update_lib_source", lambda df, _m: df.assign(lib_source="default"))
    monkeypatch.setattr(
        bcore, "run", lambda _h, _b, _o, custom_lib_dir=None, **_k: make_df(custom_lib_dir is not None)
    )

    return bcore.compare(
        hip, lib_dir, custom_lib_dir=custom, benchmark_dir=tmp_path / "bench", verify=False, devices=[0]
    )


def test_compare_benchmarks_every_library_then_fails_when_one_is_incomplete(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    hip = tmp_path / "hip"
    (hip / "build/release/device-library").mkdir(parents=True)
    lib_dir = tmp_path / "libs"
    lib_dir.mkdir()
    custom = tmp_path / "custom"
    (custom / "library").mkdir(parents=True)

    class _Lib:
        def __init__(self, name):
            self.name = name

        def create_bench_input(self, benchmark_dir, **_k):
            bf = Path(benchmark_dir) / f"{self.name}_bench.yaml"
            bf.write_text("[]\n")
            return bf, None

    outputs = []

    def _run(_hip, _bench_file, output_file, **_k):
        outputs.append(Path(output_file).name)
        if Path(output_file).name == "libA_bench-reference.out":
            # What run leaves behind when a device hung part way through.
            bcore.incomplete_file(output_file).write_text("[]\n")
        return pd.DataFrame([_result_row(False)])

    monkeypatch.setattr(bcore.library, "load_collection", lambda _p: [_Lib("libA"), _Lib("libB")])
    monkeypatch.setattr(bcore.library.operations, "create", lambda *_a, **_k: None)
    monkeypatch.setattr(bcore, "update_lib_source", lambda df, _m: df.assign(lib_source="default"))
    monkeypatch.setattr(bcore, "run", _run)

    with pytest.raises(RuntimeError, match="1 benchmarks are incomplete.*libA_bench-reference_incomplete.yaml"):
        bcore.compare(
            hip, lib_dir, custom_lib_dir=custom, benchmark_dir=tmp_path / "bench", verify=False, devices=[0, 1]
        )
    assert outputs == [
        "libA_bench-reference.out", "libA_bench-tuned.out",
        "libB_bench-reference.out", "libB_bench-tuned.out",
    ], "the remaining libraries must still be benchmarked"


def _result_row(is_tuned: bool, **extra) -> dict:
    return {
        **_bench_row(),
        "hipblaslt-Gflops": 1.0,
        "hipblaslt-GB/s": 2.0,
        "us": 5.0 if is_tuned else 10.0,
        "kernel": "k",
        "solution": "s",
        "solutionIdx": 7,
        **extra,
    }


def test_compare_ignores_adaptive_timing_columns(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Adaptive timing outputs differ between runs and must not be merge keys."""

    def make_df(is_tuned: bool) -> pd.DataFrame:
        return pd.DataFrame([
            _result_row(
                is_tuned,
                batch=4 if is_tuned else 8,
                samples=386 if is_tuned else 400,
                hot_iters=1544 if is_tuned else 3200,
                mean_us=5.1 if is_tuned else 10.1,
                min_us=4.9 if is_tuned else 9.9,
                cv=0.01 if is_tuned else 0.2,
                rel_iqr=0.02 if is_tuned else 0.3,
                status="converged" if is_tuned else "noisy",
            )
        ])

    out = _compare_with_runs(monkeypatch, tmp_path, make_df)
    assert len(out) == 1
    assert out.iloc[0]["ratio"] == pytest.approx(2.0)
    for col in ("status", "cv", "samples"):
        assert f"{col}_reference" in out.columns and f"{col}_tuned" in out.columns


def test_compare_raises_when_unlisted_result_column_breaks_merge(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A per-run result column missing from UNIQ_COLS must fail loudly, not give 0 rows."""

    def make_df(is_tuned: bool) -> pd.DataFrame:
        return pd.DataFrame([_result_row(is_tuned, new_metric=2.0 if is_tuned else 1.0)])

    with pytest.raises(ValueError, match=r"UNIQ_COLS.*new_metric"):
        _compare_with_runs(monkeypatch, tmp_path, make_df)
