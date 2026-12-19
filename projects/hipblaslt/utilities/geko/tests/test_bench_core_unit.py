# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

from geko.bench import bench as bcore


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


def test_run_cache_hit_parses_the_output_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A cache hit hands its parsed frame to verify_output rather than parsing twice.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If the output is parsed twice, or verify_output does
            not get the parsed frame.
    """
    hip = tmp_path / "hip"
    hip.mkdir()
    bench_file = tmp_path / "bench.yaml"
    bench_file.write_text("[]\n")
    out_file = tmp_path / "bench.out"
    out_file.write_text("cached\n")

    df = pd.DataFrame([{"ok": 1}])
    seen = {}
    monkeypatch.setattr(
        bcore,
        "verify_output",
        lambda _o, _b, parsed=None: seen.setdefault("parsed", parsed) is not None,
    )
    parses = []
    monkeypatch.setattr(bcore, "parse_benchmark_output", lambda _p: parses.append(True) or df)

    out = bcore.run(hip, bench_file, out_file, cache=True)

    assert len(parses) == 1
    assert seen["parsed"] is df
    assert out is df


def test_run_cache_without_uids_is_used_and_rerun_left_to_the_caller(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A cached output without UIDs serves the caller; a UID-needing caller re-benchmarks it itself.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If the bench runs again.
    """
    hip = tmp_path / "hip"
    hip.mkdir()
    bench_file = tmp_path / "bench.yaml"
    bench_file.write_text("[]\n")
    out_file = tmp_path / "bench.out"
    out_file.write_text("cached\n")

    monkeypatch.setattr(bcore, "verify_output", lambda *_a, **_k: True)
    monkeypatch.setattr(
        bcore, "parse_benchmark_output", lambda _p: pd.DataFrame([{"us": 1.0}])
    )
    ran = []
    monkeypatch.setattr(bcore.subprocess, "run", lambda *_a, **_k: ran.append(True))

    out = bcore.run(hip, bench_file, out_file, cache=True)

    assert not ran
    assert "solutionUid" not in out.columns


def test_run_unparseable_cache_reruns(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A cached output that does not parse is benchmarked again.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If the bench does not run again.
    """
    hip = tmp_path / "hip"
    (hip / "build/release/clients").mkdir(parents=True)
    bench_file = tmp_path / "bench.yaml"
    bench_file.write_text("[]\n")
    ran = []

    def _parse(_p) -> pd.DataFrame:
        """Fail while nothing has run, as a missing output does, then succeed.

        Args:
            _p: Unused path.

        Returns:
            The output of the run.

        Raises:
            FileNotFoundError: While the bench has not run yet.
        """
        if not ran:
            raise FileNotFoundError()
        return pd.DataFrame([{"us": 1.0, "solutionUid": "0u7"}])

    monkeypatch.setattr(bcore, "verify_output", lambda *_a, **_k: True)
    monkeypatch.setattr(bcore, "parse_benchmark_output", _parse)
    monkeypatch.setattr(bcore.subprocess, "run", lambda *_a, **_k: ran.append(True))

    out = bcore.run(hip, bench_file, tmp_path / "bench.out", cache=True)

    assert ran
    assert len(out) == 1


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

    def _run(cmd, stdout, stderr, env, check, text):
        seen["cmd"] = cmd
        seen["env"] = env
        stdout.write("ok\n")
        return 0

    monkeypatch.setattr(bcore.subprocess, "run", _run)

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

    def _subprocess_run(cmd, stdout, stderr, env, check, text):
        stdout.write("bench output\n")
        return 0

    monkeypatch.setattr(bcore.subprocess, "run", _subprocess_run)

    monkeypatch.setattr(
        bcore,
        "parse_benchmark_output",
        lambda p: pd.DataFrame([{"rows": len(Path(p).read_text().strip().splitlines())}]),
    )

    out = bcore.run(hip, bench_file, out_file, devices=[0, 1], min_chunk_size=1)
    assert len(out) == 1
    combined = out_file.read_text()
    assert "bench output" in combined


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
        "solutionUid": "0u7",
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
                    **{k: v for k, v in common.items() if k not in {"kernel", "solution", "solutionUid", "lib", "lib_source", "error", "hipblaslt-Gflops", "hipblaslt-GB/s", "us", "lowest_avg_freq", "lowest_median_freq", "avg_MCLK", "median_MCLK"}},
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


def test_compare_reads_the_passed_match_table_for_a_reference_build(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With a custom reference build, the passed MatchTable annotates the reference pass.

    Args:
        monkeypatch: Pytest fixture used to stub the build, bench and annotation.
        tmp_path: Temporary directory for the checkout, libraries and builds.

    Returns:
        None.

    Raises:
        AssertionError: If another table is read.
    """
    hip = tmp_path / "hip"
    (hip / "build/release/device-library").mkdir(parents=True)
    lib_dir = tmp_path / "libs"
    lib_dir.mkdir()
    ref = tmp_path / "ref"
    dat = ref / "library" / "gfx942" / "TensileLibrary_lazy_gfx942.dat"
    dat.parent.mkdir(parents=True)
    dat.write_text("built")
    (ref / "MatchTable.yaml").write_text("0u7: [lib/a.yaml, 0, gfx942]\n")

    class _Lib:
        """A library whose bench input is an empty list."""

        name = "libA"

        def create_bench_input(
            self, benchmark_dir: Path, duration: float, verify: bool, beta: object, adaptive: bool
        ) -> tuple:
            """Write an empty bench input.

            Args:
                benchmark_dir: Output directory.
                duration: Unused.
                verify: Unused.
                beta: Unused.
                adaptive: Unused.

            Returns:
                The bench file and no verify file.

            Raises:
                None.
            """
            bench_file = Path(benchmark_dir) / "libA_bench.yaml"
            bench_file.write_text("[]\n")
            return bench_file, None

    monkeypatch.setattr(bcore.library, "load_collection", lambda _p: [_Lib()])
    monkeypatch.setattr(bcore.library.operations, "create", lambda *_a, **_k: None)
    tables = []

    def _update(df: pd.DataFrame, match: Path) -> pd.DataFrame:
        """Record the table and annotate the rows.

        Args:
            df: Bench rows.
            match: The MatchTable path.

        Returns:
            The rows with a ``lib_source``.

        Raises:
            None.
        """
        tables.append(Path(match))
        return df.assign(lib_source="default")

    monkeypatch.setattr(bcore, "update_lib_source", _update)
    row = {
        "transA": "N", "transB": "N", "batch_count": 1, "m": 16, "n": 16, "k": 16,
        "a_type": "f16_r", "b_type": "f16_r", "c_type": "f16_r", "d_type": "f16_r",
        "compute_type": "c_f32_r", "kernel": "k", "solution": "s", "solutionUid": "0u7",
        "hipblaslt-Gflops": 1.0, "hipblaslt-GB/s": 2.0, "us": 10.0,
    }
    monkeypatch.setattr(bcore, "run", lambda *_a, **_k: pd.DataFrame([row]))
    chosen = tmp_path / "chosen.yaml"
    chosen.write_text("0u7: [lib/a.yaml, 0, gfx942]\n")

    bcore.compare(
        hip,
        lib_dir,
        custom_lib_dir=tmp_path / "custom",
        ref_custom_lib_dir=ref,
        match_table_path=chosen,
        benchmark_dir=tmp_path / "bench",
        verify=False,
        cache=False,
        devices=[0],
    )

    assert tables == [chosen]


def test_compare_rejects_a_reference_build_without_a_match_table(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A reference build without a passed MatchTable cannot annotate its results: fail loudly.

    The reference build's own ``MatchTable.yaml`` exists, but it is not used as a default.

    Args:
        monkeypatch: Pytest fixture used to stub the library collection.
        tmp_path: Temporary directory for the checkout and reference build.

    Returns:
        None.

    Raises:
        AssertionError: If no ``ValueError`` names ``match_table_path``.
    """
    hip = tmp_path / "hip"
    (hip / "build/release/device-library").mkdir(parents=True)
    lib_dir = tmp_path / "libs"
    lib_dir.mkdir()
    ref = tmp_path / "ref"
    dat = ref / "library" / "gfx942" / "TensileLibrary_lazy_gfx942.dat"
    dat.parent.mkdir(parents=True)
    dat.write_text("built")
    (ref / "MatchTable.yaml").write_text("0u7: [lib/a.yaml, 0, gfx942]\n")
    monkeypatch.setattr(bcore.library, "load_collection", lambda _p: [object()])

    with pytest.raises(ValueError, match="match_table_path"):
        bcore.compare(
            hip,
            lib_dir,
            custom_lib_dir=tmp_path / "custom",
            ref_custom_lib_dir=ref,
            benchmark_dir=tmp_path / "bench",
            verify=False,
            cache=True,
            devices=[0],
        )


def test_compare_benchmarks_again_an_index_only_reference_log(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A cached ``*-reference.out`` that records only solution indices is not reused.

    The reference rows are annotated through the MatchTable, which needs their
    SolutionUIDs, so such a log is benchmarked again. The tuned log, which has
    UIDs, still comes from the cache.

    Args:
        monkeypatch: Pytest fixture used to stub the bench and annotation.
        tmp_path: Temporary directory for the checkout, libraries and logs.

    Returns:
        None.

    Raises:
        AssertionError: If the reference log is reused or the tuned log is rerun.
    """
    hip = tmp_path / "hip"
    (hip / "build/release/clients").mkdir(parents=True)
    (hip / "build/release/device-library").mkdir(parents=True)
    lib_dir = tmp_path / "libs"
    lib_dir.mkdir()
    custom = tmp_path / "custom"
    dat = custom / "library" / "gfx942" / "TensileLibrary_lazy_gfx942.dat"
    dat.parent.mkdir(parents=True)
    dat.write_text("built")
    bench_dir = tmp_path / "bench"
    bench_dir.mkdir()
    reference_log = bench_dir / "libA_bench-reference.out"
    tuned_log = bench_dir / "libA_bench-tuned.out"
    reference_log.write_text("index only")
    tuned_log.write_text("with uids")

    class _Lib:
        """A library whose bench input is an empty list."""

        name = "libA"

        def create_bench_input(
            self, benchmark_dir: Path, duration: float, verify: bool, beta: object, adaptive: bool
        ) -> tuple:
            """Write an empty bench input.

            Args:
                benchmark_dir: Output directory.
                duration: Unused.
                verify: Unused.
                beta: Unused.
                adaptive: Unused.

            Returns:
                The bench file and no verify file.

            Raises:
                None.
            """
            bench_file = Path(benchmark_dir) / "libA_bench.yaml"
            bench_file.write_text("[]\n")
            return bench_file, None

    row = {
        "transA": "N", "transB": "N", "batch_count": 1, "m": 16, "n": 16, "k": 16,
        "a_type": "f16_r", "b_type": "f16_r", "c_type": "f16_r", "d_type": "f16_r",
        "compute_type": "c_f32_r", "kernel": "k", "solution": "s",
        "hipblaslt-Gflops": 1.0, "hipblaslt-GB/s": 2.0, "us": 10.0,
    }

    def _parse(path: Path) -> pd.DataFrame:
        """Parse a log: only the index-only reference log has no SolutionUID column.

        Args:
            path: The log.

        Returns:
            One bench row.

        Raises:
            None.
        """
        if Path(path).read_text() == "index only":
            return pd.DataFrame([row])
        return pd.DataFrame([{**row, "solutionUid": "0u7"}])

    ran = []

    def _bench(cmd: list, stdout, **_kwargs: object) -> None:
        """Record the run and write a log with UIDs.

        Args:
            cmd: The hipblaslt-bench command.
            stdout: The log being written.
            **_kwargs: Unused.

        Returns:
            None.

        Raises:
            None.
        """
        ran.append(Path(stdout.name))
        stdout.write("with uids")

    monkeypatch.setattr(bcore.library, "load_collection", lambda _p: [_Lib()])
    monkeypatch.setattr(bcore, "verify_output", lambda *_a, **_k: True)
    monkeypatch.setattr(bcore, "parse_benchmark_output", _parse)
    monkeypatch.setattr(bcore, "update_lib_source", lambda df, _m: df.assign(lib_source="default"))
    monkeypatch.setattr(bcore.subprocess, "run", _bench)

    out = bcore.compare(
        hip,
        lib_dir,
        custom_lib_dir=custom,
        benchmark_dir=bench_dir,
        verify=False,
        cache=True,
        devices=[0],
    )

    assert ran == [reference_log]
    assert out.iloc[0]["solutionUid_reference"] == "0u7"


def _compare_against_table(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cached_reference: str | None, cache: bool
) -> tuple:
    """Run compare() with a stub bench whose logs name the UID written in them.

    The MatchTable maps ``0u8``; a fresh run writes ``0u8`` for the tuned pass
    and ``-`` (no UID) for the reference pass.

    Args:
        monkeypatch: Pytest fixture used to stub the bench.
        tmp_path: Temporary directory for the checkout, libraries and logs.
        cached_reference: Text of a cached reference log (the UID it names),
            or None for no cached log.
        cache: Passed to compare().

    Returns:
        Tuple ``(result, runs)``: the compare() frame, and the logs the bench wrote.

    Raises:
        None.
    """
    hip = tmp_path / "hip"
    (hip / "build/release/clients").mkdir(parents=True)
    table = hip / "build/release/device-library/MatchTable.yaml"
    table.parent.mkdir(parents=True)
    table.write_text("0u8: [/logic/default/a.yaml, 0, gfx942]\n")
    lib_dir = tmp_path / "libs"
    lib_dir.mkdir()
    custom = tmp_path / "custom"
    dat = custom / "library" / "gfx942" / "TensileLibrary_lazy_gfx942.dat"
    dat.parent.mkdir(parents=True)
    dat.write_text("built")
    bench_dir = tmp_path / "bench"
    bench_dir.mkdir()
    if cached_reference is not None:
        (bench_dir / "libA_bench-reference.out").write_text(cached_reference)
    (bench_dir / "libA_bench-tuned.out").write_text("0u8")

    class _Lib:
        """A library whose bench input is an empty list."""

        name = "libA"

        def create_bench_input(self, benchmark_dir: Path, **_kwargs: object) -> tuple:
            """Write an empty bench input.

            Args:
                benchmark_dir: Output directory.
                **_kwargs: Unused.

            Returns:
                The bench file and no verify file.

            Raises:
                None.
            """
            bench_file = Path(benchmark_dir) / "libA_bench.yaml"
            bench_file.write_text("[]\n")
            return bench_file, None

    row = {
        "transA": "N", "transB": "N", "batch_count": 1, "m": 16, "n": 16, "k": 16,
        "a_type": "f16_r", "b_type": "f16_r", "c_type": "f16_r", "d_type": "f16_r",
        "compute_type": "c_f32_r", "kernel": "k", "solution": "s",
        "hipblaslt-Gflops": 1.0, "hipblaslt-GB/s": 2.0, "us": 10.0,
    }

    def _parse(path: Path) -> pd.DataFrame:
        """Parse a log into one row naming the UID written in it.

        Args:
            path: The log.

        Returns:
            One bench row; ``-`` gives an empty UID cell.

        Raises:
            None.
        """
        uid = Path(path).read_text()
        return pd.DataFrame([{**row, "solutionUid": None if uid == "-" else uid}])

    runs = []

    def _bench(cmd: list, stdout, env: dict, **_kwargs: object) -> None:
        """Record the run and write the UID of the library it ran.

        Args:
            cmd: The hipblaslt-bench command.
            stdout: The log being written.
            env: The run's environment, which names a custom library.
            **_kwargs: Unused.

        Returns:
            None.

        Raises:
            None.
        """
        runs.append(Path(stdout.name).name)
        stdout.write("0u8" if "HIPBLASLT_TENSILE_LIBPATH" in env else "-")

    monkeypatch.setattr(bcore.library, "load_collection", lambda _p: [_Lib()])
    monkeypatch.setattr(bcore.library.operations, "create", lambda *_a, **_k: None)
    monkeypatch.setattr(bcore, "verify_output", lambda *_a, **_k: True)
    monkeypatch.setattr(bcore, "parse_benchmark_output", _parse)
    monkeypatch.setattr(bcore.subprocess, "run", _bench)

    out = bcore.compare(
        hip, lib_dir, custom_lib_dir=custom, benchmark_dir=bench_dir,
        verify=False, cache=cache, devices=[0],
    )
    return out, runs


def test_compare_benchmarks_again_a_reference_log_of_another_build(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A cached reference log naming a UID the current table lacks is not reused.

    It timed another build of the reference library; annotating it used to
    raise ``KeyError``.

    Args:
        monkeypatch: Pytest fixture used to stub the bench.
        tmp_path: Temporary directory for the checkout, libraries and logs.

    Returns:
        None.

    Raises:
        AssertionError: If the log is reused or the tuned log is rerun.
    """
    out, runs = _compare_against_table(monkeypatch, tmp_path, cached_reference="0u7", cache=True)

    assert runs == ["libA_bench-reference.out"]
    assert pd.isna(out.iloc[0]["solutionUid_reference"])


def test_compare_keeps_a_reference_measurement_without_a_uid(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A reference GEMM whose solution has no UID is kept, marked ``NoSolutionUID``.

    Args:
        monkeypatch: Pytest fixture used to stub the bench.
        tmp_path: Temporary directory for the checkout, libraries and logs.

    Returns:
        None.

    Raises:
        AssertionError: If compare() fails or reruns the reference.
    """
    out, runs = _compare_against_table(monkeypatch, tmp_path, cached_reference=None, cache=False)

    assert runs == ["libA_bench-reference.out", "libA_bench-tuned.out"]
    assert out.iloc[0]["lib_source_reference"] == "NoSolutionUID"
    assert out.iloc[0]["solutionUid_tuned"] == "0u8"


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
    parser_added = {"kernel", "solution", "solutionUid", "scaleA", "scaleB"}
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


def _result_row(is_tuned: bool, **extra) -> dict:
    return {
        **_bench_row(),
        "hipblaslt-Gflops": 1.0,
        "hipblaslt-GB/s": 2.0,
        "us": 5.0 if is_tuned else 10.0,
        "kernel": "k",
        "solution": "s",
        "solutionUid": 7,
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
