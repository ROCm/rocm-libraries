# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

from geko.bench import log as blog


def _row(**overrides):
    row = {
        "function": "matmul",
        "M": 16,
        "N": 16,
        "K": 16,
        "transA": "N",
        "transB": "N",
        "batch_count": 1,
        "a_type": "f16_r",
        "b_type": "f16_r",
        "c_type": "f16_r",
        "d_type": "f16_r",
        "compute_type": "f32_r",
        "scaleA": 1,
        "scaleB": 1,
        "call_count": 1,
    }
    row.update(overrides)
    return row


def test_update_compute_type() -> None:
    assert blog.update_compute_type("f32_r") == "c_f32_r"
    assert blog.update_compute_type("c_f32_r") == "c_f32_r"
    assert blog.update_compute_type("f16_r") == "f16_r"


def test_parse_yaml_as_df_happy_path(tmp_path: Path) -> None:
    p = tmp_path / "log.yaml"
    yaml.safe_dump([_row()], p.open("w"), sort_keys=False)

    df = blog.parse(p, as_df=True)
    assert len(df) == 1
    assert "call_count" in df.columns
    assert df.iloc[0]["compute_type"] == "c_f32_r"


def test_parse_raises_for_missing_required_fields(tmp_path: Path) -> None:
    p = tmp_path / "log.yaml"
    yaml.safe_dump([{"M": 16}], p.open("w"), sort_keys=False)
    with pytest.raises(ValueError, match="must have all fields"):
        blog.parse(p, as_df=True)


def test_parse_raises_for_missing_required_values(tmp_path: Path) -> None:
    p = tmp_path / "log.yaml"
    row = _row()
    row["M"] = None
    yaml.safe_dump([row], p.open("w"), sort_keys=False)
    with pytest.raises(ValueError, match="missing values"):
        blog.parse(p, as_df=True)


def test_parse_drops_columns_with_missing_values(tmp_path: Path) -> None:
    p = tmp_path / "log.yaml"
    row = _row(extra_field=None)
    yaml.safe_dump([row], p.open("w"), sort_keys=False)
    df = blog.parse(p, as_df=True)
    assert "extra_field" not in df.columns


def test_parse_aggregates_duplicate_rows(tmp_path: Path) -> None:
    p = tmp_path / "log.yaml"
    yaml.safe_dump([_row(call_count=2), _row(call_count=3)], p.open("w"), sort_keys=False)
    df = blog.parse(p, as_df=True)
    assert len(df) == 1
    assert int(df.iloc[0]["call_count"]) == 5


def test_read_handles_parser_error_fallback(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    p = tmp_path / "bad.yaml"
    p.write_text("a: ,\n")

    calls = {"n": 0}
    orig_safe_load = yaml.safe_load

    def _safe_load(x):
        calls["n"] += 1
        if calls["n"] == 1:
            raise yaml.parser.ParserError("ctx", None, "problem", None)
        return orig_safe_load(x)

    monkeypatch.setattr(yaml, "safe_load", _safe_load)
    out = blog.read(p)
    assert out == "a"


def test_update_rejects_unknown_format() -> None:
    with pytest.raises(TypeError, match="Unknown format"):
        blog.update(data=123)


def test_update_rejects_bad_latency_type() -> None:
    with pytest.raises(TypeError, match="latency"):
        blog.update([_row()], latency=1.0)


def test_update_rejects_latency_length_mismatch() -> None:
    with pytest.raises(ValueError, match="lengths must match"):
        blog.update([_row(), _row(M=32)], latency=[1.0])


def test_update_sets_iters_from_latency() -> None:
    out = blog.update([_row()], latency=[50.0], duration=0.01)[0]
    assert out[0]["iters"] == 200
    assert out[0]["cold_iters"] == 200
    assert out[0]["compute_type"] == "c_f32_r"


def test_update_defaults_missing_scale_columns_to_zero() -> None:
    row = _row()
    del row["scaleA"]
    del row["scaleB"]
    out = blog.update([row])[0]
    assert out[0]["scaleA"] == 0
    assert out[0]["scaleB"] == 0


def test_update_keeps_existing_scale_columns() -> None:
    out = blog.update([_row(scaleA=3, scaleB=3)])[0]
    assert out[0]["scaleA"] == 3
    assert out[0]["scaleB"] == 3


def test_update_from_path_returns_output_file_and_writes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    p = tmp_path / "in.yaml"
    p.write_text("[]\n")

    monkeypatch.setattr(blog, "parse", lambda _p: [_row()])
    out = blog.update(str(p))
    assert len(out) == 2
    data, out_file = out
    assert data[0]["iters"] == 100
    assert Path(out_file).is_file()


def test_verify_output_true_and_false_paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    bench_file = tmp_path / "bench.yaml"
    yaml.safe_dump([_row()], bench_file.open("w"), sort_keys=False)

    match_df = pd.DataFrame(
        [
            {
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
        ]
    )

    monkeypatch.setattr(blog.bench.utils, "parse_benchmark_output", lambda _p: match_df)
    assert blog.verify_output(tmp_path / "lat.out", bench_file) is True

    mismatch_df = match_df.copy()
    mismatch_df.loc[0, "m"] = 32
    monkeypatch.setattr(blog.bench.utils, "parse_benchmark_output", lambda _p: mismatch_df)
    assert blog.verify_output(tmp_path / "lat.out", bench_file) is False


def test_verify_output_uses_a_preparsed_frame_without_modifying_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A caller's parsed frame is verified without re-parsing the file or mutating the frame.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        tmp_path: Pytest temporary-directory fixture.

    Returns:
        None.

    Raises:
        AssertionError: If the file is parsed again, or the frame is modified.
    """
    bench_file = tmp_path / "bench.yaml"
    yaml.safe_dump([_row()], bench_file.open("w"), sort_keys=False)

    match_df = pd.DataFrame(
        [
            {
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
                "compute_type": "f32_r",
                "scaleA": 1,
                "scaleB": 1,
            }
        ]
    )

    def _no_parse(_p) -> pd.DataFrame:
        """Fail if the file is parsed again.

        Args:
            _p: Unused path.

        Returns:
            Nothing.

        Raises:
            AssertionError: Always.
        """
        raise AssertionError("verify_output parsed the file instead of the given frame")

    monkeypatch.setattr(blog.bench.utils, "parse_benchmark_output", _no_parse)
    assert blog.verify_output(tmp_path / "lat.out", bench_file, parsed=match_df) is True
    assert match_df["compute_type"].tolist() == ["f32_r"]


def _probe_row(**overrides):
    """Build a row shaped like raw hipblaslt-bench output (parse_benchmark_output)."""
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
        "compute_type": "f32_r",
        "us": 1.0,
    }
    row.update(overrides)
    return row


def test_realign_rows_reorders_to_match_original_order() -> None:
    rows = [
        _row(M=16, N=32, K=64, compute_type="c_f32_r", scaleA=0, scaleB=0),
        _row(M=8, N=8, K=8, compute_type="c_f32_r", scaleA=0, scaleB=0),
    ]
    # probe results arrive in the opposite order to rows (simulating a
    # multi-device run where chunks complete out of dispatch order)
    df = pd.DataFrame([
        _probe_row(m=8, n=8, k=8, us=1.5),
        _probe_row(m=16, n=32, k=64, us=2.5),
    ])

    out = blog.realign_rows(rows, df)
    assert out["us"].tolist() == [2.5, 1.5]


def test_realign_rows_disambiguates_using_extra_field() -> None:
    rows = [
        _row(M=8, N=8, K=8, compute_type="c_f32_r", beta=0.0, scaleA=0, scaleB=0),
        _row(M=8, N=8, K=8, compute_type="c_f32_r", beta=1.0, scaleA=0, scaleB=0),
    ]
    # same GEMM_LOG_FIELDS for both rows; only beta differs, and probe results
    # are also scrambled relative to rows
    df = pd.DataFrame([
        _probe_row(m=8, n=8, k=8, beta=1.0, us=9.0),
        _probe_row(m=8, n=8, k=8, beta=0.0, us=3.0),
    ])

    out = blog.realign_rows(rows, df)
    assert out["us"].tolist() == [3.0, 9.0]


def test_realign_rows_raises_for_irresolvable_duplicates() -> None:
    rows = [
        _row(M=8, N=8, K=8, compute_type="c_f32_r", beta=0.0),
        _row(M=8, N=8, K=8, compute_type="c_f32_r", beta=0.0),
    ]
    df = pd.DataFrame([
        _probe_row(m=8, n=8, k=8, beta=0.0, us=3.0),
        _probe_row(m=8, n=8, k=8, beta=0.0, us=4.0),
    ])

    with pytest.raises(ValueError, match="cannot be"):
        blog.realign_rows(rows, df)


def test_benchmark_forwards_bench_freq_and_device(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    log_file = tmp_path / "log.yaml"
    log_file.write_text("[]\n")

    monkeypatch.setattr(blog, "parse", lambda _p: [_row()])

    called = {}

    def _fake_run(_hip, _bench, _out, **kwargs):
        called["kwargs"] = kwargs
        return pd.DataFrame([{"ok": 1}])

    monkeypatch.setattr(blog.bench, "run", _fake_run)
    out = blog.benchmark(tmp_path / "hip", log_file, tmp_path / "bench", device=3, bench_freq=True)
    assert len(out) == 1
    assert called["kwargs"]["devices"] == [3]
    assert called["kwargs"]["bench_freq"] is True


def test_summarize_keep_thr_zero_skips_benchmark(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    hip = tmp_path / "hip"
    hip.mkdir()
    workload = tmp_path / "w.yaml"
    workload.write_text("[]\n")

    rows = [_row(), _row(M=32)]
    monkeypatch.setattr(blog, "parse", lambda *_a, **_k: rows)
    monkeypatch.setattr(blog, "update", lambda data, **_k: (data,))

    called = {"run": False, "std": False}

    def _never_run(*_a, **_k):
        called["run"] = True
        return pd.DataFrame()

    def _never_std(*_a, **_k):
        called["std"] = True
        return pd.DataFrame()

    monkeypatch.setattr(blog.bench, "run", _never_run)
    monkeypatch.setattr(blog.bench, "standard_benchmark", _never_std)

    summary, uniq = blog.summarize(hip, workload, output_dir=tmp_path / "o", keep_thr=0.0, devices=[0])
    assert len(summary) == 2
    assert len(uniq) == 2
    assert called["run"] is False
    assert called["std"] is False


def test_summarize_adaptive_flag_defaults_true_and_is_forwarded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    hip = tmp_path / "hip"
    (hip / "build/release/device-library").mkdir(parents=True)
    workload = tmp_path / "w.yaml"
    workload.write_text("[]\n")

    monkeypatch.setattr(blog, "parse", lambda *_a, **_k: [_row()])
    seen = []

    def _update(data, **kwargs):
        seen.append(kwargs)
        return (data,)

    monkeypatch.setattr(blog, "update", _update)
    blog.summarize(hip, workload, output_dir=tmp_path / "o", keep_thr=0.0, devices=[0])
    blog.summarize(hip, workload, output_dir=tmp_path / "o", keep_thr=0.0, devices=[0], adaptive=False)
    assert seen[0]["adaptive"] is True
    assert seen[1]["adaptive"] is False


def test_summarize_force_benchmark_runs_even_when_keep_thr_zero(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    hip = tmp_path / "hip"
    (hip / "build/release/device-library").mkdir(parents=True)
    workload = tmp_path / "w.yaml"
    workload.write_text("[]\n")

    rows = [_row(call_count=2)]
    monkeypatch.setattr(blog, "parse", lambda *_a, **_k: rows)
    monkeypatch.setattr(blog, "update", lambda data, **_k: (data,))
    monkeypatch.setattr(blog, "update_lib_source", lambda df, _mt: df)

    called = {"run": False}

    def _run(*_a, **_k):
        called["run"] = True
        return pd.DataFrame(
            [
                {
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
                    "us": 2.0,
                }
            ]
        )

    monkeypatch.setattr(blog.bench, "run", _run)

    summary, uniq = blog.summarize(
        hip,
        workload,
        output_dir=tmp_path / "o",
        keep_thr=0.0,
        devices=[0],
        force_benchmark=True,
    )
    assert called["run"] is True
    assert not summary.empty
    assert len(uniq) == 1
    # with keep_thr=0.0, nothing should be filtered out even though the benchmark path ran
    assert summary["% of total"].iloc[0] == pytest.approx(100.0)


def test_summarize_keep_thr_positive_uses_standard_benchmark(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    hip = tmp_path / "hip"
    (hip / "build/release/device-library").mkdir(parents=True)
    workload = tmp_path / "w.yaml"
    workload.write_text("[]\n")

    rows = [_row()]
    monkeypatch.setattr(blog, "parse", lambda *_a, **_k: rows)
    monkeypatch.setattr(blog, "update", lambda data, **_k: (data,))
    monkeypatch.setattr(blog, "update_lib_source", lambda df, _mt: df.assign(lib_source="x"))

    def _std(*_a, **_k):
        return pd.DataFrame(
            [
                {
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
                    "us": 1.0,
                }
            ]
        )

    monkeypatch.setattr(blog.bench, "standard_benchmark", _std)

    summary, uniq = blog.summarize(
        hip,
        workload,
        output_dir=tmp_path / "o",
        keep_thr=0.1,
        use_standard_benchmark=True,
        devices=[0],
    )
    assert not summary.empty
    assert len(uniq) == 1


def test_summarize_keep_thr_positive_uses_bench_run_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    hip = tmp_path / "hip"
    (hip / "build/release/device-library").mkdir(parents=True)
    workload = tmp_path / "w.yaml"
    workload.write_text("[]\n")

    rows = [_row(call_count=2)]
    monkeypatch.setattr(blog, "parse", lambda *_a, **_k: rows)
    monkeypatch.setattr(blog, "update", lambda data, **_k: (data,))

    called = {"cache": [], "bench_freq": None}

    def _run(*_a, **kwargs):
        called["bench_freq"] = kwargs.get("bench_freq")
        called["cache"].append(kwargs.get("cache"))
        return pd.DataFrame(
            [
                {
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
                    "us": 2.0,
                }
            ]
        )

    monkeypatch.setattr(blog.bench, "run", _run)
    tables = []

    def _update_lib_source(df: pd.DataFrame, match_table: Path) -> pd.DataFrame:
        """Record the MatchTable ``summarize`` annotates with.

        Args:
            df: Summary frame.
            match_table: MatchTable path.

        Returns:
            ``df`` unchanged.

        Raises:
            None.
        """
        tables.append(Path(match_table))
        return df

    monkeypatch.setattr(blog, "update_lib_source", _update_lib_source)

    summary, uniq = blog.summarize(
        hip,
        workload,
        output_dir=tmp_path / "o",
        keep_thr=0.01,
        use_standard_benchmark=False,
        devices=[0],
        bench_freq=True,
        cache=True,
    )
    assert not summary.empty
    assert len(uniq) == 1
    assert called["bench_freq"] is True
    # The run's output records no UID, so summarize re-benchmarked it without
    # the cache before annotating.
    assert called["cache"] == [True, False]

    custom = tmp_path / "custom_matchtable.yaml"
    blog.summarize(
        hip, workload, output_dir=tmp_path / "o2", keep_thr=0.01, devices=[0],
        match_table_path=custom,
    )
    assert tables == [hip / "build/release/device-library/MatchTable.yaml", custom]


@pytest.mark.parametrize(
    "cached_uid, expected_caches",
    [("0u9", [True, False]), ("0u7", [True])],
    ids=["from_another_library", "from_this_library"],
)
def test_summarize_reruns_a_cached_output_from_another_library(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cached_uid: str, expected_caches: list
) -> None:
    """A cached output naming a UID outside the MatchTable is benchmarked again.

    Args:
        monkeypatch: Pytest fixture used to stub the workload and benchmark.
        tmp_path: Temporary directory for the workload, table and outputs.
        cached_uid: The SolutionUID the cached output records.
        expected_caches: The ``cache`` argument of each ``bench.run`` call.

    Returns:
        None.

    Raises:
        AssertionError: If summarize reuses an output from another library,
            or reruns one from this library.
    """
    workload = tmp_path / "w.yaml"
    workload.write_text("[]\n")
    match_table = tmp_path / "MatchTable.yaml"
    match_table.write_text(f"0u7: [{tmp_path / 'srcA' / 'logic.yaml'}, 0]\n")
    monkeypatch.setattr(blog, "parse", lambda *_a, **_k: [_row(call_count=1)])
    monkeypatch.setattr(blog, "update", lambda data, **_k: (data,))
    caches = []

    def _run(*_a, **kwargs):
        """Return the cached measurement, then a fresh one from this library.

        Args:
            *_a: Unused.
            **kwargs: The benchmark options; ``cache`` is recorded.

        Returns:
            The measurement.

        Raises:
            None.
        """
        caches.append(kwargs.get("cache"))
        uid = cached_uid if kwargs.get("cache") else "0u7"
        return pd.DataFrame([dict(_row(), m=16, n=16, k=16, us=2.0, solutionUid=uid)])

    monkeypatch.setattr(blog.bench, "run", _run)

    summary, _ = blog.summarize(
        tmp_path, workload, output_dir=tmp_path / "o", keep_thr=0.01, devices=[0],
        cache=True, match_table_path=match_table,
    )

    assert caches == expected_caches
    assert summary["solutionUid"].tolist() == ["0u7"]
    assert summary["lib_source"].tolist() == ["srcA"]


def test_summarize_ranks_by_time_without_solution_uids_when_not_annotating(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Both a timing-only and an annotating summarize keep a measurement without a UID.

    The annotating default marks it ``NoSolutionUID`` and does not benchmark
    the cache again, since its column of UIDs names nothing outside the table.

    Args:
        monkeypatch: Pytest fixture used to stub the workload and benchmark.
        tmp_path: Temporary directory for the workload and outputs.

    Returns:
        None.

    Raises:
        AssertionError: If either path drops the GEMM or re-benchmarks.
    """
    hip = tmp_path / "hip"
    hip.mkdir()
    workload = tmp_path / "w.yaml"
    workload.write_text("[]\n")
    monkeypatch.setattr(blog, "parse", lambda *_a, **_k: [_row(call_count=2)])
    monkeypatch.setattr(blog, "update", lambda data, **_k: (data,))
    caches = []

    def _run(*_a, **kwargs):
        """Return one measurement that records no SolutionUID.

        Args:
            *_a: Unused.
            **kwargs: The benchmark options; ``cache`` is recorded.

        Returns:
            The measurement.

        Raises:
            None.
        """
        caches.append(kwargs.get("cache"))
        return pd.DataFrame([dict(_row(), m=16, n=16, k=16, us=2.0, solutionUid=None)])

    monkeypatch.setattr(blog.bench, "run", _run)

    summary, uniq = blog.summarize(
        hip, workload, output_dir=tmp_path / "o", keep_thr=0.01, devices=[0], cache=True,
        annotate_sources=False,
    )
    assert len(uniq) == 1
    assert summary["us"].tolist() == [2.0]
    assert "lib_source" not in summary.columns
    assert caches == [True]  # a timing-only summary does not re-benchmark a UID-less cache

    caches.clear()
    table = hip / "build/release/device-library/MatchTable.yaml"
    table.parent.mkdir(parents=True)
    table.write_text("0u7: [/a/default/logic.yaml, 0]\n")
    summary, _ = blog.summarize(
        hip, workload, output_dir=tmp_path / "o2", keep_thr=0.01, devices=[0], cache=True
    )
    assert summary["lib_source"].tolist() == ["NoSolutionUID"]
    assert caches == [True]


def test_summarize_device_alias_overrides_devices(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    hip = tmp_path / "hip"
    hip.mkdir()
    workload = tmp_path / "w.yaml"
    workload.write_text("[]\n")

    rows = [_row()]
    monkeypatch.setattr(blog, "parse", lambda *_a, **_k: rows)
    monkeypatch.setattr(blog, "update", lambda data, **_k: (data,))

    devices_seen = {}

    def _parse_devices(dev):
        devices_seen["value"] = list(dev)
        return list(dev)

    monkeypatch.setattr(blog, "parse_devices", _parse_devices)
    blog.summarize(hip, workload, output_dir=tmp_path / "o", keep_thr=0.0, devices=[0, 1], device=2)
    assert devices_seen["value"] == [2]


def test_adaptive_fields_defaults_scale_with_measure_time() -> None:
    f = blog.adaptive_fields(500.0)
    assert f["adaptive"] is True
    assert f["measure_time"] == pytest.approx(500.0)
    assert f["warmup_time"] == pytest.approx(200.0)
    assert f["max_measure_time"] == pytest.approx(2000.0)
    assert f["sample_time"] == pytest.approx(1.0)
    assert f["noise_threshold"] == 0.005
    assert f["min_iters"] == 20
    assert f["max_iters"] == 10000
    assert (f["stability_threshold"], f["stability_window"], f["stability_interval"]) == (0.05, 32, 16)
    assert set(f) == set(blog.ADAPTIVE_ROW_KEYS) | {"noise_threshold"}

    g = blog.adaptive_fields(100.0)
    assert g["measure_time"] == pytest.approx(100.0)
    assert g["warmup_time"] == pytest.approx(40.0)
    assert g["max_measure_time"] == pytest.approx(400.0)
    assert g["sample_time"] == pytest.approx(0.2)
    assert g["noise_threshold"] == f["noise_threshold"]


@pytest.mark.parametrize("kwargs", [{"measure_time_ms": 0.0}, {"measure_time_ms": -1.0}])
def test_adaptive_fields_rejects_non_positive_measure_time(kwargs) -> None:
    with pytest.raises(ValueError):
        blog.adaptive_fields(kwargs["measure_time_ms"])


def test_adaptive_fields_rejects_non_positive_min_samples() -> None:
    with pytest.raises(ValueError):
        blog.adaptive_fields(500.0, min_samples=0)


def test_update_adaptive_by_default_uses_duration() -> None:
    out = blog.update([_row()], duration=0.5)[0]
    assert out[0]["adaptive"] is True
    assert out[0]["measure_time"] == pytest.approx(500.0)
    assert out[0]["sample_time"] == pytest.approx(1.0)
    assert out[0]["warmup_time"] == pytest.approx(200.0)
    assert out[0]["max_measure_time"] == pytest.approx(2000.0)


def test_update_adaptive_still_scales_iters_from_latency() -> None:
    out = blog.update([_row()], latency=[50.0], duration=0.01)[0]
    assert out[0]["adaptive"] is True
    assert out[0]["iters"] == 200
    assert out[0]["cold_iters"] == 200


def test_update_non_adaptive_has_no_adaptive_keys() -> None:
    out = blog.update([_row()], latency=[50.0], duration=0.01, adaptive=False)[0]
    for key in blog.ADAPTIVE_ROW_KEYS:
        assert key not in out[0]
    assert out[0]["iters"] == 200


def test_update_replaces_existing_adaptive_keys() -> None:
    row = _row(adaptive=True, measure_time=1.0, noise_threshold=0.5, min_iters=3)
    adaptive = blog.update([dict(row)], duration=0.2)[0][0]
    assert adaptive["measure_time"] == pytest.approx(200.0)
    assert adaptive["noise_threshold"] == 0.005
    assert adaptive["min_iters"] == 20
    fixed = blog.update([dict(row)], duration=0.2, adaptive=False)[0][0]
    for key in blog.ADAPTIVE_ROW_KEYS:
        assert key not in fixed


def test_update_adaptive_rejects_non_positive_duration() -> None:
    with pytest.raises(ValueError):
        blog.update([_row()], duration=0.0)
