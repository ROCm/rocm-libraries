# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Sizes without a solution in the shipped library (e.g. MXFP8 1020 with swizzled A).

hipblaslt-bench prints "NO solution found" for them and exits 0, so the reference
output has no result block. geko keeps the tuned winner of such a size without an uplift.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from geko.bench import bench as bcore
from geko.bench import log as blog
from geko.bench import utils as butils
from geko.constants import GEMM_FIELDS, PERF_FIELDS
from geko.optim import _metrics as metrics
from geko.optim import optim as ocore

# Copied from a real hipblaslt-bench reference run of two swizzled 1020 sizes.
NO_SOLUTION_OUTPUT = """\
hipBLASLt version: 100501
hipBLASLt git version: f3dbba8921b
Query device success: there are 1 devices. (Target device ID is 0)
Device ID 0 : AMD Instinct MI355X gfx950:sramecc+:xnack- (PCI Chip ID: 0x75a3)
with 309.2 GB memory, max. SCLK 2400 MHz, max. MCLK 1900 MHz, compute capability 9.5
maxGridDimX 2147483647, sharedMemPerBlock 163.8 KB, maxThreadsPerBlock 1024, warpSize 64

Rotating buffer 512 MiB. Needed Size: 5 MiB. Needed block count: 87
error: NO solution found! at /hipblaslt/clients/common/include/testing_matmul.hpp:6873
Rotating buffer 512 MiB. Needed Size: 6 MiB. Needed block count: 83
error: NO solution found! at /hipblaslt/clients/common/include/testing_matmul.hpp:6873
"""

HEADER = "[0]:transA,transB,batch_count,m,n,k,a_type,b_type,c_type,d_type,compute_type,hipblaslt-Gflops,hipblaslt-GB/s,us"
NO_SOLUTION_LINE = "error: NO solution found! at /hipblaslt/clients/common/include/testing_matmul.hpp:6873"


def _result_block(m: int, us: float, kernel: str = "k0") -> str:
    return (
        f"Is supported 1 / Total solutions: 1\n{HEADER}\n"
        f"N,N,1,{m},16,16,f16_r,f16_r,f16_r,f16_r,c_f32_r,1.0,1.0,{us}\n"
        f"--Solution index: 7\n--Solution name: s0\n--kernel name: {kernel}\n"
    )


def _write(tmp_path: Path, text: str) -> Path:
    f = tmp_path / "a.out"
    f.write_text(text)
    return f


def test_parse_no_solution_output_is_empty_frame_with_columns(tmp_path: Path) -> None:
    df = butils.parse_benchmark_output(_write(tmp_path, NO_SOLUTION_OUTPUT))
    assert df.empty
    assert df.attrs["no_solution_count"] == 2
    expected = set(GEMM_FIELDS) | set(PERF_FIELDS) | {"kernel", "solution", "solutionIdx"}
    assert expected <= set(df.columns)


def test_parse_malformed_output_still_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="correct format"):
        butils.parse_benchmark_output(_write(tmp_path, "Rotating buffer 512 MiB\nsegfault\n"))
    with pytest.raises(ValueError, match="correct format"):
        butils.parse_benchmark_output(_write(tmp_path, ""))


def test_parse_partial_output_keeps_the_sizes_with_results(tmp_path: Path) -> None:
    text = (
        "Rotating buffer 1\n" + _result_block(16, 10.0, "kA")
        + "Rotating buffer 2\n" + NO_SOLUTION_LINE + "\n"
        + "Rotating buffer 3\n" + _result_block(48, 30.0, "kC")
    )
    df = butils.parse_benchmark_output(_write(tmp_path, text))
    assert df.attrs["no_solution_count"] == 1
    assert df["m"].tolist() == [16, 48]
    assert df["us"].tolist() == [10.0, 30.0]
    assert df["kernel"].tolist() == ["kA", "kC"]
    assert df["solutionIdx"].astype(int).tolist() == [7, 7]


def test_parse_chunks_joined_by_the_multi_device_path_count_every_message(tmp_path: Path) -> None:
    """bench.run joins the chunk outputs into one file before parsing."""
    text = "\n".join([NO_SOLUTION_OUTPUT, _result_block(16, 10.0) + NO_SOLUTION_LINE + "\n"])
    df = butils.parse_benchmark_output(_write(tmp_path, text))
    assert df.attrs["no_solution_count"] == 3
    assert df["m"].tolist() == [16]


def test_parse_output_without_message_has_zero_count(tmp_path: Path) -> None:
    df = butils.parse_benchmark_output(_write(tmp_path, _result_block(16, 10.0)))
    assert df.attrs["no_solution_count"] == 0


def test_verify_output_is_false_for_no_solution_output(tmp_path: Path) -> None:
    """The cache is not used for it, so the reference of such sizes is benchmarked again."""
    bench_file = tmp_path / "bench.yaml"
    bench_file.write_text("[]\n")
    assert not blog.verify_output(_write(tmp_path, NO_SOLUTION_OUTPUT), bench_file)


def test_parse_result_followed_by_no_solution_keeps_the_row(tmp_path: Path) -> None:
    text = _result_block(16, 10.0) + "Rotating buffer 2\n" + NO_SOLUTION_LINE + "\n"
    df = butils.parse_benchmark_output(_write(tmp_path, text))
    assert df["m"].tolist() == [16]
    assert df["kernel"].tolist() == ["k0"]


# compare()-level behaviour of the reference/tuned merge.

def _result_row(is_tuned: bool, m: int = 16, **extra) -> dict:
    return {
        "transA": "N", "transB": "N", "batch_count": 1, "m": m, "n": 16, "k": 16,
        "a_type": "f16_r", "b_type": "f16_r", "c_type": "f16_r", "d_type": "f16_r",
        "compute_type": "f32_r", "scaleA": 1, "scaleB": 1, "swizzle_a": 0, "swizzle_b": 0,
        "hipblaslt-Gflops": 1.0, "hipblaslt-GB/s": 2.0,
        "us": 5.0 if is_tuned else 10.0,
        "kernel": "kt" if is_tuned else "kr", "solution": "s", "solutionIdx": 7,
        **extra,
    }


def _compare(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, reference: pd.DataFrame, tuned: pd.DataFrame):
    return _compare_libs(monkeypatch, tmp_path, {"libA": (reference, tuned)})


def _compare_libs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, frames: dict):
    """Run compare() on libraries whose reference and tuned outputs are frames[name] = (ref, tuned)."""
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

    def _fake_run(_h, bench_file, _o, custom_lib_dir=None, **_k):
        ref, tuned = frames[Path(bench_file).stem.split("_bench")[0]]
        return (tuned if custom_lib_dir is not None else ref).copy()

    monkeypatch.setattr(bcore.library, "load_collection", lambda _p: [_Lib(n) for n in frames])
    monkeypatch.setattr(bcore.library.operations, "create", lambda *_a, **_k: None)
    monkeypatch.setattr(bcore, "update_lib_source", lambda df, _m: df.assign(lib_source="default"))
    monkeypatch.setattr(bcore, "run", _fake_run)
    return bcore.compare(
        hip, lib_dir, custom_lib_dir=custom, benchmark_dir=tmp_path / "bench", verify=False, devices=[0]
    )


def _no_solution_frame(tmp_path: Path) -> pd.DataFrame:
    return butils.parse_benchmark_output(_write(tmp_path, NO_SOLUTION_OUTPUT))


def test_compare_size_without_reference_gets_infinite_ratio(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    tuned = pd.DataFrame([_result_row(True)])
    with caplog.at_level("WARNING", logger="GEKO"):
        out = _compare(monkeypatch, tmp_path, _no_solution_frame(tmp_path), tuned)
    assert len(out) == 1
    assert np.isnan(out.iloc[0]["us_reference"])
    assert out.iloc[0]["ratio"] == np.inf
    assert out.iloc[0]["us_tuned"] == 5.0
    assert out.iloc[0]["kernel_tuned"] == "kt"
    assert out.iloc[0]["lib"] == "libA.yaml"
    assert "1 of 1 GEMMs have no reference solution in the shipped library" in caplog.text


def test_compare_mixed_sizes_keep_exact_ratio_for_the_ones_with_reference(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    reference = pd.DataFrame([_result_row(False, m=16)])
    reference.attrs["no_solution_count"] = 1
    tuned = pd.DataFrame([_result_row(True, m=32), _result_row(True, m=16)])
    out = _compare(monkeypatch, tmp_path, reference, tuned).sort_values("m").reset_index(drop=True)
    assert out["m"].tolist() == [16, 32]
    assert out.loc[0, "ratio"] == pytest.approx(2.0)
    assert out.loc[0, "us_reference"] == 10.0
    assert out.loc[0, "kernel_reference"] == "kr"
    assert np.isnan(out.loc[1, "us_reference"])
    assert out.loc[1, "ratio"] == np.inf
    assert out["lib"].tolist() == ["libA.yaml", "libA.yaml"]


def test_compare_partial_reference_without_no_solution_message_raises(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A crashed reference run that lost a size must not pass as a no-solution size."""
    reference = pd.DataFrame([_result_row(False, m=16)])
    tuned = pd.DataFrame([_result_row(True, m=16), _result_row(True, m=32)])
    with pytest.raises(ValueError, match="reference run is incomplete"):
        _compare(monkeypatch, tmp_path, reference, tuned)


def test_compare_more_sizes_without_reference_than_reported_raises(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    tuned = pd.DataFrame([_result_row(True, m=m) for m in (16, 32, 48)])
    with pytest.raises(ValueError, match="3 tuned GEMMs have no reference row"):
        _compare(monkeypatch, tmp_path, _no_solution_frame(tmp_path), tuned)


def test_compare_as_many_sizes_without_reference_as_reported_passes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    tuned = pd.DataFrame([_result_row(True, m=16), _result_row(True, m=32)])
    out = _compare(monkeypatch, tmp_path, _no_solution_frame(tmp_path), tuned)
    assert out["m"].tolist() == [16, 32]
    assert (out["ratio"] == np.inf).all()


def test_compare_one_library_without_reference_and_another_with(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The multi-library case: one reference output is empty, the other is not."""
    no_solution = _no_solution_frame(tmp_path)
    frames = {
        "libA": (no_solution, pd.DataFrame([_result_row(True, m=16), _result_row(True, m=32)])),
        "libB": (pd.DataFrame([_result_row(False, m=48)]), pd.DataFrame([_result_row(True, m=48)])),
    }
    out = _compare_libs(monkeypatch, tmp_path, frames).sort_values("m").reset_index(drop=True)
    assert out["m"].tolist() == [16, 32, 48]
    assert out["lib"].tolist() == ["libA.yaml", "libA.yaml", "libB.yaml"]
    assert out["ratio"].tolist() == [np.inf, np.inf, pytest.approx(2.0)]


def test_compare_key_mismatch_with_reference_still_raises(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The reference GEMM is present in both runs, only a result column leaks into the keys."""
    reference = pd.DataFrame([_result_row(False, m=16, new_metric=1.0)])
    tuned = pd.DataFrame([_result_row(True, m=16, new_metric=2.0), _result_row(True, m=32, new_metric=2.0)])
    with pytest.raises(ValueError, match=r"UNIQ_COLS.*new_metric"):
        _compare(monkeypatch, tmp_path, reference, tuned)


def test_compare_reference_for_other_gemms_than_tuned_raises(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    reference = pd.DataFrame([_result_row(False, m=16)])
    tuned = pd.DataFrame([_result_row(True, m=32)])
    with pytest.raises(ValueError, match="kept 0 of 1 rows, no tuned row matches"):
        _compare(monkeypatch, tmp_path, reference, tuned)


def test_compare_tuned_library_without_solution_raises(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="tuned library has no solution"):
        _compare(monkeypatch, tmp_path, pd.DataFrame([_result_row(False)]), _no_solution_frame(tmp_path))


# optim.analyze and metrics with sizes that have no reference.

_KERNEL_TUNED = "Cijk_x_MT64x64x256_MI16x16x1_y"
_KERNEL_REF = "Cijk_x_MT32x32x128_MI16x16x1_y"


def _compared_rows(with_reference: bool, without_reference: bool) -> pd.DataFrame:
    """Rows shaped like compare() output: one 1.25x winner and one winner without a reference."""
    rows = []
    if with_reference:
        rows.append({**_result_row(True, m=16), "kernel_reference": _KERNEL_REF, "us_reference": 10.0,
                     "kernel_tuned": _KERNEL_TUNED, "us_tuned": 8.0, "ratio": 1.25, "lib": "libA.yaml"})
    if without_reference:
        rows.append({**_result_row(True, m=32), "kernel_reference": np.nan, "us_reference": np.nan,
                     "kernel_tuned": _KERNEL_TUNED, "us_tuned": 8.0, "ratio": np.inf, "lib": "libA.yaml"})
    df = pd.DataFrame(rows)
    return df.drop(columns=[c for c in ("us", "kernel", "solution", "solutionIdx", "hipblaslt-Gflops", "hipblaslt-GB/s")])


def _summary_csv(tmp_path: Path, sizes: list[int], with_pct: bool = True) -> Path:
    rows = []
    for m in sizes:
        row = {c: _result_row(True, m=m)[c] for c in GEMM_FIELDS}
        row["call_count"] = 1
        if with_pct:
            row["% of total"] = 100.0 / len(sizes)
        rows.append(row)
    path = tmp_path / "summary.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _analyze(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, df: pd.DataFrame, summary: Path):
    monkeypatch.setattr(ocore, "parse_devices", lambda d: list(d))
    monkeypatch.setattr(ocore.bench, "compare", lambda *_a, **_k: df.copy())
    return ocore.analyze(
        tmp_path / "hip", tmp_path / "libs", tmp_path / "o", verify=False, log_summary=summary
    )


def test_analyze_keeps_winner_without_reference_and_metrics_ignore_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    summary = _summary_csv(tmp_path, [16, 32])
    final, full = _analyze(monkeypatch, tmp_path, _compared_rows(True, True), summary)

    assert sorted(final["m"].tolist()) == [16, 32]
    assert full.set_index("m")["winner"].to_dict() == {16: "tuned", 32: "tuned"}
    kept = pd.read_csv(tmp_path / "o/final_results.csv")
    assert sorted(kept["m"].tolist()) == [16, 32]

    stats = pd.read_json(tmp_path / "o/metrics.json", typ="series")
    kept_stats = stats["uplift_kept"]
    assert kept_stats["mean_uplift_pct"] == pytest.approx(25.0)
    assert kept_stats["geomean_uplift_pct"] == pytest.approx(25.0)
    assert stats["counts"]["n_kept"] == 2
    e2e = stats["e2e"]
    assert e2e["e2e_uplift_pct"] == pytest.approx(50.0 * (1 - 1 / 1.25))
    assert e2e["coverage_pct"] == pytest.approx(50.0)
    assert np.isfinite(e2e["e2e_us_saved_per_iter"])

    raw = pd.read_csv(tmp_path / "o/raw_results.csv").set_index("m")
    assert np.isnan(raw.loc[32, "uplift_pct"])
    assert np.isnan(raw.loc[32, "weighted_uplift_contribution_pct"])
    assert raw.loc[16, "weighted_uplift_contribution_pct"] == pytest.approx(10.0)


def test_analyze_with_no_reference_for_any_size_does_not_crash(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Without '% of total' the weights would be inferred from the reference times, which are all missing.
    summary = _summary_csv(tmp_path, [32], with_pct=False)
    final, full = _analyze(monkeypatch, tmp_path, _compared_rows(False, True), summary)

    assert final["m"].tolist() == [32]
    assert full["winner"].tolist() == ["tuned"]
    stats = pd.read_json(tmp_path / "o/metrics.json", typ="series")
    assert stats["counts"]["n_kept"] == 1
    assert stats["uplift_kept"]["mean_uplift_pct"] is None
    assert stats["uplift_kept"]["geomean_uplift_pct"] is None
    assert not stats["e2e"]


def test_summarize_all_without_reference_has_no_uplift_stats() -> None:
    final = metrics.enrich(_compared_rows(False, True))
    stats = metrics.summarize(df_raw=final, df_final=final, verify=False)
    assert stats["uplift_kept"]["mean_uplift_pct"] is None
    assert stats["uplift_all_attempted"]["geomean_uplift_pct"] is None
    assert stats["per_dtype_layout"]["f16_r_NN"]["max_uplift_pct"] is None
    assert stats["counts"]["n_kept"] == 1
