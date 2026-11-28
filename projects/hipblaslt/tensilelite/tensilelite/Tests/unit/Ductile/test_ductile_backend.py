# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import csv
import functools
import os
import types

import numpy as np
import pytest

import tensilelite.backends.ductile_backend as ductile_backend_mod
from tensilelite.backends.ductile_backend import DuctileBackend

pytestmark = pytest.mark.unit


def _write_csv(path, data: dict):
    """Write a dict of {col_name: [values]} as a CSV file."""
    cols = list(data.keys())
    rows = zip(*data.values())
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(cols)
        writer.writerows(rows)


def _fake_solution(name):
    return types.SimpleNamespace(name=name)


def _raise_runtime(msg):
    raise RuntimeError(msg)


class _FakeFactory:
    @staticmethod
    def get(*args, **kwargs):
        return object()


class _FakeMutation:
    def __init__(self, *args, **kwargs):
        pass


class _FakeMating:
    def __init__(self, *args, **kwargs):
        pass


class _FakeSearchSpace:
    def __init__(self, *args, **kwargs):
        pass


class _FakeKernelWriter:
    def __init__(self, *args, **kwargs):
        pass

    def _initKernel(self, *args, **kwargs):
        pass


def _tdm_state(fuse, waves, hintA, hintB):
    return {
        "TDMFuse": fuse, "TDMInst": 3, "TDMSplit": False, "UseSubtileImpl": False,
        "enableTDMA": True, "enableTDMB": True, "NumWaves": waves,
        "ProblemType": {"MXBlockA": 32, "MXBlockB": 32},
        "TemporalHintA": hintA, "TemporalHintB": hintB,
    }


@pytest.mark.parametrize("fuse, waves, hintA, hintB, valid", [
    (0, 4, 0, 1, False),
    (0, 4, 1, 0, False),
    (0, 4, 1, 1, True),
    (0, 1, 0, 1, True),
    (1, 4, 0, 1, True),
    (3, 4, 1, 0, True),
])
def test_validate_solution_drops_a_renamed_equal_hint_kernel(monkeypatch, fuse, waves, hintA, hintB, valid):
    """A disagreeing TemporalHintA/B pair on a load A and B share only renames the
    TemporalHintA=TemporalHintB=0 kernel, so the GA treats it as invalid and redraws."""
    state = _tdm_state(fuse, waves, hintA, hintB)
    monkeypatch.setattr(ductile_backend_mod, "_generate_single_solution_with_groups", lambda *a, **k: state)
    monkeypatch.setattr(ductile_backend_mod, "KernelWriterAssembly", _FakeKernelWriter)
    assert ductile_backend_mod._validate_solution(None, {}, None, None, {}, {}) is valid


def _base_ductile_merged_config():
    return {
        "max_iters": 4,
        "selection": {"name": "tournament", "tournament": {"k": 2}, "common": {}},
        "crossover": {"name": "ux", "common": {}},
        "mutation": {"prob": 0.2},
        "survival": {"name": "fitness"},
        "pop_size": 4,
        "n_gen": 1,
        "soo": False,
        "period": 0,
        "tol": 0.0,
        "div_thr": 0.5,
        "seed": 1,
        "verbose": 0,
        "weights": None,
        "weight_beta": 0.25,
        "n_elements_to_validate": 0,
    }


def test_read_and_validate_scores_csv_success(monkeypatch, tmp_path):
    csv_path = tmp_path / "scores.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sol0", "sol1", "other"])
        writer.writerow([10.5, 20.25, 1])
        writer.writerow([11.5, 21.25, 2])

    monkeypatch.setattr(ductile_backend_mod, "printExit", _raise_runtime)

    scores = ductile_backend_mod._read_and_validate_scores_csv(str(csv_path), ["sol0", "sol1"])

    assert isinstance(scores, np.ndarray)
    assert scores.dtype == np.float32
    assert scores.shape == (2, 2)
    assert np.allclose(scores, np.array([[10.5, 20.25], [11.5, 21.25]], dtype=np.float32))


def test_read_and_validate_scores_csv_empty_file(monkeypatch, tmp_path):
    csv_path = tmp_path / "scores.csv"
    csv_path.write_text("", encoding="utf-8")

    monkeypatch.setattr(ductile_backend_mod, "printExit", _raise_runtime)

    with pytest.raises(RuntimeError, match="Empty CSV results file"):
        ductile_backend_mod._read_and_validate_scores_csv(str(csv_path), ["sol0"])


def test_read_and_validate_scores_csv_missing_header_row(monkeypatch, tmp_path):
    csv_path = tmp_path / "scores.csv"
    csv_path.write_text("\n", encoding="utf-8")

    monkeypatch.setattr(ductile_backend_mod, "printExit", _raise_runtime)

    with pytest.raises(RuntimeError, match="Missing CSV header row"):
        ductile_backend_mod._read_and_validate_scores_csv(str(csv_path), ["sol0"])


def test_read_and_validate_scores_csv_missing_expected_column(monkeypatch, tmp_path):
    csv_path = tmp_path / "scores.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sol0"])
        writer.writerow([10.0])

    monkeypatch.setattr(ductile_backend_mod, "printExit", _raise_runtime)

    with pytest.raises(RuntimeError, match="Missing expected result column"):
        ductile_backend_mod._read_and_validate_scores_csv(str(csv_path), ["sol0", "sol1"])


def test_read_and_validate_scores_csv_short_row(monkeypatch, tmp_path):
    csv_path = tmp_path / "scores.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sol0", "sol1"])
        writer.writerow([10.0])

    monkeypatch.setattr(ductile_backend_mod, "printExit", _raise_runtime)

    with pytest.raises(RuntimeError, match="Malformed CSV row"):
        ductile_backend_mod._read_and_validate_scores_csv(str(csv_path), ["sol0", "sol1"])


def test_read_and_validate_scores_csv_non_float(monkeypatch, tmp_path):
    csv_path = tmp_path / "scores.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sol0"])
        writer.writerow(["not-a-float"])

    monkeypatch.setattr(ductile_backend_mod, "printExit", _raise_runtime)

    with pytest.raises(RuntimeError, match="Non-float result value"):
        ductile_backend_mod._read_and_validate_scores_csv(str(csv_path), ["sol0"])


def test_read_and_validate_scores_csv_no_data_rows(monkeypatch, tmp_path):
    csv_path = tmp_path / "scores.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sol0"])

    monkeypatch.setattr(ductile_backend_mod, "printExit", _raise_runtime)

    with pytest.raises(RuntimeError, match="No data rows found"):
        ductile_backend_mod._read_and_validate_scores_csv(str(csv_path), ["sol0"])


def _make_benchmark_config(tmp_path):
    benchmark_step = types.SimpleNamespace(
        forkParams={"DepthU": [32, 64], "SourceSwap": [0, 1]},
        paramGroups=[],
        constantParams={},
    )

    return {
        "forkParametersEnabled": True,
        "problemType": types.SimpleNamespace(state={}),
        "assembler": object(),
        "debugConfig": types.SimpleNamespace(splitGSU=False),
        "isaInfoMap": {"gfx942": {}},
        "benchmarkStep": benchmark_step,
        "sourcePath": str(tmp_path / "source"),
        "rootPath": str(tmp_path),
        "configName": "ductile-eval",
        "benchmarkStepIdx": 0,
        "totalBenchmarkSteps": 1,
    }


def _patch_ductile_backend_primitives(monkeypatch, merged_config):
    monkeypatch.setattr("tensilelite.backends.ductile_backend.SearchSpace", _FakeSearchSpace)
    monkeypatch.setattr("tensilelite.backends.ductile_backend.Selection", _FakeFactory)
    monkeypatch.setattr("tensilelite.backends.ductile_backend.Crossover", _FakeFactory)
    monkeypatch.setattr("tensilelite.backends.ductile_backend.Survival", _FakeFactory)
    monkeypatch.setattr("tensilelite.backends.ductile_backend.Mutation", _FakeMutation)
    monkeypatch.setattr("tensilelite.backends.ductile_backend.Mating", _FakeMating)
    monkeypatch.setattr("tensilelite.backends.ductile_backend.ductile_config.update", lambda _cfg: merged_config)
    monkeypatch.setattr(
        "tensilelite.backends.ductile_backend.ductile_config.populate",
        lambda _cfg, name: {"name": _cfg[name]["name"]},
    )
    monkeypatch.setattr(
        "tensilelite.backends.ductile_backend.getSolutionNameMin",
        lambda solution, _splitgsu: getattr(solution, "name", f"Cijk_{solution.solIdx}"),
    )


def test_ductile_backend_evaluate_missing_results_file_exits(monkeypatch, tmp_path):
    class FakeGA:
        def __init__(self, *args, **kwargs):
            self._evaluate = kwargs["evaluate"]

        def optimize(self):
            self._evaluate([{"a": 0}, {"a": 1}])
            return [{"a": 0}], np.array([1.0], dtype=np.float32)

        def evaluate(self, _best):
            return np.array([1.0], dtype=np.float32)

    monkeypatch.setattr("tensilelite.backends.ductile_backend.GeneticAlgorithm", FakeGA)
    monkeypatch.setattr(
        "tensilelite.backends.ductile_backend._generate_ga_solutions",
        lambda *_args, **_kwargs: [types.SimpleNamespace(), types.SimpleNamespace()],
    )
    monkeypatch.setattr(
        "tensilelite.backends.ductile_backend.printExit",
        lambda msg: (_ for _ in ()).throw(RuntimeError(msg)),
    )
    _patch_ductile_backend_primitives(monkeypatch, _base_ductile_merged_config())

    backend = DuctileBackend()
    with pytest.raises(RuntimeError, match="Expected results file does not exist"):
        backend.run(
            {},
            _make_benchmark_config(tmp_path),
            lambda *_args, **_kwargs: (str(tmp_path / "missing.csv"), 0),
        )


@pytest.mark.parametrize("configured_auto_pop_size", [None, True, False])
def test_ductile_backend_forwards_auto_pop_size_to_ga(monkeypatch, tmp_path, configured_auto_pop_size):
    """DuctileBackend must forward merged_config['auto_pop_size'] to GeneticAlgorithm,
    defaulting to True when the key is absent from the merged config."""
    captured = {}

    class FakeGA:
        def __init__(self, *args, **kwargs):
            captured["auto_pop_size"] = kwargs["auto_pop_size"]
            self._evaluate = kwargs["evaluate"]

        def optimize(self):
            self._evaluate([{"a": 0}, {"a": 1}])
            return [{"a": 0}], np.array([1.0], dtype=np.float32)

        def evaluate(self, _best):
            return np.array([1.0], dtype=np.float32)

    monkeypatch.setattr("tensilelite.backends.ductile_backend.GeneticAlgorithm", FakeGA)
    monkeypatch.setattr(
        "tensilelite.backends.ductile_backend._generate_ga_solutions",
        lambda *_args, **_kwargs: [types.SimpleNamespace(), types.SimpleNamespace()],
    )
    monkeypatch.setattr(
        "tensilelite.backends.ductile_backend.printExit",
        lambda msg: (_ for _ in ()).throw(RuntimeError(msg)),
    )

    merged_config = _base_ductile_merged_config()
    if configured_auto_pop_size is None:
        merged_config.pop("auto_pop_size", None)
        expected = True
    else:
        merged_config["auto_pop_size"] = configured_auto_pop_size
        expected = configured_auto_pop_size
    _patch_ductile_backend_primitives(monkeypatch, merged_config)

    backend = DuctileBackend()
    with pytest.raises(RuntimeError, match="Expected results file does not exist"):
        backend.run(
            {},
            _make_benchmark_config(tmp_path),
            lambda *_args, **_kwargs: (str(tmp_path / "missing.csv"), 0),
        )

    assert captured["auto_pop_size"] is expected


def test_ductile_backend_forwards_on_generation_end_callback_to_ga(monkeypatch, tmp_path):
    """DuctileBackend must forward a callable on_generation_end to GeneticAlgorithm."""
    captured = {}

    class FakeGA:
        def __init__(self, *args, **kwargs):
            captured["on_generation_end"] = kwargs["on_generation_end"]
            self._evaluate = kwargs["evaluate"]

        def optimize(self):
            self._evaluate([{"a": 0}, {"a": 1}])
            return [{"a": 0}], np.array([1.0], dtype=np.float32)

        def evaluate(self, _best):
            return np.array([1.0], dtype=np.float32)

    monkeypatch.setattr("tensilelite.backends.ductile_backend.GeneticAlgorithm", FakeGA)
    monkeypatch.setattr(
        "tensilelite.backends.ductile_backend._generate_ga_solutions",
        lambda *_args, **_kwargs: [types.SimpleNamespace(), types.SimpleNamespace()],
    )
    monkeypatch.setattr(
        "tensilelite.backends.ductile_backend.printExit",
        lambda msg: (_ for _ in ()).throw(RuntimeError(msg)),
    )
    _patch_ductile_backend_primitives(monkeypatch, _base_ductile_merged_config())

    backend = DuctileBackend()
    with pytest.raises(RuntimeError, match="Expected results file does not exist"):
        backend.run(
            {},
            _make_benchmark_config(tmp_path),
            lambda *_args, **_kwargs: (str(tmp_path / "missing.csv"), 0),
        )

    assert callable(captured["on_generation_end"])


def test_save_iteration_csv_copies_results_into_ga_iters_dir(monkeypatch, tmp_path):
    """The on_generation_end callback must copy the most recent benchmark results CSV
    into <rootPath>/2_BenchmarkData/GA_iters, named after the results file's group
    directory and the generation number."""
    group_dir = tmp_path / "my-problem-group" / "0"
    group_dir.mkdir(parents=True, exist_ok=True)
    csv_path = group_dir / "results.csv"
    _write_csv(csv_path, {"sol0": [10.0, 11.0], "sol1": [20.0, 21.0]})

    captured = {}

    class FakeGA:
        def __init__(self, *args, **kwargs):
            captured["on_generation_end"] = kwargs["on_generation_end"]
            self._evaluate = kwargs["evaluate"]

        def optimize(self):
            self._evaluate([{"a": 0}, {"a": 1}])
            # Simulate GeneticAlgorithm invoking the callback after a generation.
            captured["on_generation_end"](1)
            return [{"a": 0}], np.array([1.0], dtype=np.float32)

        def evaluate(self, _best):
            return np.array([1.0], dtype=np.float32)

    monkeypatch.setattr("tensilelite.backends.ductile_backend.GeneticAlgorithm", FakeGA)
    monkeypatch.setattr(
        "tensilelite.backends.ductile_backend._generate_ga_solutions",
        lambda *_args, **_kwargs: [_fake_solution("sol0"), _fake_solution("sol1")],
    )
    monkeypatch.setattr(
        "tensilelite.backends.ductile_backend.getSolutionNameMin",
        lambda solution, _splitgsu: solution.name,
    )
    _patch_ductile_backend_primitives(monkeypatch, _base_ductile_merged_config())

    backend = DuctileBackend()
    backend.run({}, _make_benchmark_config(tmp_path), lambda *_args, **_kwargs: (str(csv_path), 0))

    copied_path = tmp_path / "2_BenchmarkData" / "GA_iters" / "my-problem-group_iter1.csv"
    assert copied_path.is_file()
    with open(copied_path, newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["sol0", "sol1"]


def test_save_iteration_csv_noop_when_no_results_file_yet(monkeypatch, tmp_path):
    """The callback must not raise or create any directory if no benchmark has
    completed yet (results file is None)."""
    captured = {}

    class FakeGA:
        def __init__(self, *args, **kwargs):
            captured["on_generation_end"] = kwargs["on_generation_end"]
            self._evaluate = kwargs["evaluate"]

        def optimize(self):
            # Invoke the callback before any evaluation has happened.
            captured["on_generation_end"](1)
            return [{"a": 0}], np.array([1.0], dtype=np.float32)

        def evaluate(self, _best):
            return np.array([1.0], dtype=np.float32)

    monkeypatch.setattr("tensilelite.backends.ductile_backend.GeneticAlgorithm", FakeGA)
    monkeypatch.setattr(
        "tensilelite.backends.ductile_backend._generate_ga_solutions",
        lambda *_args, **_kwargs: [types.SimpleNamespace(), types.SimpleNamespace()],
    )
    _patch_ductile_backend_primitives(monkeypatch, _base_ductile_merged_config())

    backend = DuctileBackend()
    backend.run({}, _make_benchmark_config(tmp_path), lambda *_args, **_kwargs: (str(tmp_path / "missing.csv"), 0))

    assert not (tmp_path / "2_BenchmarkData").exists()


def test_ductile_backend_evaluate_column_mismatch_exits(monkeypatch, tmp_path):
    csv_path = tmp_path / "results.csv"
    _write_csv(csv_path, {"sol0": [10.0, 11.0]})

    class FakeGA:
        def __init__(self, *args, **kwargs):
            self._evaluate = kwargs["evaluate"]

        def optimize(self):
            self._evaluate([{"a": 0}, {"a": 1}, {"a": 2}])
            return [{"a": 0}], np.array([1.0], dtype=np.float32)

        def evaluate(self, _best):
            return np.array([1.0], dtype=np.float32)

    monkeypatch.setattr("tensilelite.backends.ductile_backend.GeneticAlgorithm", FakeGA)
    monkeypatch.setattr(
        "tensilelite.backends.ductile_backend._generate_ga_solutions",
        lambda *_args, **_kwargs: [_fake_solution("sol0"), _fake_solution("sol1"), None],
    )
    monkeypatch.setattr(
        "tensilelite.backends.ductile_backend.getSolutionNameMin",
        lambda solution, _splitgsu: solution.name,
    )
    monkeypatch.setattr(
        "tensilelite.backends.ductile_backend.printExit",
        lambda msg: (_ for _ in ()).throw(RuntimeError(msg)),
    )
    _patch_ductile_backend_primitives(monkeypatch, _base_ductile_merged_config())

    backend = DuctileBackend()
    with pytest.raises(RuntimeError, match="Missing expected result column"):
        backend.run({}, _make_benchmark_config(tmp_path), lambda *_args, **_kwargs: (str(csv_path), 0))


def test_ductile_backend_evaluate_empty_csv_exits(monkeypatch, tmp_path):
    csv_path = tmp_path / "results.csv"
    csv_path.write_text("", encoding="utf-8")

    class FakeGA:
        def __init__(self, *args, **kwargs):
            self._evaluate = kwargs["evaluate"]

        def optimize(self):
            self._evaluate([{"a": 0}])
            return [{"a": 0}], np.array([1.0], dtype=np.float32)

        def evaluate(self, _best):
            return np.array([1.0], dtype=np.float32)

    monkeypatch.setattr("tensilelite.backends.ductile_backend.GeneticAlgorithm", FakeGA)
    monkeypatch.setattr(
        "tensilelite.backends.ductile_backend._generate_ga_solutions",
        lambda *_args, **_kwargs: [_fake_solution("sol0")],
    )
    monkeypatch.setattr(
        "tensilelite.backends.ductile_backend.getSolutionNameMin",
        lambda solution, _splitgsu: solution.name,
    )
    monkeypatch.setattr(
        "tensilelite.backends.ductile_backend.printExit",
        lambda msg: (_ for _ in ()).throw(RuntimeError(msg)),
    )
    _patch_ductile_backend_primitives(monkeypatch, _base_ductile_merged_config())

    backend = DuctileBackend()
    with pytest.raises(RuntimeError, match="Empty CSV results file"):
        backend.run({}, _make_benchmark_config(tmp_path), lambda *_args, **_kwargs: (str(csv_path), 0))


def test_ductile_backend_evaluate_short_row_exits(monkeypatch, tmp_path):
    csv_path = tmp_path / "results.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sol0", "sol1"])
        writer.writerow([10.0])

    class FakeGA:
        def __init__(self, *args, **kwargs):
            self._evaluate = kwargs["evaluate"]

        def optimize(self):
            self._evaluate([{"a": 0}, {"a": 1}])
            return [{"a": 0}], np.array([1.0], dtype=np.float32)

        def evaluate(self, _best):
            return np.array([1.0], dtype=np.float32)

    monkeypatch.setattr("tensilelite.backends.ductile_backend.GeneticAlgorithm", FakeGA)
    monkeypatch.setattr(
        "tensilelite.backends.ductile_backend._generate_ga_solutions",
        lambda *_args, **_kwargs: [_fake_solution("sol0"), _fake_solution("sol1")],
    )
    monkeypatch.setattr(
        "tensilelite.backends.ductile_backend.getSolutionNameMin",
        lambda solution, _splitgsu: solution.name,
    )
    monkeypatch.setattr(
        "tensilelite.backends.ductile_backend.printExit",
        lambda msg: (_ for _ in ()).throw(RuntimeError(msg)),
    )
    _patch_ductile_backend_primitives(monkeypatch, _base_ductile_merged_config())

    backend = DuctileBackend()
    with pytest.raises(RuntimeError, match="Malformed CSV row"):
        backend.run({}, _make_benchmark_config(tmp_path), lambda *_args, **_kwargs: (str(csv_path), 0))


def test_ductile_backend_evaluate_non_float_value_exits(monkeypatch, tmp_path):
    csv_path = tmp_path / "results.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sol0"])
        writer.writerow(["not-a-float"])

    class FakeGA:
        def __init__(self, *args, **kwargs):
            self._evaluate = kwargs["evaluate"]

        def optimize(self):
            self._evaluate([{"a": 0}])
            return [{"a": 0}], np.array([1.0], dtype=np.float32)

        def evaluate(self, _best):
            return np.array([1.0], dtype=np.float32)

    monkeypatch.setattr("tensilelite.backends.ductile_backend.GeneticAlgorithm", FakeGA)
    monkeypatch.setattr(
        "tensilelite.backends.ductile_backend._generate_ga_solutions",
        lambda *_args, **_kwargs: [_fake_solution("sol0")],
    )
    monkeypatch.setattr(
        "tensilelite.backends.ductile_backend.getSolutionNameMin",
        lambda solution, _splitgsu: solution.name,
    )
    monkeypatch.setattr(
        "tensilelite.backends.ductile_backend.printExit",
        lambda msg: (_ for _ in ()).throw(RuntimeError(msg)),
    )
    _patch_ductile_backend_primitives(monkeypatch, _base_ductile_merged_config())

    backend = DuctileBackend()
    with pytest.raises(RuntimeError, match="Non-float result value"):
        backend.run({}, _make_benchmark_config(tmp_path), lambda *_args, **_kwargs: (str(csv_path), 0))


def test_ductile_backend_evaluate_preserves_solution_index_alignment(monkeypatch, tmp_path):
    csv_path = tmp_path / "results.csv"
    _write_csv(csv_path, {"sol0": [10.0, 11.0], "sol2": [20.0, 21.0]})

    captured = {}

    class FakeGA:
        def __init__(self, *args, **kwargs):
            self._evaluate = kwargs["evaluate"]

        def optimize(self):
            captured["nGFlops"] = self._evaluate([{"a": 0}, {"a": 1}, {"a": 2}])
            return [{"a": 0}], np.array([1.0], dtype=np.float32)

        def evaluate(self, _best):
            return np.array([1.0], dtype=np.float32)

    monkeypatch.setattr("tensilelite.backends.ductile_backend.GeneticAlgorithm", FakeGA)
    monkeypatch.setattr(
        "tensilelite.backends.ductile_backend._generate_ga_solutions",
        lambda *_args, **_kwargs: [_fake_solution("sol0"), None, _fake_solution("sol2")],
    )
    monkeypatch.setattr(
        "tensilelite.backends.ductile_backend.getSolutionNameMin",
        lambda solution, _splitgsu: solution.name,
    )
    _patch_ductile_backend_primitives(monkeypatch, _base_ductile_merged_config())

    source_dir = tmp_path / "source"
    source_dir.mkdir(parents=True, exist_ok=True)
    marker = source_dir / "dummy.txt"
    marker.write_text("x", encoding="utf-8")

    backend = DuctileBackend()
    backend.run({}, _make_benchmark_config(tmp_path), lambda *_args, **_kwargs: (str(csv_path), 0))

    assert not os.path.isdir(str(source_dir))
    fitness = captured["nGFlops"]
    assert fitness.shape == (2, 3)
    assert np.allclose(fitness[:, 0], [10.0, 11.0])
    # Candidate 1 was never built (_generate_ga_solutions returned None for it), so it
    # must be marked -1 ("not buildable"), not 0 ("built but measured zero/invalid perf") -
    # these two failure modes must stay distinguishable.
    assert np.allclose(fitness[:, 1], [-1.0, -1.0])
    assert np.allclose(fitness[:, 2], [20.0, 21.0])


def test_ductile_backend_evaluate_unbuilt_candidates_marked_minus_one_not_zero(monkeypatch, tmp_path):
    """Candidates rejected before build (duplicates/failed validation) must be filled
    with -1.0 in the fitness array, not 0.0, so the GA can distinguish "never built"
    from "built but legitimately scored zero/invalid performance"."""
    csv_path = tmp_path / "results.csv"
    _write_csv(csv_path, {"sol0": [5.0]})

    captured = {}

    class FakeGA:
        def __init__(self, *args, **kwargs):
            self._evaluate = kwargs["evaluate"]

        def optimize(self):
            # 3 candidates requested, but only 1 solution survives generation/dedup -
            # candidates at index 1 and 2 are never built.
            captured["nGFlops"] = self._evaluate([{"a": 0}, {"a": 1}, {"a": 2}])
            return [{"a": 0}], np.array([1.0], dtype=np.float32)

        def evaluate(self, _best):
            return np.array([1.0], dtype=np.float32)

    monkeypatch.setattr("tensilelite.backends.ductile_backend.GeneticAlgorithm", FakeGA)
    monkeypatch.setattr(
        "tensilelite.backends.ductile_backend._generate_ga_solutions",
        lambda *_args, **_kwargs: [_fake_solution("sol0"), None, None],
    )
    monkeypatch.setattr(
        "tensilelite.backends.ductile_backend.getSolutionNameMin",
        lambda solution, _splitgsu: solution.name,
    )
    _patch_ductile_backend_primitives(monkeypatch, _base_ductile_merged_config())

    backend = DuctileBackend()
    backend.run({}, _make_benchmark_config(tmp_path), lambda *_args, **_kwargs: (str(csv_path), 0))

    fitness = captured["nGFlops"]
    assert fitness.shape == (1, 3)
    assert np.allclose(fitness[:, 0], [5.0])
    assert np.allclose(fitness[:, 1], [-1.0])
    assert np.allclose(fitness[:, 2], [-1.0])


def test_ductile_backend_evaluate_coalesces_nonfinite_and_negative_scores(monkeypatch, tmp_path):
    """Built candidates that score NaN/inf must be coalesced to 0.0 (so a single bad
    benchmark sample can't poison GA selection), while a genuinely negative score is
    clamped to the same -1.0 sentinel used for "never built" - distinct from a clean
    positive measurement, which must pass through unchanged."""
    csv_path = tmp_path / "results.csv"
    _write_csv(csv_path, {"sol0": ["nan"], "sol1": ["inf"], "sol2": ["-5.0"], "sol3": ["10.0"]})

    captured = {}

    class FakeGA:
        def __init__(self, *args, **kwargs):
            self._evaluate = kwargs["evaluate"]

        def optimize(self):
            captured["nGFlops"] = self._evaluate([{"a": 0}, {"a": 1}, {"a": 2}, {"a": 3}])
            return [{"a": 0}], np.array([1.0], dtype=np.float32)

        def evaluate(self, _best):
            return np.array([1.0], dtype=np.float32)

    monkeypatch.setattr("tensilelite.backends.ductile_backend.GeneticAlgorithm", FakeGA)
    monkeypatch.setattr(
        "tensilelite.backends.ductile_backend._generate_ga_solutions",
        lambda *_args, **_kwargs: [
            _fake_solution("sol0"), _fake_solution("sol1"), _fake_solution("sol2"), _fake_solution("sol3"),
        ],
    )
    monkeypatch.setattr(
        "tensilelite.backends.ductile_backend.getSolutionNameMin",
        lambda solution, _splitgsu: solution.name,
    )
    _patch_ductile_backend_primitives(monkeypatch, _base_ductile_merged_config())

    backend = DuctileBackend()
    backend.run({}, _make_benchmark_config(tmp_path), lambda *_args, **_kwargs: (str(csv_path), 0))

    fitness = captured["nGFlops"]
    assert fitness.shape == (1, 4)
    assert np.allclose(fitness[:, 0], [0.0])   # nan -> 0
    assert np.allclose(fitness[:, 1], [0.0])   # inf -> 0
    assert np.allclose(fitness[:, 2], [-1.0])  # negative -> -1 sentinel
    assert np.allclose(fitness[:, 3], [10.0])  # clean positive score preserved


def test_generate_single_solution_with_groups_expands_group_keys(monkeypatch):
    captured = {}

    def _fake_build(solution, *_a, **_kw):
        captured["solution"] = solution
        return types.SimpleNamespace()

    monkeypatch.setattr("tensilelite.BenchmarkProblems._build_and_validate_solution", _fake_build)

    perm = {"DepthU": 64, "group_0": {"SourceSwap": 1, "PrefetchGlobalRead": 2}}
    result = ductile_backend_mod._generate_single_solution_with_groups(
        perm=perm,
        problemType=types.SimpleNamespace(state={"DataType": "s"}),
        constantParams={"WorkGroup": [16, 16, 1]},
        assembler=object(),
        debugConfig=types.SimpleNamespace(),
        isaInfoMap={"gfx942": {}},
        silent=True,
    )

    assert result is not None
    assert "group_0" not in captured["solution"]
    assert captured["solution"]["SourceSwap"] == 1
    assert captured["solution"]["PrefetchGlobalRead"] == 2
    assert captured["solution"]["DepthU"] == 64


def test_validate_solution_returns_false_when_kernel_init_fails(monkeypatch):
    monkeypatch.setattr(
        ductile_backend_mod,
        "_generate_single_solution_with_groups",
        lambda *_a, **_kw: {},
    )

    class _FailKW:
        def __init__(self, *_a, **_kw):
            pass

        def _initKernel(self, *_a, **_kw):
            raise RuntimeError("bad")

    monkeypatch.setattr(ductile_backend_mod, "KernelWriterAssembly", _FailKW)

    ok = ductile_backend_mod._validate_solution(
        problemType=types.SimpleNamespace(state={}),
        constantParams={},
        assembler=object(),
        debugConfig=types.SimpleNamespace(),
        isaInfoMap={"gfx942": {}},
        perm={"DepthU": 64},
        get_kernel_src=False,
    )

    assert ok is False


def test_validate_solution_calls_get_kernel_source_when_requested(monkeypatch):
    monkeypatch.setattr(
        ductile_backend_mod,
        "_generate_single_solution_with_groups",
        lambda *_a, **_kw: {},
    )
    seen = {"src": False}

    class _OkKW:
        def __init__(self, *_a, **_kw):
            pass

        def _initKernel(self, *_a, **_kw):
            return None

        def _getKernelSource(self, *_a, **_kw):
            seen["src"] = True

    monkeypatch.setattr(ductile_backend_mod, "KernelWriterAssembly", _OkKW)

    ok = ductile_backend_mod._validate_solution(
        problemType=types.SimpleNamespace(state={}),
        constantParams={},
        assembler=object(),
        debugConfig=types.SimpleNamespace(),
        isaInfoMap={"gfx942": {}},
        perm={"DepthU": 64},
        get_kernel_src=True,
    )

    assert ok is True
    assert seen["src"] is True


def test_validate_solution_sets_rocisa_data_when_provided(monkeypatch):
    """Child processes must re-apply the parent's rocIsa ISA data before validating."""
    monkeypatch.setattr(
        ductile_backend_mod,
        "_generate_single_solution_with_groups",
        lambda *_a, **_kw: {},
    )

    class _OkKW:
        def __init__(self, *_a, **_kw):
            pass

        def _initKernel(self, *_a, **_kw):
            return None

    monkeypatch.setattr(ductile_backend_mod, "KernelWriterAssembly", _OkKW)

    set_calls = []

    class _FakeRocIsaInstance:
        def setData(self, data):
            set_calls.append(data)

    class _FakeRocIsaClass:
        @staticmethod
        def getInstance():
            return _FakeRocIsaInstance()

    monkeypatch.setattr(ductile_backend_mod.rocisa, "rocIsa", _FakeRocIsaClass)

    sentinel = object()
    ok = ductile_backend_mod._validate_solution(
        problemType=types.SimpleNamespace(state={}),
        constantParams={},
        assembler=object(),
        debugConfig=types.SimpleNamespace(),
        isaInfoMap={"gfx942": {}},
        perm={"DepthU": 64},
        get_kernel_src=False,
        rocIsaData=sentinel,
    )

    assert ok is True
    assert set_calls == [sentinel]


def test_validate_solution_skips_rocisa_setdata_when_not_provided(monkeypatch):
    """When no rocIsaData is passed (e.g. main-process calls), setData must not be touched."""
    monkeypatch.setattr(
        ductile_backend_mod,
        "_generate_single_solution_with_groups",
        lambda *_a, **_kw: {},
    )

    class _OkKW:
        def __init__(self, *_a, **_kw):
            pass

        def _initKernel(self, *_a, **_kw):
            return None

    monkeypatch.setattr(ductile_backend_mod, "KernelWriterAssembly", _OkKW)

    set_calls = []

    class _FakeRocIsaInstance:
        def setData(self, data):
            set_calls.append(data)

    class _FakeRocIsaClass:
        @staticmethod
        def getInstance():
            return _FakeRocIsaInstance()

    monkeypatch.setattr(ductile_backend_mod.rocisa, "rocIsa", _FakeRocIsaClass)

    ok = ductile_backend_mod._validate_solution(
        problemType=types.SimpleNamespace(state={}),
        constantParams={},
        assembler=object(),
        debugConfig=types.SimpleNamespace(),
        isaInfoMap={"gfx942": {}},
        perm={"DepthU": 64},
        get_kernel_src=False,
    )

    assert ok is True
    assert set_calls == []


# ---------------------------------------------------------------------------
# Shared helpers (mirrors test_ductile_backend.py helpers)
# ---------------------------------------------------------------------------

class _FakeFactory:
    @staticmethod
    def get(*args, **kwargs):
        return object()


class _FakeMutation:
    def __init__(self, *args, **kwargs):
        pass


class _FakeMating:
    def __init__(self, *args, **kwargs):
        pass


class _FakeSearchSpace:
    def __init__(self, *args, **kwargs):
        pass


def _base_merged_config():
    return {
        "max_iters": 4,
        "selection": {"name": "tournament", "tournament": {"k": 2}, "common": {}},
        "crossover": {"name": "ux", "common": {}},
        "mutation": {"prob": 0.2},
        "survival": {"name": "fitness"},
        "pop_size": 4,
        "n_gen": 1,
        "soo": False,
        "period": 0,
        "tol": 0.0,
        "div_thr": 0.5,
        "seed": 1,
        "verbose": 0,
        "weights": None,
        "weight_beta": 0.25,
        "n_elements_to_validate": 0,
    }


def _make_benchmark_config(tmp_path, fork_params=None, param_groups=None):
    benchmark_step = types.SimpleNamespace(
        forkParams=fork_params if fork_params is not None else {"DepthU": [32, 64], "SourceSwap": [0, 1]},
        paramGroups=param_groups if param_groups is not None else [],
        constantParams={},
    )
    return {
        "forkParametersEnabled": True,
        "problemType": types.SimpleNamespace(state={}),
        "assembler": object(),
        "debugConfig": types.SimpleNamespace(splitGSU=False),
        "isaInfoMap": {"gfx942": {}},
        "benchmarkStep": benchmark_step,
        "sourcePath": str(tmp_path / "source"),
        "rootPath": str(tmp_path),
        "configName": "ductile-eval",
        "benchmarkStepIdx": 0,
        "totalBenchmarkSteps": 1,
    }


def _patch_primitives(monkeypatch, merged_config):
    monkeypatch.setattr("tensilelite.backends.ductile_backend.SearchSpace", _FakeSearchSpace)
    monkeypatch.setattr("tensilelite.backends.ductile_backend.Selection", _FakeFactory)
    monkeypatch.setattr("tensilelite.backends.ductile_backend.Crossover", _FakeFactory)
    monkeypatch.setattr("tensilelite.backends.ductile_backend.Survival", _FakeFactory)
    monkeypatch.setattr("tensilelite.backends.ductile_backend.Mutation", _FakeMutation)
    monkeypatch.setattr("tensilelite.backends.ductile_backend.Mating", _FakeMating)
    monkeypatch.setattr("tensilelite.backends.ductile_backend.ductile_config.update", lambda _cfg: merged_config)
    monkeypatch.setattr(
        "tensilelite.backends.ductile_backend.ductile_config.populate",
        lambda _cfg, name: {"name": _cfg[name]["name"]},
    )
    monkeypatch.setattr(
        "tensilelite.backends.ductile_backend.getSolutionNameMin",
        lambda solution, _splitgsu: getattr(solution, "name", f"Cijk_{solution.solIdx}"),
    )


def _make_simple_ga(csv_path, solutions_list):
    """Return a FakeGA class that exercises the optimize + evaluate path."""

    class FakeGA:
        def __init__(self, *args, **kwargs):
            self._evaluate = kwargs["evaluate"]

        def optimize(self):
            self._evaluate([{"a": 0}] * len(solutions_list))
            return [{"a": 0}], np.array([1.0], dtype=np.float32)

        def evaluate(self, _best):
            return np.array([1.0], dtype=np.float32)

    return FakeGA


# ---------------------------------------------------------------------------
# API / construction
# ---------------------------------------------------------------------------

def test_supports_solution_pool_returns_false():
    backend = DuctileBackend()
    assert backend.supports_solution_pool() is False


# ---------------------------------------------------------------------------
# Input validation — missing / bad configuration
# ---------------------------------------------------------------------------

def test_run_raises_if_benchmark_step_missing(monkeypatch, tmp_path):
    _patch_primitives(monkeypatch, _base_merged_config())
    backend = DuctileBackend()
    cfg = _make_benchmark_config(tmp_path)
    cfg.pop("benchmarkStep")

    with pytest.raises(ValueError, match="Missing required backend config key: benchmarkStep"):
        backend.run({}, cfg, lambda *a, **kw: ("", 0))


def test_run_raises_if_required_config_keys_missing(monkeypatch, tmp_path):
    _patch_primitives(monkeypatch, _base_merged_config())
    backend = DuctileBackend()
    cfg = _make_benchmark_config(tmp_path)
    cfg.pop("problemType")

    with pytest.raises(ValueError, match="Missing required config keys"):
        backend.run({}, cfg, lambda *a, **kw: ("", 0))


# ---------------------------------------------------------------------------
# Warnings for unsupported flags
# ---------------------------------------------------------------------------

def test_run_warns_on_cache_valid(monkeypatch, tmp_path, capsys):
    csv_path = tmp_path / "results.csv"
    _write_csv(csv_path, {"Cijk_0": [5.0]})

    class FakeGA:
        def __init__(self, *a, **kw):
            self._evaluate = kw["evaluate"]

        def optimize(self):
            self._evaluate([{"a": 0}])
            return [{"a": 0}], np.array([1.0], dtype=np.float32)

        def evaluate(self, _b):
            return np.array([1.0], dtype=np.float32)

    monkeypatch.setattr("tensilelite.backends.ductile_backend.GeneticAlgorithm", FakeGA)
    monkeypatch.setattr(
        "tensilelite.backends.ductile_backend._generate_ga_solutions",
        lambda *a, **kw: [types.SimpleNamespace()],
    )
    warned = []
    monkeypatch.setattr(
        "tensilelite.backends.ductile_backend.printWarning",
        lambda msg: warned.append(msg),
    )
    _patch_primitives(monkeypatch, _base_merged_config())

    backend = DuctileBackend()
    backend.run({}, _make_benchmark_config(tmp_path), lambda *a, **kw: (str(csv_path), 0), cacheValid=True)

    assert any("cacheValid" in w for w in warned)


def test_run_warns_on_build_only(monkeypatch, tmp_path):
    csv_path = tmp_path / "results.csv"
    _write_csv(csv_path, {"Cijk_0": [5.0]})

    class FakeGA:
        def __init__(self, *a, **kw):
            self._evaluate = kw["evaluate"]

        def optimize(self):
            self._evaluate([{"a": 0}])
            return [{"a": 0}], np.array([1.0], dtype=np.float32)

        def evaluate(self, _b):
            return np.array([1.0], dtype=np.float32)

    monkeypatch.setattr("tensilelite.backends.ductile_backend.GeneticAlgorithm", FakeGA)
    monkeypatch.setattr(
        "tensilelite.backends.ductile_backend._generate_ga_solutions",
        lambda *a, **kw: [types.SimpleNamespace()],
    )
    warned = []
    monkeypatch.setattr(
        "tensilelite.backends.ductile_backend.printWarning",
        lambda msg: warned.append(msg),
    )
    _patch_primitives(monkeypatch, _base_merged_config())

    backend = DuctileBackend()
    backend.run({}, _make_benchmark_config(tmp_path), lambda *a, **kw: (str(csv_path), 0), buildOnly=True)

    assert any("buildOnly" in w for w in warned)


# ---------------------------------------------------------------------------
# Group parameter expansion
# ---------------------------------------------------------------------------

def test_single_element_param_group_folded_into_constant_params(monkeypatch, tmp_path):
    """A param_group with one item must be moved to constantParams, not fork_params."""
    csv_path = tmp_path / "results.csv"
    _write_csv(csv_path, {"Cijk_0": [5.0]})

    captured_space_kwargs = {}

    class _CapturingSearchSpace:
        def __init__(self, space, **kwargs):
            captured_space_kwargs["space"] = space

    class FakeGA:
        def __init__(self, *a, **kw):
            self._evaluate = kw["evaluate"]

        def optimize(self):
            self._evaluate([{"a": 0}])
            return [{"a": 0}], np.array([1.0], dtype=np.float32)

        def evaluate(self, _b):
            return np.array([1.0], dtype=np.float32)

    monkeypatch.setattr("tensilelite.backends.ductile_backend.GeneticAlgorithm", FakeGA)
    monkeypatch.setattr("tensilelite.backends.ductile_backend.SearchSpace", _CapturingSearchSpace)
    monkeypatch.setattr("tensilelite.backends.ductile_backend.Selection", _FakeFactory)
    monkeypatch.setattr("tensilelite.backends.ductile_backend.Crossover", _FakeFactory)
    monkeypatch.setattr("tensilelite.backends.ductile_backend.Survival", _FakeFactory)
    monkeypatch.setattr("tensilelite.backends.ductile_backend.Mutation", _FakeMutation)
    monkeypatch.setattr("tensilelite.backends.ductile_backend.Mating", _FakeMating)
    monkeypatch.setattr("tensilelite.backends.ductile_backend.ductile_config.update", lambda _: _base_merged_config())
    monkeypatch.setattr("tensilelite.backends.ductile_backend.ductile_config.populate", lambda c, n: {"name": c[n]["name"]})
    monkeypatch.setattr(
        "tensilelite.backends.ductile_backend.getSolutionNameMin",
        lambda solution, _splitgsu: getattr(solution, "name", f"Cijk_{solution.solIdx}"),
    )
    monkeypatch.setattr(
        "tensilelite.backends.ductile_backend._generate_ga_solutions",
        lambda *a, **kw: [types.SimpleNamespace()],
    )

    # single-element group: [{"PrefetchGlobalRead": 1}]
    cfg = _make_benchmark_config(tmp_path, param_groups=[[{"PrefetchGlobalRead": 1}]])
    backend = DuctileBackend()
    backend.run({}, cfg, lambda *a, **kw: (str(csv_path), 0))

    # single-element group must NOT appear as group_0 in fork space
    assert "group_0" not in captured_space_kwargs.get("space", {})


def test_multi_element_param_group_becomes_fork_param(monkeypatch, tmp_path):
    """A param_group with >1 item must appear as group_N in the fork space."""
    csv_path = tmp_path / "results.csv"
    _write_csv(csv_path, {"Cijk_0": [5.0]})

    captured_space_kwargs = {}

    class _CapturingSearchSpace:
        def __init__(self, space, **kwargs):
            captured_space_kwargs["space"] = space

    class FakeGA:
        def __init__(self, *a, **kw):
            self._evaluate = kw["evaluate"]

        def optimize(self):
            self._evaluate([{"a": 0}])
            return [{"a": 0}], np.array([1.0], dtype=np.float32)

        def evaluate(self, _b):
            return np.array([1.0], dtype=np.float32)

    monkeypatch.setattr("tensilelite.backends.ductile_backend.GeneticAlgorithm", FakeGA)
    monkeypatch.setattr("tensilelite.backends.ductile_backend.SearchSpace", _CapturingSearchSpace)
    monkeypatch.setattr("tensilelite.backends.ductile_backend.Selection", _FakeFactory)
    monkeypatch.setattr("tensilelite.backends.ductile_backend.Crossover", _FakeFactory)
    monkeypatch.setattr("tensilelite.backends.ductile_backend.Survival", _FakeFactory)
    monkeypatch.setattr("tensilelite.backends.ductile_backend.Mutation", _FakeMutation)
    monkeypatch.setattr("tensilelite.backends.ductile_backend.Mating", _FakeMating)
    monkeypatch.setattr("tensilelite.backends.ductile_backend.ductile_config.update", lambda _: _base_merged_config())
    monkeypatch.setattr("tensilelite.backends.ductile_backend.ductile_config.populate", lambda c, n: {"name": c[n]["name"]})
    monkeypatch.setattr(
        "tensilelite.backends.ductile_backend.getSolutionNameMin",
        lambda solution, _splitgsu: getattr(solution, "name", f"Cijk_{solution.solIdx}"),
    )
    monkeypatch.setattr(
        "tensilelite.backends.ductile_backend._generate_ga_solutions",
        lambda *a, **kw: [types.SimpleNamespace()],
    )

    # multi-element group: two items → goes to fork_params as group_0
    cfg = _make_benchmark_config(
        tmp_path,
        param_groups=[[{"PGR": 1}, {"PGR": 2}]],
    )
    backend = DuctileBackend()
    backend.run({}, cfg, lambda *a, **kw: (str(csv_path), 0))

    assert "group_0" in captured_space_kwargs.get("space", {})


# ---------------------------------------------------------------------------
# rocIsa data propagation for subprocess-safe validation
# ---------------------------------------------------------------------------

def test_run_captures_and_forwards_rocisa_data_to_validate_fn(monkeypatch, tmp_path):
    """run() must snapshot the current process's rocIsa data and bind it into the
    validate_fn partial so SearchSpace can restore it in worker processes."""
    csv_path = tmp_path / "results.csv"
    _write_csv(csv_path, {"Cijk_0": [5.0]})

    captured_valid_fn = {}

    class _CapturingSearchSpace:
        def __init__(self, space, valid=None, **kwargs):
            captured_valid_fn["valid"] = valid

    class FakeGA:
        def __init__(self, *a, **kw):
            self._evaluate = kw["evaluate"]

        def optimize(self):
            self._evaluate([{"a": 0}])
            return [{"a": 0}], np.array([1.0], dtype=np.float32)

        def evaluate(self, _b):
            return np.array([1.0], dtype=np.float32)

    monkeypatch.setattr("tensilelite.backends.ductile_backend.GeneticAlgorithm", FakeGA)
    monkeypatch.setattr("tensilelite.backends.ductile_backend.SearchSpace", _CapturingSearchSpace)
    monkeypatch.setattr("tensilelite.backends.ductile_backend.Selection", _FakeFactory)
    monkeypatch.setattr("tensilelite.backends.ductile_backend.Crossover", _FakeFactory)
    monkeypatch.setattr("tensilelite.backends.ductile_backend.Survival", _FakeFactory)
    monkeypatch.setattr("tensilelite.backends.ductile_backend.Mutation", _FakeMutation)
    monkeypatch.setattr("tensilelite.backends.ductile_backend.Mating", _FakeMating)
    monkeypatch.setattr("tensilelite.backends.ductile_backend.ductile_config.update", lambda _: _base_merged_config())
    monkeypatch.setattr("tensilelite.backends.ductile_backend.ductile_config.populate", lambda c, n: {"name": c[n]["name"]})
    monkeypatch.setattr(
        "tensilelite.backends.ductile_backend.getSolutionNameMin",
        lambda solution, _splitgsu: getattr(solution, "name", f"Cijk_{solution.solIdx}"),
    )
    monkeypatch.setattr(
        "tensilelite.backends.ductile_backend._generate_ga_solutions",
        lambda *a, **kw: [types.SimpleNamespace()],
    )

    sentinel_data = object()

    class _FakeRocIsaInstance:
        def getData(self):
            return sentinel_data

    class _FakeRocIsaClass:
        @staticmethod
        def getInstance():
            return _FakeRocIsaInstance()

    monkeypatch.setattr(ductile_backend_mod.rocisa, "rocIsa", _FakeRocIsaClass)

    backend = DuctileBackend()
    backend.run({}, _make_benchmark_config(tmp_path), lambda *a, **kw: (str(csv_path), 0))

    valid_fn = captured_valid_fn.get("valid")
    assert isinstance(valid_fn, functools.partial)
    assert valid_fn.func is ductile_backend_mod._validate_solution
    assert valid_fn.keywords["rocIsaData"] is sentinel_data


# ---------------------------------------------------------------------------
# Checkpoint loading — success and failure paths
# ---------------------------------------------------------------------------

def test_checkpoint_loading_success(monkeypatch, tmp_path):
    csv_path = tmp_path / "results.csv"
    _write_csv(csv_path, {"Cijk_0": [5.0]})

    checkpoint_file = tmp_path / "step-00__ductile.checkpoint"
    checkpoint_file.write_text("fake-checkpoint")

    load_called = []

    class FakeGA:
        def __init__(self, *a, **kw):
            self._evaluate = kw["evaluate"]

        def load(self, path):
            load_called.append(path)
            return self

        def optimize(self):
            self._evaluate([{"a": 0}])
            return [{"a": 0}], np.array([1.0], dtype=np.float32)

        def evaluate(self, _b):
            return np.array([1.0], dtype=np.float32)

    monkeypatch.setattr("tensilelite.backends.ductile_backend.GeneticAlgorithm", FakeGA)
    monkeypatch.setattr(
        "tensilelite.backends.ductile_backend._generate_ga_solutions",
        lambda *a, **kw: [types.SimpleNamespace()],
    )
    _patch_primitives(monkeypatch, _base_merged_config())

    backend = DuctileBackend()
    backend.run({}, _make_benchmark_config(tmp_path), lambda *a, **kw: (str(csv_path), 0))

    assert len(load_called) == 1


def test_checkpoint_loading_failure_falls_back_to_fresh(monkeypatch, tmp_path):
    csv_path = tmp_path / "results.csv"
    _write_csv(csv_path, {"Cijk_0": [5.0]})

    checkpoint_file = tmp_path / "step-00__ductile.checkpoint"
    checkpoint_file.write_text("bad-checkpoint")

    warned = []

    class FakeGA:
        def __init__(self, *a, **kw):
            self._evaluate = kw["evaluate"]

        def load(self, path):
            raise ValueError("corrupt checkpoint")

        def optimize(self):
            self._evaluate([{"a": 0}])
            return [{"a": 0}], np.array([1.0], dtype=np.float32)

        def evaluate(self, _b):
            return np.array([1.0], dtype=np.float32)

    monkeypatch.setattr("tensilelite.backends.ductile_backend.GeneticAlgorithm", FakeGA)
    monkeypatch.setattr(
        "tensilelite.backends.ductile_backend._generate_ga_solutions",
        lambda *a, **kw: [types.SimpleNamespace()],
    )
    monkeypatch.setattr("tensilelite.backends.ductile_backend.printWarning", lambda m: warned.append(m))
    _patch_primitives(monkeypatch, _base_merged_config())

    backend = DuctileBackend()
    backend.run({}, _make_benchmark_config(tmp_path), lambda *a, **kw: (str(csv_path), 0))

    assert any("Failed to load checkpoint" in w for w in warned)


# ---------------------------------------------------------------------------
# Post-optimization verification — partial / all-fail paths
# ---------------------------------------------------------------------------

def test_verification_timing_excludes_nested_evaluation(monkeypatch, tmp_path):
    import importlib

    timing = importlib.import_module("tensilelite.Common.TimingInstrumentation")
    buffer = []
    monkeypatch.setattr(timing, "_timing_buffer", buffer)
    monkeypatch.setitem(timing.globalParameters, "TimingInstrumentation", True)
    clock_ns = [0]
    monkeypatch.setattr(ductile_backend_mod.time, "perf_counter_ns", lambda: clock_ns[0])
    csv_path = tmp_path / "results.csv"
    _write_csv(csv_path, {"Cijk_0": [5.0]})

    class FakeGA:
        def __init__(self, *args, **kwargs):
            self._evaluate = kwargs["evaluate"]

        def optimize(self):
            # Earlier evaluations must not be subtracted again during verification.
            self._evaluate([{"a": 0}])
            return [{"a": 0}], np.array([1.0], dtype=np.float32)

        def evaluate(self, best):
            clock_ns[0] += 7_000_000
            result = self._evaluate(best)
            clock_ns[0] += 5_000_000
            return result

    def benchmark_runner(*args, **kwargs):
        clock_ns[0] += 30_000_000
        return str(csv_path), 0

    monkeypatch.setattr(ductile_backend_mod, "GeneticAlgorithm", FakeGA)
    monkeypatch.setattr(ductile_backend_mod, "_generate_ga_solutions",
                        lambda *args, **kwargs: [types.SimpleNamespace()])
    _patch_primitives(monkeypatch, _base_merged_config())
    DuctileBackend().run({}, _make_benchmark_config(tmp_path), benchmark_runner)

    # Verification takes 42 ms: 7 + 30 in the evaluation + 5. Its own work is 12 ms.
    assert [record for record in buffer if record[0] == "python_ductile_verification"] == [
        ("python_ductile_verification", 12.0)
    ]


def test_verification_all_fail_calls_exit(monkeypatch, tmp_path):
    csv_path = tmp_path / "results.csv"
    _write_csv(csv_path, {"Cijk_0": [5.0]})

    exited = []

    class FakeGA:
        def __init__(self, *a, **kw):
            self._evaluate = kw["evaluate"]

        def optimize(self):
            self._evaluate([{"a": 0}])
            return [{"a": 0}], np.array([1.0], dtype=np.float32)

        def evaluate(self, _b):
            # Return -1 → validation failed for all
            return np.array([-1.0], dtype=np.float32)

    monkeypatch.setattr("tensilelite.backends.ductile_backend.GeneticAlgorithm", FakeGA)
    monkeypatch.setattr(
        "tensilelite.backends.ductile_backend._generate_ga_solutions",
        lambda *a, **kw: [types.SimpleNamespace()],
    )
    monkeypatch.setattr(
        "tensilelite.backends.ductile_backend.printExit",
        lambda msg: exited.append(msg),
    )
    _patch_primitives(monkeypatch, _base_merged_config())

    backend = DuctileBackend()
    backend.run({}, _make_benchmark_config(tmp_path), lambda *a, **kw: (str(csv_path), 0))

    assert any("No solutions passed" in e for e in exited)


def test_verification_partial_fail_warns_and_reevaluates(monkeypatch, tmp_path):
    csv_path = tmp_path / "results.csv"
    _write_csv(csv_path, {"Cijk_0": [5.0], "Cijk_1": [3.0]})

    warned = []
    eval_calls = []

    class FakeGA:
        def __init__(self, *a, **kw):
            self._evaluate = kw["evaluate"]

        def optimize(self):
            self._evaluate([{"a": 0}, {"a": 1}])
            return [{"a": 0}, {"a": 1}], np.array([1.0, 0.8], dtype=np.float32)

        def evaluate(self, _b):
            eval_calls.append(True)
            # First call: second solution fails; second call: pass
            if len(eval_calls) == 1:
                return np.array([5.0, -1.0], dtype=np.float32)
            return np.array([5.0], dtype=np.float32)

    monkeypatch.setattr("tensilelite.backends.ductile_backend.GeneticAlgorithm", FakeGA)
    monkeypatch.setattr(
        "tensilelite.backends.ductile_backend._generate_ga_solutions",
        lambda *a, **kw: [types.SimpleNamespace(), types.SimpleNamespace()],
    )
    monkeypatch.setattr("tensilelite.backends.ductile_backend.printWarning", lambda m: warned.append(m))
    _patch_primitives(monkeypatch, _base_merged_config())

    backend = DuctileBackend()
    backend.run({}, _make_benchmark_config(tmp_path), lambda *a, **kw: (str(csv_path), 0))

    assert any("passed verification" in w for w in warned)


def test_verification_zero_score_passes_with_gte_zero_check(monkeypatch, tmp_path):
    """A champion whose re-evaluated score is exactly 0.0 (e.g. a NaN/inf measurement
    coalesced to 0 by _evaluate) must still pass verification now that the keep
    threshold is `>= 0` rather than `> 0` - only the -1.0 "never built" sentinel should
    be filtered out, not a legitimately-built-but-zero-scoring candidate."""
    csv_path = tmp_path / "results.csv"
    _write_csv(csv_path, {"Cijk_0": [5.0], "Cijk_1": [3.0], "Cijk_2": [1.0]})

    warned = []
    eval_calls = []

    class FakeGA:
        def __init__(self, *a, **kw):
            self._evaluate = kw["evaluate"]

        def optimize(self):
            self._evaluate([{"a": 0}, {"a": 1}, {"a": 2}])
            return [{"a": 0}, {"a": 1}, {"a": 2}], np.array([1.0, 1.0, 1.0], dtype=np.float32)

        def evaluate(self, best):
            eval_calls.append(len(best))
            if len(eval_calls) == 1:
                # candidate 0: built but coalesced to 0 (e.g. nan/inf measurement);
                # candidate 1: never built (-1 sentinel); candidate 2: scored normally.
                return np.array([0.0, -1.0, 5.0], dtype=np.float32)
            # Re-evaluation of the filtered (kept) set.
            return np.array([0.0, 5.0], dtype=np.float32)

    monkeypatch.setattr("tensilelite.backends.ductile_backend.GeneticAlgorithm", FakeGA)
    monkeypatch.setattr(
        "tensilelite.backends.ductile_backend._generate_ga_solutions",
        lambda *a, **kw: [types.SimpleNamespace(), types.SimpleNamespace(), types.SimpleNamespace()],
    )
    monkeypatch.setattr("tensilelite.backends.ductile_backend.printWarning", lambda m: warned.append(m))
    _patch_primitives(monkeypatch, _base_merged_config())

    backend = DuctileBackend()
    backend.run({}, _make_benchmark_config(tmp_path), lambda *a, **kw: (str(csv_path), 0))

    # 2 of 3 passed - the 0.0-scoring candidate counts as a pass; only -1.0 is dropped.
    assert any("2/3 passed verification" in w for w in warned)


# ---------------------------------------------------------------------------
# Multi-step log filename path
# ---------------------------------------------------------------------------

def test_multistep_uses_step_indexed_log_filename(monkeypatch, tmp_path):
    csv_path = tmp_path / "results.csv"
    _write_csv(csv_path, {"Cijk_0": [5.0]})

    log_paths = []

    class FakeGA:
        def __init__(self, *a, **kw):
            log_paths.append(str(kw.get("log_file", "")))
            self._evaluate = kw["evaluate"]

        def optimize(self):
            self._evaluate([{"a": 0}])
            return [{"a": 0}], np.array([1.0], dtype=np.float32)

        def evaluate(self, _b):
            return np.array([1.0], dtype=np.float32)

    monkeypatch.setattr("tensilelite.backends.ductile_backend.GeneticAlgorithm", FakeGA)
    monkeypatch.setattr(
        "tensilelite.backends.ductile_backend._generate_ga_solutions",
        lambda *a, **kw: [types.SimpleNamespace()],
    )
    _patch_primitives(monkeypatch, _base_merged_config())

    cfg = _make_benchmark_config(tmp_path)
    cfg["totalBenchmarkSteps"] = 3
    cfg["benchmarkStepIdx"] = 1
    backend = DuctileBackend()
    backend.run({}, cfg, lambda *a, **kw: (str(csv_path), 0))

    assert any("step-01" in p for p in log_paths)


_SEED_SPACE = {
    "DepthU": [64, 128],
    "WorkGroupMapping": [1, 8, 16],
    "group_0": [
        {"MatrixInstruction": [16, 16, 32, 1, 1, 4, 4, 2, 2]},
        {"MatrixInstruction": [16, 16, 32, 1, 1, 8, 8, 2, 2]},
        {"MatrixInstruction": [16, 16, 32, 1, 1, 8, 8, 2, 2], "ClusterDim": [4, 4]},
    ],
}


def test_seed_individuals_maps_parameters_onto_variables():
    seed = {"DepthU": 128, "WorkGroupMapping": 1, "MatrixInstruction": [16, 16, 32, 1, 1, 8, 8, 2, 2],
            "ClusterDim": [4, 4], "TransposeLDS": 1}
    (ind,) = ductile_backend_mod._seed_individuals(_SEED_SPACE, [seed])
    assert ind.X == {"DepthU": 1, "WorkGroupMapping": 0, "group_0": 2}


def test_seed_individuals_prefers_the_most_specific_group_entry():
    seed = {"DepthU": 64, "WorkGroupMapping": 8, "MatrixInstruction": [16, 16, 32, 1, 1, 8, 8, 2, 2]}
    (ind,) = ductile_backend_mod._seed_individuals(_SEED_SPACE, [seed])
    assert ind.X["group_0"] == 1


def test_seed_individuals_takes_tensile_defaults_for_parameters_a_seed_leaves_out():
    space = {"WorkGroupMapping": [1, ductile_backend_mod.defaultSolution["WorkGroupMapping"]]}
    (ind,) = ductile_backend_mod._seed_individuals(space, [{}])
    assert ind.X == {"WorkGroupMapping": 1}


@pytest.mark.parametrize("seed, problem", [
    ({"WorkGroupMapping": 8, "MatrixInstruction": [16, 16, 32, 1, 1, 4, 4, 2, 2], "DepthU": None}, "DepthU=None not in"),
    ({"DepthU": 32, "WorkGroupMapping": 8, "MatrixInstruction": [16, 16, 32, 1, 1, 4, 4, 2, 2]}, "DepthU=32 not in"),
    ({"DepthU": 64, "WorkGroupMapping": 8, "MatrixInstruction": [32, 16, 128, 1, 1, 8, 4, 2, 2]},
     "group_0: no entry matches"),
])
def test_seed_individuals_rejects_a_seed_outside_the_space(seed, problem):
    with pytest.raises(ValueError, match=problem):
        ductile_backend_mod._seed_individuals(_SEED_SPACE, [seed])


def test_seed_individuals_takes_defaults_tensile_reads_without_a_table_entry():
    (ind,) = ductile_backend_mod._seed_individuals({"TDMFuse": [1, 0]}, [{}])
    assert ind.X == {"TDMFuse": 1}


def test_seed_individuals_reports_a_variable_without_seed_value_or_default():
    with pytest.raises(ValueError, match="NotATensileParameter: missing"):
        ductile_backend_mod._seed_individuals({"NotATensileParameter": [1, 2]}, [{}])


_MI_A = [16, 16, 32, 1, 1, 4, 4, 2, 2]
_MI_B = [16, 16, 32, 1, 1, 8, 8, 2, 2]


def _widen(seed, fork=None, groups=None, constants=None, weights=None, tile_params=()):
    fork = {"DepthU": [64, 128]} if fork is None else fork
    groups = [[{"MatrixInstruction": _MI_A, "SourceSwap": 1}, {"MatrixInstruction": _MI_B, "SourceSwap": 1}]] \
        if groups is None else groups
    seed = {"DepthU": 64, "MatrixInstruction": _MI_A, "SourceSwap": 1, **seed}
    new_groups, new_weights, added = ductile_backend_mod._widen_for_seeds(
        fork, groups, constants or {}, weights, [seed], tile_params)
    return fork, new_groups, new_weights, added


def test_widen_for_seeds_adds_a_seed_value_to_a_forked_parameter():
    fork, groups, _, added = _widen({"DepthU": 256})
    assert fork["DepthU"] == [64, 128, 256]
    assert len(groups[0]) == 2 and added == ["DepthU=[64, 128, 256]"]


def test_widen_for_seeds_forks_a_constant_the_seed_differs_from():
    fork, _, _, _ = _widen({"StaggerU": 0}, constants={"StaggerU": 32})
    assert fork["StaggerU"] == [32, 0]


def test_widen_for_seeds_offers_tensile_default_for_a_forked_parameter_the_seed_leaves_out():
    default = ductile_backend_mod.defaultSolution["WorkGroupMapping"]
    fork, _, _, _ = _widen({}, fork={"DepthU": [64], "WorkGroupMapping": [default + 1, default + 2]})
    assert fork["WorkGroupMapping"] == [default + 1, default + 2, default]


def test_widen_for_seeds_forks_a_constant_that_differs_from_the_default_a_seed_leaves_out():
    default = ductile_backend_mod.defaultSolution["SwInstructionPrefetch"]
    fork, _, _, _ = _widen({}, constants={"SwInstructionPrefetch": default + 1, "DepthU": 64})
    assert fork["SwInstructionPrefetch"] == [default + 1, default]


def test_widen_for_seeds_adds_the_seed_tile_with_the_least_likely_weight():
    mi = [16, 16, 32, 1, 1, 8, 4, 2, 2]
    _, groups, weights, _ = _widen({"MatrixInstruction": mi}, weights=[{"group_0": [1.0, 3.0]}])
    assert groups[0][-1] == {"MatrixInstruction": mi, "SourceSwap": 1}
    assert weights == [{"group_0": [1.0, 3.0, 3.0]}]


def test_widen_for_seeds_keeps_tile_parameters_on_the_seed_tile():
    fork, groups, _, _ = _widen({"InitCIterWmma": 0}, fork={"DepthU": [64, 128], "InitCIterWmma": [-1, 1]},
                                   tile_params={"InitCIterWmma"})
    assert fork["InitCIterWmma"] == [-1, 1]
    assert groups[0][-1] == {"MatrixInstruction": _MI_A, "SourceSwap": 1, "InitCIterWmma": 0}
    assert len(groups[0]) == 3


def test_widen_for_seeds_leaves_a_space_that_holds_the_seed_alone():
    fork, groups, weights, added = _widen({}, weights=[{"group_0": [1.0, 2.0]}])
    assert fork == {"DepthU": [64, 128]} and len(groups[0]) == 2 and weights == [{"group_0": [1.0, 2.0]}]
    assert added == []


def test_widened_space_maps_the_seed():
    seed = {"DepthU": 256, "MatrixInstruction": [16, 16, 32, 1, 1, 8, 4, 2, 2], "SourceSwap": 1, "InitCIterWmma": 0}
    fork = {"DepthU": [64, 128], "InitCIterWmma": [-1, 1]}
    groups, _, _ = ductile_backend_mod._widen_for_seeds(
        fork, [[{"MatrixInstruction": _MI_A, "SourceSwap": 1}, {"MatrixInstruction": _MI_B, "SourceSwap": 1}]],
        {}, None, [seed], {"InitCIterWmma"})
    (ind,) = ductile_backend_mod._seed_individuals({**fork, "group_0": groups[0]}, [seed])
    assert fork["DepthU"][ind.X["DepthU"]] == 256
    assert groups[0][ind.X["group_0"]] == {"MatrixInstruction": seed["MatrixInstruction"], "SourceSwap": 1,
                                           "InitCIterWmma": 0}


@pytest.mark.parametrize("top_k, expect_rerank", [(0, False), (1, False), (3, True)])
def test_verification_reranks_the_top_candidates_under_the_given_globals(monkeypatch, tmp_path, top_k, expect_rerank):
    csv_path = tmp_path / "results.csv"
    _write_csv(csv_path, {"Cijk_0": [5.0]})
    verified = []
    top_requests = []

    class FakeGA:
        def __init__(self, *a, **kw):
            self._evaluate = kw["evaluate"]

        def optimize(self):
            self._evaluate([{"a": 0}])
            return [{"a": 0}], np.array([1.0], dtype=np.float32)

        def top(self, k):
            top_requests.append(k)
            return [{"a": i} for i in range(k)]

        def evaluate(self, best):
            verified.append((list(best), ductile_backend_mod.globalParameters.get("SleepPercent"),
                             "RerankOnlyKey" in ductile_backend_mod.globalParameters))
            return np.zeros(len(best), dtype=np.float32)

    monkeypatch.setattr("tensilelite.backends.ductile_backend.GeneticAlgorithm", FakeGA)
    monkeypatch.setattr("tensilelite.backends.ductile_backend._generate_ga_solutions",
                        lambda _pt, _cp, inds, *a, **kw: [types.SimpleNamespace() for _ in inds])
    monkeypatch.setitem(ductile_backend_mod.globalParameters, "SleepPercent", 50)
    config = _base_merged_config()
    config["rerank"] = {"top_k": top_k, "global_parameters": {"SleepPercent": 0, "RerankOnlyKey": 1}}
    _patch_primitives(monkeypatch, config)

    DuctileBackend().run({}, _make_benchmark_config(tmp_path), lambda *a, **kw: (str(csv_path), 0))

    if expect_rerank:
        assert top_requests == [3]
        assert verified == [([{"a": 0}, {"a": 1}, {"a": 2}], 0, True)]
    else:
        assert top_requests == []
        assert verified == [([{"a": 0}], 50, False)]
    assert ductile_backend_mod.globalParameters["SleepPercent"] == 50
    assert "RerankOnlyKey" not in ductile_backend_mod.globalParameters


def test_verification_rerank_keeps_one_kernel_for_a_single_objective(monkeypatch, tmp_path):
    csv_path = tmp_path / "results.csv"
    _write_csv(csv_path, {"Cijk_0": [5.0, 5.0]})
    verified = []

    class FakeGA:
        def __init__(self, *a, **kw):
            self._evaluate = kw["evaluate"]

        def optimize(self):
            self._evaluate([{"a": 0}])
            return [{"a": 0}], np.array([1.0], dtype=np.float32)

        def top(self, k):
            return [{"a": 1}, {"a": 0}, {"a": 2}][:k]

        def evaluate(self, best):
            verified.append(list(best))
            # Two sizes; {"a": 2} has the best mean relative score.
            table = {0: [10.0, 4.0], 1: [4.0, 10.0], 2: [9.0, 9.0]}
            return np.array([[table[x["a"]][size] for x in best] for size in range(2)], dtype=np.float32)

    monkeypatch.setattr("tensilelite.backends.ductile_backend.GeneticAlgorithm", FakeGA)
    monkeypatch.setattr("tensilelite.backends.ductile_backend._generate_ga_solutions",
                        lambda _pt, _cp, inds, *a, **kw: [types.SimpleNamespace() for _ in inds])
    config = _base_merged_config()
    config["soo"] = True
    config["rerank"] = {"top_k": 3, "global_parameters": {}}
    _patch_primitives(monkeypatch, config)

    DuctileBackend().run({}, _make_benchmark_config(tmp_path), lambda *a, **kw: (str(csv_path), 0))

    assert verified == [[{"a": 0}, {"a": 1}, {"a": 2}], [{"a": 2}]]


def test_verification_rerank_measures_a_shared_kernel_once(monkeypatch, tmp_path):
    csv_path = tmp_path / "results.csv"
    _write_csv(csv_path, {"Cijk_0": [5.0]})
    verified = []

    class FakeGA:
        def __init__(self, *a, **kw):
            self._evaluate = kw["evaluate"]

        def optimize(self):
            self._evaluate([{"a": 0}])
            return [{"a": 0}], np.array([1.0], dtype=np.float32)

        def top(self, k):
            return [{"a": 0}, {"a": 1}, {"a": 2}][:k]

        def evaluate(self, best):
            verified.append(list(best))
            return np.ones(len(best), dtype=np.float32)

    # {"a": 1} differs from {"a": 0} only in a runtime argument, so it builds no kernel of its own.
    monkeypatch.setattr("tensilelite.backends.ductile_backend.GeneticAlgorithm", FakeGA)
    monkeypatch.setattr("tensilelite.backends.ductile_backend._generate_ga_solutions",
                        lambda _pt, _cp, inds, *a, **kw: [None if x == {"a": 1} else types.SimpleNamespace()
                                                          for x in inds])
    config = _base_merged_config()
    config["rerank"] = {"top_k": 3, "global_parameters": {}}
    _patch_primitives(monkeypatch, config)

    DuctileBackend().run({}, _make_benchmark_config(tmp_path), lambda *a, **kw: (str(csv_path), 0))

    assert verified == [[{"a": 0}, {"a": 2}]]
