# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""DUCTILE_SEED and DUCTILE_RERANK_TOP_K reach the Ductile Backend.Config."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from geko.config_generator import config_sections_generator as csg
from geko.config_generator import output_writer as ow
from geko.config_generator.constants import DUCTILE_RERANK_GLOBAL_PARAMETERS, HARDWARE_MAP
from geko.config_generator.seed_kernels import load_seed_kernels
from geko.config_generator.shared_utils import ConfigEntry, ForkParameter
from geko.schemas import GemmConfig, GemmType

_MI = [16, 16, 32, 1, 1, 8, 8, 2, 2]

_TUNING_CONFIG = {
    "GlobalParameters": {"EnqueuesPerSync": 1000},
    "BenchmarkProblems": [[
        {"OperationType": "GEMM", "DataType": "F8"},
        {
            "InitialSolutionParameters": None,
            "BenchmarkCommonParameters": [{"KernelLanguage": ["Assembly"]}],
            "ForkParameters": [
                {"Groups": [[{"MatrixInstruction": _MI, "SourceSwap": True}], [{"StreamK": 0}]]},
                {"DepthU": [256]},
                {"WorkGroupMapping": [1, 8]},
                {"InitCIterWmma": [0]},
            ],
            "BenchmarkFinalParameters": [{"ProblemSizes": [{"Exact": [256, 256, 1, 256]}]}],
        },
    ]],
}


def _write_config(tmp_path: Path, config: dict) -> Path:
    path = tmp_path / "tuned.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def test_load_seed_kernels_takes_the_first_value_of_each_parameter(tmp_path: Path) -> None:
    (seed,) = load_seed_kernels(_write_config(tmp_path, _TUNING_CONFIG))
    assert seed == {"KernelLanguage": "Assembly", "MatrixInstruction": _MI, "SourceSwap": True, "StreamK": 0,
                    "DepthU": 256, "WorkGroupMapping": 1, "InitCIterWmma": 0}


def test_load_seed_kernels_rejects_a_config_without_fork_parameters(tmp_path: Path) -> None:
    path = _write_config(tmp_path, {"BenchmarkProblems": [[{"OperationType": "GEMM"}, {"ForkParameters": []}]]})
    with pytest.raises(ValueError, match="no ForkParameters"):
        load_seed_kernels(path)


def _generator(arch: str, **keys) -> csg.ConfigSectionGenerator:
    gt = GemmType.from_tensile("T", "N", "H", "H", "S")
    cfg = {
        "GemmProblem": GemmConfig(gt, [[256, 256, 1, 256]]),
        "ARCH": arch,
        "CUs": HARDWARE_MAP[arch]["CUs"],
        "XCC": HARDWARE_MAP[arch].get("XCC", 1),
        "EPILOGUES": True,
        "backend": "ductile",
        "search_space": "generic",
        "SIZE_OPTION": 0,
        **keys,
    }
    return csg.ConfigSectionGenerator(cfg)


def test_gfx1250_generic_reranks_by_default() -> None:
    extra = _generator("gfx1250-strict")._ductile_seed_and_rerank()
    assert extra == {"rerank": {"top_k": 8, "global_parameters": DUCTILE_RERANK_GLOBAL_PARAMETERS}}


@pytest.mark.parametrize("arch, top_k", [("gfx1250-strict", 0), ("gfx1250-strict", 1), ("gfx950", None)])
def test_rerank_is_off_when_disabled_or_without_a_budget(arch: str, top_k) -> None:
    assert _generator(arch, DUCTILE_RERANK_TOP_K=top_k)._ductile_seed_and_rerank() == {}


def test_rerank_top_k_overrides_the_budget() -> None:
    extra = _generator("gfx950", DUCTILE_RERANK_TOP_K=4)._ductile_seed_and_rerank()
    assert extra["rerank"]["top_k"] == 4


@pytest.mark.parametrize("top_k", [-1, "8", True])
def test_rerank_top_k_must_be_a_non_negative_integer(top_k) -> None:
    with pytest.raises(ValueError, match="Invalid DUCTILE_RERANK_TOP_K"):
        _generator("gfx1250-strict", DUCTILE_RERANK_TOP_K=top_k)._ductile_seed_and_rerank()


def test_seed_config_becomes_seeds_with_the_tile_parameters(tmp_path: Path) -> None:
    path = _write_config(tmp_path, _TUNING_CONFIG)
    extra = _generator("gfx1250-strict", DUCTILE_SEED=str(path), DUCTILE_RERANK_TOP_K=0)._ductile_seed_and_rerank()
    assert extra == {"seeds": load_seed_kernels(path), "seed_tile_params": ["InitCIterWmma"]}


def test_seed_config_without_a_budget_has_no_tile_parameters(tmp_path: Path) -> None:
    path = _write_config(tmp_path, _TUNING_CONFIG)
    extra = _generator("gfx950", DUCTILE_SEED=str(path))._ductile_seed_and_rerank()
    assert set(extra) == {"seeds"}


def test_build_config_emits_seeds_and_rerank(tmp_path: Path) -> None:
    path = _write_config(tmp_path, _TUNING_CONFIG)
    mi = ForkParameter(name="MatrixInstruction", values=[_MI], metadata={"MT": (64, 64), "wave": (2, 2), "GSU": 1, "LSU": 1})
    groups = ForkParameter(name="Groups", values=[[{"MatrixInstruction": mi}]])
    entry = ConfigEntry(sizes=[[256, 256, 1, 256]], fork_params={"Groups": groups}, nkernels=1,
                        mis_per_size={(256, 256, 1, 256): 1})
    config = _generator("gfx1250-strict", DUCTILE_SEED=str(path)).build_config(
        entry, backend="ductile", config_name="x", cms_priority=False, soo=False)
    assert config["Backend"]["Config"]["seeds"] == load_seed_kernels(path)
    assert config["Backend"]["Config"]["rerank"]["top_k"] == 8


def test_backend_writer_round_trips_nested_config_values(tmp_path: Path) -> None:
    backend = {
        "Name": "Ductile",
        "Config": {
            "soo": False,
            "pop_size": 512,
            "seeds": load_seed_kernels(_write_config(tmp_path, _TUNING_CONFIG)),
            "seed_tile_params": ["InitCIterWmma"],
            "rerank": {"top_k": 8, "global_parameters": dict(DUCTILE_RERANK_GLOBAL_PARAMETERS)},
            "weights": [{"group_0": "[1.0, 2.0]"}],
        },
    }
    writer = ow.TuningConfigWriter()
    parsed = yaml.safe_load("".join(writer._write_backend(backend)))
    assert parsed["Backend"]["Config"] == {**backend["Config"], "weights": [{"group_0": [1.0, 2.0]}]}
