# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from pathlib import Path

import pytest
import yaml

from config_harness import assert_assembles, emit_kernels_from_config

pytestmark = pytest.mark.unit


def test_medium_mxf4_overlaps_three_bank_prefetch_without_module_options(tmp_path):
    medium = (
        Path(__file__).resolve().parents[4]
        / "Utilities/tensile_generator/perf_yamls/gfx1250/medium/mxf4_tn_medium.yaml"
    )
    config = yaml.safe_load(medium.read_text())
    forks = config["BenchmarkProblems"][0][1]["ForkParameters"]
    next(fork for fork in forks if "DepthU" in fork)["DepthU"] = [512]
    forks.append({"TDMPlusLdsBuf": [1]})
    variant = tmp_path / medium.name
    variant.write_text(yaml.safe_dump(config))

    [(name, source, error)] = emit_kernels_from_config(
        variant, limit=1, arch="gfx1250", canonical=False
    )
    assert error == 0
    loop = source.split("label_LoopBeginL:", 1)[1].split("label_LoopEndL:", 1)[0]
    instructions = [line.strip() for line in loop.splitlines()]
    wmmas = [i for i, line in enumerate(instructions) if line.startswith("v_wmma")]
    assert len(wmmas) == 64

    # Both launches and nine next-trip reads issue between WMMA 53 and 54.
    overlap = instructions[wmmas[52] + 1 : wmmas[53]]
    assert sum(line.startswith("tensor_load_to_lds ") for line in overlap) == 2
    assert sum(line.startswith("ds_load_") for line in overlap) == 9
    assert sum(line.startswith("ds_load_") for line in instructions[wmmas[-1] + 1 :]) == 17
    assert sum(line.startswith("s_barrier_signal -3") for line in instructions) == 1
    assert sum(line.startswith("s_barrier_wait -3") for line in overlap) == 1
    assert_assembles(source, name)
