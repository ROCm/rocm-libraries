# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Kernels of an existing Tensile tuning config, as seeds for the Ductile GA."""

from pathlib import Path
from typing import Any, Dict, List, Union

import yaml


def load_seed_kernels(path: Union[str, Path]) -> List[Dict[str, Any]]:
    """Read one kernel per benchmark problem of a Tensile config, as ``{parameter: value}`` dicts.

    A kernel takes the first value of each common and fork parameter of the problem's first benchmark step, and
    the first entry of each ``Groups`` dimension. Ductile widens its search space to hold each seed and puts it in
    the first generation; parameters a seed leaves out take Tensile's defaults there, as they did in this config.
    """
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}
    seeds = []
    for problem in config.get("BenchmarkProblems") or []:
        steps = [s for s in problem[1:] if isinstance(s, dict) and s.get("ForkParameters")]
        if not steps:
            continue
        seed: Dict[str, Any] = {}
        for item in steps[0].get("BenchmarkCommonParameters") or []:
            seed.update({name: values[0] for name, values in item.items() if values})
        for item in steps[0]["ForkParameters"]:
            for name, values in item.items():
                if name == "Groups":
                    for dim in values or []:
                        if dim:
                            seed.update(dim[0])
                elif values:
                    seed[name] = values[0]
        if seed:
            seeds.append(seed)
    if not seeds:
        raise ValueError(f"{path}: no ForkParameters to seed the GA with")
    return seeds
