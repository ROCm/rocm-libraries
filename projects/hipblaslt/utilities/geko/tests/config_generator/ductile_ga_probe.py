# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""ductile_ga_probe.py <hipblaslt dir> <workload json> <workdir>: build the Ductile GA of a geko job config on CPU.

Configures one gfx950 MXFP8 workload (no tuning), then constructs the GA of its first job config (no validation,
no benchmarking). Runs in its own process because configuring and importing tensilelite change module state that
the other geko tests rely on. Prints a JSON object with the job config path, the weight count and the expanded
group count, and exits non-zero on any error.
"""

import ast
import itertools
import json
import sys
from pathlib import Path

import yaml

from geko.cli import _rows_from_gemm_config_yaml
from geko.pipeline import run_configure


def configure(hipblaslt: Path, workload: dict, workdir: Path) -> Path:
    """The first job YAML geko writes for the workload."""
    workdir.mkdir(parents=True, exist_ok=True)
    list_yaml = workdir / "list.yaml"
    list_yaml.write_text(yaml.safe_dump(workload))
    rows, overrides = _rows_from_gemm_config_yaml(list_yaml, None)
    synthetic = workdir / "synthetic_workload.yaml"
    synthetic.write_text(yaml.safe_dump(rows, default_flow_style=None, sort_keys=False, width=5000))
    run_configure(
        str(hipblaslt),
        str(synthetic),
        devices=[0],
        keep_thr=0,
        arch="gfx950",
        backend="ductile",
        search_space=None,
        workdir=str(workdir / "work"),
        verbose=0,
        config_overrides=overrides,
    )
    jobs = sorted((workdir / "work" / "optimizations").glob("F8BS*.yaml"))
    assert jobs, "geko wrote no job config"
    return jobs[0]


def main(hipblaslt_dir: str, workload_json: str, workdir: str) -> None:
    hipblaslt = Path(hipblaslt_dir)
    job_path = configure(hipblaslt, json.loads(workload_json), Path(workdir))
    sys.path.insert(0, str(hipblaslt / "tensilelite"))
    from tensilelite.BenchmarkStructs import (
        _expandGroupedParameters,
        separateParameters,
    )
    from tensilelite.ductile import config as ductile_config
    from tensilelite.ductile.algorithm import GeneticAlgorithm
    from tensilelite.ductile.core import (
        Crossover,
        Mating,
        Mutation,
        SearchSpace,
        Selection,
        Survival,
    )

    with open(job_path) as f:
        job = yaml.safe_load(f)
    fork = dict(
        itertools.chain(*[x.items() for x in job["BenchmarkProblems"][0][1]["ForkParameters"]])
    )
    groups = _expandGroupedParameters(fork.pop("Groups"))
    _, fork_params = separateParameters(fork)
    for i, group in enumerate(groups):
        if len(group) > 1:
            fork_params[f"group_{i}"] = group
    raw = job["Backend"]["Config"]["weights"][0]["group_0"]
    weights = ast.literal_eval(raw) if isinstance(raw, str) else raw
    print(
        json.dumps({"job": str(job_path), "weights": len(weights), "groups": len(groups[0])}),
        flush=True,
    )

    cfg = ductile_config.update(job["Backend"].get("Config", {}))
    space = SearchSpace(fork_params, valid=lambda *args, **kwargs: True, max_iters=cfg["max_iters"])
    mating = Mating(
        space=space,
        selection=Selection.get(**ductile_config.populate(cfg, "selection")),
        crossover=Crossover.get(**ductile_config.populate(cfg, "crossover")),
        mutation=Mutation(space, **cfg["mutation"]),
        max_iters=cfg["max_iters"],
    )
    GeneticAlgorithm(
        space,
        mating,
        evaluate=lambda individuals: None,
        survival=Survival.get(**ductile_config.populate(cfg, "survival")),
        pop_size=cfg["pop_size"],
        n_gen=cfg["n_gen"],
        soo=cfg["soo"],
        period=cfg["period"],
        tol=cfg["tol"],
        div_thr=cfg["div_thr"],
        seed=cfg["seed"],
        verbose=0,
        weights=cfg["weights"],
        weight_beta=cfg["weight_beta"],
        auto_pop_size=cfg.get("auto_pop_size", True),
    )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
