#!/usr/bin/env python3

# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""
Per-problem fitting of dense GEMM configs whose pipeline has shape traits (gemm_utils).

A dense TDM pipeline fixes its wide traits (wide_a, wide_b, wide_e: 64-bit tile offsets for
operands past 2^31 elements or bytes) at compile time, and the dispatcher selects a kernel only
for problems that need exactly its wide traits. A sweep JSON opts its TDM pipelines into fitting
with a "pipeline_tuning_config" section per pipeline, and the sweep driver's --shape-specialize
fits each of their configs to each problem, as for the MX TDM pipelines (mx_gemm_shape_fit):

  "pipeline_tuning_config": {"comp_tdm": {}, "comp_tdm_ra": {}}

The dense TDM pipelines take no tuning besides the traits fitting sets, so their sections are
empty. A section applies to every ring variant of its pipeline (comp_tdm_ra_s3r2, ...).

  sweep_tuning_sections(config_path)    : a sweep JSON's sections, checked
  fit_to_problem(cfg, M, N, K)          : the config that runs one problem
  specialize_configs(configs, problems) : the unique configs and the ones each problem runs
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from dispatcher_common import specialize_configs as _specialize_configs
from gemm_utils import GemmKernelConfig, _codegen_common, large_operand

#: The traits fitting sets per problem; a sweep must not set them.
SHAPE_KEYS = ("wide_a", "wide_b", "wide_e")


def sweep_tuning_sections(config_path) -> Dict[str, Dict]:
    """The "pipeline_tuning_config" sections of a sweep JSON ({} when it has none), keyed by
    pipeline. A section of a pipeline without shape traits, a shape key or any other key in a
    section raises ValueError."""
    sections = json.loads(Path(config_path).read_text()).get("pipeline_tuning_config")
    if sections is None:
        return {}
    if not isinstance(sections, dict):
        raise ValueError(
            f'{config_path}: "pipeline_tuning_config" must map pipelines to sections'
        )
    tdm = _codegen_common().TDM_PIPELINES
    for pipeline, section in sections.items():
        if pipeline not in tdm:
            raise ValueError(
                f"{config_path}: pipeline_tuning_config: {pipeline} has no shape traits "
                f"(fitted: {list(tdm)})"
            )
        if not isinstance(section, dict):
            raise ValueError(
                f"{config_path}: pipeline_tuning_config.{pipeline} must be a section"
            )
        shape = [k for k in section if k in SHAPE_KEYS]
        if shape:
            raise ValueError(
                f"{config_path}: pipeline_tuning_config.{pipeline}: {', '.join(shape)} are "
                "set per problem by fitting; remove them"
            )
        if section:
            raise ValueError(
                f"{config_path}: pipeline_tuning_config.{pipeline} takes no tuning keys, "
                f"got {', '.join(section)}"
            )
    return sections


def fit_to_problem(
    cfg: GemmKernelConfig, M: int, N: int, K: int
) -> Optional[GemmKernelConfig]:
    """The config that runs an M x N x K problem: a copy with exactly the wide traits the
    problem needs (GemmKernelConfig.with_wide_traits), or None if the kernel cannot have them
    (wide_reject_reason) or one tile's span of a wide A or B still reaches the limit, the
    dispatcher's checks (generated_gemm_sizes_supported)."""
    fitted = cfg.with_wide_traits(M, N, K)
    if fitted.wide_reject_reason:
        return None
    if fitted.wide_a and large_operand(min(M, cfg.tile_m), K, cfg.dtype_a):
        return None
    if fitted.wide_b and large_operand(min(N, cfg.tile_n), K, cfg.dtype_b):
        return None
    return fitted


def specialize_configs(
    configs: List[GemmKernelConfig], problems
) -> Tuple[List[GemmKernelConfig], List[List[int]], List[int]]:
    """Fit each config to each problem (fit_to_problem); a config that cannot run a problem is
    dropped for it, and problems that need the same traits share one config.

    Returns (unique_configs, per_problem_indices, dropped): per_problem_indices[i] lists the
    indexes into unique_configs that run problems[i] (dicts or objects with M, N and K), and
    dropped[i] counts the configs dropped for it.
    """
    return _specialize_configs(configs, problems, fit_to_problem, lambda c: c.name)
