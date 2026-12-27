# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Bespoke kernels that differ in code have different names.

Stock kernel names leave out GlobalSplitU, StaggerU and the host-argument support
flags, because stock code does not depend on them. A BespokeNarrowing kernel drops a
loop-exit check or its stagger code depending on them, and one library builds a name
only once: with a shared name, one of two such solutions would launch the other's code.
"""
import pytest
import yaml

import codegen_harness as H
from bespoke_codegen_common import DATA, variant

pytestmark = pytest.mark.unit
RECIPE = "bf16_streamk.yaml"
EXACT_K = {"BespokeNarrowing": True, "AssertSizeEqual": {3: 196608},
           "AssertSummationElementMultiple": 256}


def support(**changes):
    params = yaml.safe_load((DATA / RECIPE).read_text())["Solutions"][0]["InternalSupportParams"]
    return {"InternalSupportParams": dict(params, **changes)}


SPLIT = {"StreamK": 0, "WorkGroupMappingXCC": 1}
PAIRS = {
    "global_split": (dict(SPLIT, GlobalSplitU=1, **support(SupportUserGSU=False)),
                     dict(SPLIT, GlobalSplitU=2, **support(SupportUserGSU=False))),
    "host_split": (dict(SPLIT, GlobalSplitU=1, **support(SupportUserGSU=False)),
                   dict(SPLIT, GlobalSplitU=1, **support(SupportUserGSU=True))),
    "stagger": ({}, {"StaggerU": 32, "StaggerUStride": 256}),
    "host_stagger": ({}, support(SupportCustomStaggerU=True)),
}


def record(path):
    from tensilelite.SolutionStructs.Naming import getKernelNameMin, getKeyNoInternalArgs

    solution, = H.solutions_from_logic(path)
    assert solution["Valid"]
    (_, source, error), = H.emit_kernels_from_logic(path)
    assert error == 0
    name = getKernelNameMin(solution, False)
    return name, getKeyNoInternalArgs(solution, False), source.replace(name, "KERNEL")


@pytest.mark.parametrize("pair", PAIRS.values(), ids=PAIRS)
def test_different_bespoke_code_has_different_names(pair, tmp_path):
    first, second = (record(variant(RECIPE, tmp_path / f"{i}.yaml", solution=dict(EXACT_K, **change)))
                     for i, change in enumerate(pair))
    assert first[2] != second[2], "positive control: the two kernels no longer differ in code"
    assert first[0] != second[0], "different code under one kernel name"
    assert first[1] != second[1], "library collection would drop one of the two solutions"


def test_stock_names_ignore_the_same_parameters(tmp_path):
    names = {record(variant(RECIPE, tmp_path / f"{i}.yaml", solution=change))[0]
             for i, change in enumerate(PAIRS["stagger"])}
    assert len(names) == 1
