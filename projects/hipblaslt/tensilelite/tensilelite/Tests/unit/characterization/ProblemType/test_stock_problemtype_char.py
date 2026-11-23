# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Keyless ProblemType inputs retain develop's accepted state and name.

Goldens were serialized from develop before bespoke-kernel support, not from the changed parser.
Restoring stock activation normalization and gating the grouped-beta/bias
refusals makes these pass. Applying those rules to keyless inputs breaks them.
"""
from pathlib import Path

import pytest
import yaml

from tensilelite.SolutionStructs.Problem import ProblemType

pytestmark = pytest.mark.unit
_DATA = Path(__file__).resolve().parents[2] / "test_data" / "stock_problemtype.yaml"
_CONFIGS = yaml.safe_load(_DATA.read_text())


@pytest.mark.parametrize("name", list(_CONFIGS))
def test_stock_problem_type_construction(name, norm, snapshot):
    problem = ProblemType(_CONFIGS[name], False)
    assert {"str": str(problem), "state": norm(problem)} == snapshot
