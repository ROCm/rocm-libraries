# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The FFM test categories in test_categories.yaml.

ffm-quick (per-PR) leaves out configs marked ffm_full or ffm_fail; ffm-full runs every
config, so a config with either mark still has a category that runs it under FFM.
"""

from pathlib import Path

import yaml

TENSILELITE = Path(__file__).resolve().parents[3]  # projects/hipblaslt/tensilelite
CATEGORIES = yaml.safe_load((TENSILELITE / "test_categories.yaml").read_text())


def test_ffm_full_differs_from_ffm_quick_only_by_the_excluded_markers():
    """Keep ffm-full from drifting away from the per-PR suite it backs up."""
    categories = CATEGORIES["test_categories"]
    quick, full = dict(categories["ffm-quick"]), dict(categories["ffm-full"])
    assert quick.pop("exclude_markers") == ["ffm_full", "ffm_fail"]
    assert "exclude_markers" not in full
    for name in ("description", "labels"):
        quick.pop(name), full.pop(name)
    assert quick == full


def test_ffm_full_has_a_per_test_timeout():
    # Without an entry, pytest_runner.py runs the category with no per-test timeout.
    assert CATEGORIES["execution_settings"]["category_timeouts"]["ffm-full"] > 0
