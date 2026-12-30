# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Fixtures of the re-timing tests."""

from __future__ import annotations

import pytest

from geko.optim.retime import variants


def fake_normalize(config: dict, explicit_keys=None, regenerate: bool = True) -> dict:
    """Mimic the selector recipe and the two legality rules the tests rely on."""
    out = dict(config)
    out["_PersistentLoop"] = out.get("TileProcessingStrategy") == "StreamK"
    if explicit_keys is None:
        return out
    if (
        out.get("TileProcessingStrategy") == "DataParallel"
        and out.get("WorkAssignment", "StaticGrid") != "StaticGrid"
    ):
        raise ValueError("DataParallel supports WorkAssignment=StaticGrid only")
    if out.get("WorkGroupMappingXCC") == -1 and out.get("PersistentXCCMapping", 0) != 0:
        raise ValueError("Cannot use auto WGMXCC with SKXCC.")
    return out


@pytest.fixture
def fake_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace TensileLite's execution policy with a recipe that has the two legality rules the tests use."""
    monkeypatch.setattr(variants, "_policy_tools", lambda: (fake_normalize, ValueError))
