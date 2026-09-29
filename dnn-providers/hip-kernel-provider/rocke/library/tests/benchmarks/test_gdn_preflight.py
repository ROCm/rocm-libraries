# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import importlib.util
from pathlib import Path

import pytest

_SOURCE = Path(__file__).resolve().parents[2] / "benchmarks/gfx950/gdn/preflight_gdn_environment.py"
_SPEC = importlib.util.spec_from_file_location("gdn_preflight", _SOURCE)
assert _SPEC and _SPEC.loader
module = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(module)


def test_requires_full_revision():
    with pytest.raises(ValueError, match="40-hex"):
        module._validate_revision("abc123")


def test_hardware_requires_exactly_one_gpu_and_known_uuid(monkeypatch):
    class Cuda:
        @staticmethod
        def device_count(): return 2
    class Torch:
        cuda = Cuda()
    with pytest.raises(RuntimeError, match="exactly one visible GPU"):
        module._hardware_facts(Torch())

    class Props:
        name = "AMD Instinct MI355X"
        uuid = None
    Cuda.device_count = staticmethod(lambda: 1)
    Cuda.get_device_properties = staticmethod(lambda _: Props())
    with pytest.raises(RuntimeError, match="GPU UUID"):
        module._hardware_facts(Torch())
