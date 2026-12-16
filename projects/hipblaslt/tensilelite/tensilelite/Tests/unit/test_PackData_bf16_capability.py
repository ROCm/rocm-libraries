# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from rocisa import rocIsa

from gpu_test_helpers import init_rocisa
from tensilelite.Components.PackData import PackData_BF16

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("width", [1, 4])
@pytest.mark.parametrize("has_bf16_cvt", [False, True])
def test_bf16_packer_reuses_supplied_capability(monkeypatch, width, has_bf16_cvt):
    init_rocisa("gfx950", 64)
    caps = Mock(return_value={"HasBF16CVT": has_bf16_cvt})
    monkeypatch.setattr(rocIsa, "getInstance", lambda: SimpleNamespace(getAsmCaps=caps))
    scratch = SimpleNamespace(vgprBf16Temp=61, vgprBf16Inc=62, vgprFp32Nan=63, vgprBf16Mask=64)
    pack = PackData_BF16()

    implicit = str(pack(width, 10, 20, scratch, 10, 2))
    caps.assert_called_once_with()
    caps.reset_mock()

    explicit = str(pack(width, 10, 20, scratch, 10, 2, hasBF16CVT=has_bf16_cvt))
    caps.assert_not_called()
    assert explicit == implicit
    assert ("v_cvt_pk_bf16_f32" in explicit) == has_bf16_cvt
