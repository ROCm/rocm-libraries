# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Unit tests for KernelWriter.isStreamKConstantsToVgprEnabled.

Stream-K kernarg constants may be cached in VGPRs only on gfx1250 / gfx1251,
and only for variants that do not reference those constants directly from
SGPRs (keepsConstantsInSgpr=False). StreamKDynamic (SK4) and StreamKHybrid
(SK5) keep them in SGPRs, so the gate must be False for them on every arch.

Guards against an and/or precedence slip that made gfx1250 ignore
keepsConstantsInSgpr ("A or B and not C" parses as "A or (B and not C)").
"""

from types import SimpleNamespace

import pytest

# Prime the component registry before StreamK imports (avoids circular import).
from tensilelite.KernelWriterAssembly import KernelWriterAssembly  # noqa: F401
from tensilelite.Common import IsaVersion
from tensilelite.Components.StreamK import StreamKDynamic, StreamKHybrid, StreamKTwoTileDPFirst
from tensilelite.KernelWriter import KernelWriter

pytestmark = pytest.mark.unit

GFX125X = [(12, 5, 0), (12, 5, 1)]
# StreamK mode -> its tile-processing class.
STREAMK_VARIANTS = {3: StreamKTwoTileDPFirst, 4: StreamKDynamic, 5: StreamKHybrid}
OTHER_ISAS = [(9, 4, 2), (9, 5, 0), (11, 0, 0), (12, 0, 1)]


def _gate(isa, keepsConstantsInSgpr):
  writer = SimpleNamespace(
      states=SimpleNamespace(streamK=SimpleNamespace(keepsConstantsInSgpr=keepsConstantsInSgpr))
  )
  return KernelWriter.isStreamKConstantsToVgprEnabled(writer, {"ISA": IsaVersion(*isa)})


@pytest.mark.parametrize("isa", GFX125X)
def test_gfx125x_caches_constants_only_when_variant_allows(isa):
  assert _gate(isa, keepsConstantsInSgpr=False) is True
  assert _gate(isa, keepsConstantsInSgpr=True) is False


@pytest.mark.parametrize("isa", OTHER_ISAS)
@pytest.mark.parametrize("keeps", [False, True])  
def test_other_archs_never_cache_constants(isa, keeps):
  assert _gate(isa, keepsConstantsInSgpr=keeps) is False


@pytest.mark.parametrize("isa", GFX125X)
@pytest.mark.parametrize("mode, expected", [(3, True), (4, False), (5, False)])
def test_streamk_variants_on_gfx125x(isa, mode, expected):
   keeps = STREAMK_VARIANTS[mode].keepsConstantsInSgpr
   assert _gate(isa, keeps) is expected
