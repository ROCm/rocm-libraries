# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The v_perm selector register of a scale tensor exists iff a scale fix-up needs it (gfx950 mxfp8 subtile).

TileInfo.scalePermNeedsSelector decides whether the selector is allocated and set up; the fix-up loop of
InstructionEmitter.emit_scale_fix decides which fix-ups are emitted (it skips scaleFixIsIdentity ones and
raises OddScaleSchemeError for a fix-up with no selector).  The two rules are written apart, so this sweeps
the tile counts of the A dimension, with and without the 2D A scale, and compares them on the emitted kernels:
a selector with no fix-up wastes a register, a fix-up with no selector is an error.
"""

import re

import pytest

from subtile_mxfp8_odd_test_helpers import SINGLE_PERIOD, emit_solution, make_params

from tensilelite.SolutionStructs.Solution import Solution

pytestmark = pytest.mark.unit

_TILES_M = range(1, 10)
# One wave in M gives the "perm" scheme; two waves with 3+ tiles give "modtile"; N stays even (no scheme).
_WAVES_M = (1, 2)
_SCALE_A = {"1D": 32, "2D": [32, 32]}
_SELECTOR_SETUP = "scale%s: v_perm selector"
_FIXUP = re.compile(r"^v_perm_b32 .*// scale(MXS[AB])\[", re.M)

_CASES = [(tilesM, wavesM, layout) for layout in _SCALE_A for wavesM in _WAVES_M for tilesM in _TILES_M]
_IDS = ["%s_%dtiles_%dwaves" % (layout, tilesM, wavesM) for tilesM, wavesM, layout in _CASES]


def _emitCase(gfx950_iim, assembler, tilesM, wavesM, layout):
    mi = [16, 16, 128, 1, 1, tilesM, 4, wavesM, 2]
    params = make_params(gfx950_iim, mi, **SINGLE_PERIOD)
    params["ProblemType"]["MXBlockA"] = _SCALE_A[layout]
    sol = Solution(params, False, True, False, assembler, gfx950_iim)
    if not sol.get("Valid"):
        pytest.skip("solution rejected: %s" % (mi,))
    return emit_solution(assembler, sol)


@pytest.mark.parametrize("tilesM, wavesM, layout", _CASES, ids=_IDS)
def test_selector_exists_iff_a_fixup_needs_it(gfx950_iim, assembler, tilesM, wavesM, layout):
    asm = _emitCase(gfx950_iim, assembler, tilesM, wavesM, layout)
    fixed = {m.group(1) for m in _FIXUP.finditer(asm)}
    for tc in ("MXSA", "MXSB"):
        hasSelector = (_SELECTOR_SETUP % tc) in asm
        assert hasSelector == (tc in fixed), "%s: selector %s, fix-ups %s" % (tc, hasSelector, tc in fixed)


@pytest.mark.parametrize("tilesM, hasSelector", [(1, False), (3, True)])
def test_the_2d_a_scale_keeps_a_selector_only_for_three_or_more_perm_tiles(gfx950_iim, assembler, tilesM, hasSelector):
    # Pins both outcomes so the sweep cannot pass with no fix-ups and no selectors anywhere.
    asm = _emitCase(gfx950_iim, assembler, tilesM, 1, "2D")
    assert ((_SELECTOR_SETUP % "MXSA") in asm) == hasSelector
