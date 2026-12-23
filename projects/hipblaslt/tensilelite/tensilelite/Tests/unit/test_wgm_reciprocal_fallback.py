# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""A persistent gfx1250 kernel keeps both WGM reciprocals in SGPRs when it fits, else one, else
none: KernelWriter._getKernelSource generates it again rather than reject it for SGPRs. The
kernel it keeps is the one generated at that count from the start. CPU only, no GPU."""

import re

import pytest

from test_PrefetchAcrossPersistent import _emit_asm, _gp_gfx1250  # noqa: F401  (fixture)

from tensilelite.Components.WorkAssignment import WorkAssignment
from tensilelite.Components.WorkGroupMappingAlgos import WGM_RECIPROCALS
from tensilelite.KernelWriter import KernelWriter

pytestmark = pytest.mark.unit

MAX_SGPR = 106  # gfx1250

# test_PrefetchAcrossPersistent's tightest persistent kernels: MX F8F4 TDM, MT32x32x256, SIA4,
# PAP0. StreamK 4 is at 106 of 106 SGPRs with both reciprocals and 104 with one; StreamK 5 at
# 106 with both or one (the SGPR given back only fills an alignment hole) and 105 with none.
_TIGHT = dict(mi=[16, 16, 128, 1, 1, 1, 1, 2, 2], DepthU=256, StreamKForceDPOnly=0,
              ScheduleIterAlg=4, PrefetchAcrossPersistent=0, ForceDisableShadowInit=True,
              ClusterLocalRead=0, SuppressNoLoadLoop=False)
# Per tile, each WGM sign: 2 reciprocals kept, 1, none (today's three udiv32).
_PER_TILE = {2: 26, 1: 35, 0: 65}
# Waits and nops the hazard passes put between those instructions.
_FILLER = ("s_nop", "s_delay_alu", "s_wait_alu", "s_set_vgpr_msb")


def _kept(asm):
    """The WGM reciprocals the kernel keeps in SGPRs."""
    return sum(bool(re.search(r"^\.set sgpr%s," % name, asm, re.M)) for name in WGM_RECIPROCALS)


def _num_sgpr(asm):
    return int(re.search(r"/\* Num SGPR\s*=\s*(\d+)", asm)[1])


def _per_tile(asm):
    """(instructions, fillers) of every WGM < 0 band branch of the kernel."""
    counts, lines = [], asm.splitlines()
    for i, line in enumerate(lines):
        if line.rstrip().endswith("// abs(WGM)"):
            code = []
            for text in (l.split("//")[0].strip() for l in lines[i + 1:]):
                if text.startswith("s_branch label_WGM"):
                    break
                if text and not text.endswith(":"):
                    code.append(text)
            fillers = sum(text.startswith(_FILLER) for text in code)
            counts.append((len(code) - fillers, fillers))
    return sorted(set(counts))


@pytest.fixture
def generate(_gp_gfx1250, gfx1250_iim, assembler, capsys, monkeypatch):
    """generate(streamK, kept=None, pressure=0) -> (assembly or "", printed output).

    kept: the WGM reciprocals the writer starts from (default: its own, 2). pressure: that many
    more SGPRs live for the whole kernel, set up with the other persistent SGPRs.
    """
    register = WorkAssignment.registerRequirements

    def run(streamK, kept=None, pressure=0):
        def registerRequirements(self, writer, kernel, unaligned, aligned):
            register(self, writer, kernel, unaligned, aligned)
            unaligned.extend("TestPressure%u" % i for i in range(pressure))
        with monkeypatch.context() as m:
            m.setattr(WorkAssignment, "registerRequirements", registerRequirements)
            if kept is not None:
                m.setattr(KernelWriter, "wgmReciprocalSgprs", kept)
            sol, asm = _emit_asm(gfx1250_iim, assembler, StreamK=streamK, **_TIGHT)
        assert sol.get("Valid")
        return asm or "", capsys.readouterr().out
    return run


@pytest.mark.parametrize("streamK", [4, 5])
def test_both_kept_where_they_fit(generate, streamK):
    """At 106 of 106 SGPRs the tight kernels keep both reciprocals, generated once as before."""
    asm, out = generate(streamK)
    assert _kept(asm) == 2 and _num_sgpr(asm) == MAX_SGPR
    assert [n for n, _ in _per_tile(asm)] == [_PER_TILE[2]]
    assert "overflowed" not in out and "WARNING" not in out


@pytest.mark.parametrize("streamK", [4, 5])
def test_levels_on_one_kernel(generate, streamK):
    """The same kernel keeping 2, 1 and 0 reciprocals: per-tile instructions 26, 35, 65, and
    never more SGPRs for fewer reciprocals."""
    rows = {}
    for kept in (2, 1, 0):
        asm, out = generate(streamK, kept)
        assert _kept(asm) == kept, out
        rows[kept] = (_num_sgpr(asm), _per_tile(asm))
    print("\nStreamK %u: kept  Num SGPR  per-tile (instructions, waits and nops)" % streamK)
    for kept, (sgprs, perTile) in rows.items():
        print("%13u  %8u  %s" % (kept, sgprs, perTile))
    for kept, (sgprs, perTile) in rows.items():
        assert [n for n, _ in perTile] == [_PER_TILE[kept]]
    assert rows[2][0] >= rows[1][0] >= rows[0][0] and rows[2][0] > rows[0][0]


@pytest.mark.parametrize("streamK", [4, 5])
def test_out_of_sgprs_keeps_fewer(generate, streamK):
    """More SGPR pressure, one SGPR at a time, until the kernel is rejected: it keeps 2, then 1,
    then 0 reciprocals, never more again, and is rejected only once none fits. Each kept kernel
    is the one generated at that count from the start, and nothing is reported for it."""
    levels = []
    for pressure in range(1, 8):
        asm, out = generate(streamK, pressure=pressure)
        if not asm:
            # Rejected for SGPRs (error 2), as every kernel out of SGPRs was before.
            assert "Failed to generate" in out and "resulted in error 2" in out
            break
        kept = _kept(asm)
        levels.append(kept)
        assert _num_sgpr(asm) <= MAX_SGPR
        assert "overflowed" not in out and "WARNING" not in out
        if kept < 2:
            assert asm == generate(streamK, kept, pressure)[0]
    else:
        pytest.fail("never out of SGPRs: %s" % levels)
    print("\nStreamK %u: reciprocals kept at pressure 1, 2, ...: %s, then rejected" % (streamK, levels))
    assert levels == sorted(levels, reverse=True) and {1, 0} <= set(levels)
