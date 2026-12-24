# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The tail's TDM descriptor owes two corrections the main loop left on it.

Both are wrong-result-on-the-tail defects whose aligned-K siblings pass, so an asserted
instruction is the only cheap evidence: the GPU arm is the expensive one.
"""
from pathlib import Path

import pytest

from config_harness import assert_assembles, emit_kernels_from_config

pytestmark = pytest.mark.unit

_HERE = Path(__file__).resolve().parent
_NT_FUSE = _HERE / "test_data" / "tdm_tail_nt_fuse_gfx1250.yaml"
_PEEL_GSU = _HERE / "test_data" / "tdm_tail_peel_gsu_gfx1250.yaml"


def _by_fuse(results):
    """`{TDMFuse: source}` -- the kernel name carries `_TDMF1_` only when it is set."""
    return {1 if "_TDMF1_" in source else 0: source for _, source, _ in results}


@pytest.fixture(scope="module")
def nt_fuse_kernels():
    results = emit_kernels_from_config(_NT_FUSE, limit=4, arch="gfx1250", canonical=False)
    for name, _source, error in results:
        assert error == 0, (name, error)
    return results


@pytest.fixture(scope="module")
def peel_gsu_kernels():
    results = emit_kernels_from_config(_PEEL_GSU, limit=4, arch="gfx1250", canonical=False)
    for name, _source, error in results:
        assert error == 0, (name, error)
    return results


class TestTailWaveKOffset:
    """A tlu member whose waves cut K must subtract its own K offset from the tail extent.

    `TDMFuse=1` with no MX scale to pair gives A and B a ONE-member set each
    (`tdmPairOnEveryWave`), and `tdmFusedGroups` reports only sets with a member to select
    between -- so the tail dispatch used to call the plain reset, which takes no wave offset.
    The descriptor init still starts each wave at `wId * DepthU/numComp` along K, so every wave
    claimed the whole remainder from its own base and read past the tail. Unroll-major (TN) is
    unaffected, which is why the TN suite never caught it.
    """

    def test_fused_and_unfused_both_subtract_the_wave_offset(self, nt_fuse_kernels):
        sources = _by_fuse(nt_fuse_kernels)
        assert set(sources) == {0, 1}, "need both TDMFuse arms to compare"
        for fuse, source in sources.items():
            assert source.count("consider multiple waves") == 2, (
                "TDMFuse=%d: each of A and B owes one tail K-offset subtract" % fuse)

    def test_the_unfused_arm_is_the_control(self, nt_fuse_kernels):
        # TDMFuse=0 keeps A and B in one parity set, which always took the wave-separated arm;
        # it is here so a change that silenced BOTH arms cannot pass the test above.
        source = _by_fuse(nt_fuse_kernels)[0]
        assert "TDMResetTailABEnd" in source

    def test_kernels_assemble(self, nt_fuse_kernels):
        for name, source, _error in nt_fuse_kernels:
            assert_assembles(source, name)


class TestTailTakesThePlacedDescriptor:
    """The tail must read the descriptor the placement left it -- no rewind, no recount.

    The tail is the unseen consumer the exit-block pin names, so the placement has ALREADY
    advanced every descriptor to the chunk the tail reads; that is the entire purpose of the
    pin. A subtract here double-counts against it. The rewind this replaces spelled the
    correction `lead - min(T, D)` with `lead` counted over GIR blocks in Python and `D` the
    drain-block count -- two static numbers standing in for a quantity the solver owns, which is
    why retuning it fixed one prefetch arm and broke the other.
    """

    #: terms the removed rewind emitted; none may come back
    REWIND_TERMS = ("lead - min(T, D)", "the drain consumes at most what ran",
                    "rewind to the chunk the tail actually wants", "SkipTdmTailUndoPeel")

    def test_no_kernel_rewinds_the_descriptor(self, peel_gsu_kernels):
        for name, source, _error in peel_gsu_kernels:
            for term in self.REWIND_TERMS:
                assert term not in source, "%s: tail rewinds past the placement (%r)" % (name, term)

    def test_the_tail_still_sets_its_own_extent(self, peel_gsu_kernels):
        # The guard against deleting too much: clamping the K extent is a SEPARATE obligation
        # from the cursor and must survive. Asserting a tail exists first keeps this from
        # passing vacuously if the config ever folds its remainder away.
        tailed = [(n, s) for n, s, _e in peel_gsu_kernels if "label_TailLoopBeginL" in s]
        assert tailed, "config emits no tail loop -- it can no longer gate the tail"
        for name, source in tailed:
            assert "sgprSizeL" in source, name

    def test_kernels_assemble(self, peel_gsu_kernels):
        for name, source, _error in peel_gsu_kernels:
            assert_assembles(source, name)
