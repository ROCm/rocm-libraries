#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
################################################################################
# Unit tests for the ClusterLoad (TDM multicast) component.
#
# Covers tensilelite/Components/ClusterLoad.py: capability-based selection, the
# topology decision (usesCombinedMask / maskSgprName), the SGPR
# declare/undeclare, and the emitted assembly of computeMasks /
# applyToDescriptor. These emit no GPU work themselves, so the asm string is the
# contract -- easy to break silently.
#
# Usage:
#   pytest test_cluster_load_component.py -v
################################################################################

import shutil
import sys

import pytest
from contextlib import contextmanager
from types import SimpleNamespace
from rocisa_test_state import preserve_rocisa_kernel_state

pytestmark = pytest.mark.unit

WAVESIZE_32 = 32


def _init_rocisa_gfx1250():
    from rocisa import rocIsa
    from tensilelite.Common.Architectures import gfxToIsa
    ri = rocIsa.getInstance()
    isa = gfxToIsa("gfx1250")
    asmpath = shutil.which('amdclang++') or '/usr/bin/amdclang++'
    ri.init(isa, asmpath)
    ri.setKernel(isa, WAVESIZE_32)


@pytest.fixture(scope="module", autouse=True)
def _rocisa_gfx1250():
    # The emitted-asm tests (computeMasks / applyToDescriptor / undeclareSgprs)
    # need the rocIsa singleton initialized for gfx1250 while this module runs.
    with preserve_rocisa_kernel_state():
        _init_rocisa_gfx1250()
        yield


def _c():
    from tensilelite.Components.ClusterLoad import ClusterLoadTDM
    return ClusterLoadTDM()


class _StubWriter:
    """Minimal writer: capability map for find() + defineSgpr/undefineSgpr sinks."""

    def __init__(self, has_tdm=True, tdm_inst=3):
        self.states = SimpleNamespace(
            asmCaps={"HasTDM": has_tdm},
            archCaps={},
            kernel={"TDMInst": tdm_inst},
        )
        self.defined = []
        self.undefined = []

    def defineSgpr(self, name, numSgprs, align=1):
        self.defined.append((name, numSgprs))

    def undefineSgpr(self, name):
        from rocisa.code import ValueSet
        self.undefined.append(name)
        return ValueSet(name="sgpr" + name, value="UNDEF", format=-1)

    def computeMulticastMaskReduction(self, kernel, mod, sgprWgX, sgprWgY,
                                      maskColSgpr, maskRowSgpr):
        # Unit harness has no rounded launch grid / real WG registers, so there is
        # no boundary cluster to reduce: report "not reduced" and let computeMasks
        # fall back to the full dense mask path (what these mask tests pin).
        return False

    @contextmanager
    def allocTmpSgpr(self, num, tag=None):
        # Fake scratch allocator: yield a fixed index so the emitted-asm
        # assertions can name the scratch register they expect.
        yield SimpleNamespace(idx=64)


def _kernel(*, multicast=True, clusterDim=(2, 2), tdmA=True, tdmB=True,
            numWaves=4, useSubtile=False, sparse=0, tdmMeta=False, tdmInst=3,
            pap=False, streamKMulticast=False, tdmFuse=0, mx=False):
    # The component derives the StreamK cluster multicast from StreamK == 3 +
    # ClusterDim[0] > 1 + StreamKForceDPOnly, so drive it by setting those (every
    # streamKMulticast=True case below uses a ClusterDim with Cs > 1).
    return {
        "Multicast": multicast,
        "ClusterDim": list(clusterDim),
        "enableTDMA": tdmA,
        "enableTDMB": tdmB,
        "enableTDMMetadata": tdmMeta,
        "NumWaves": numWaves,
        "UseSubtileImpl": useSubtile,
        "TDMInst": tdmInst,
        "ProblemType": {"Sparse": sparse, "MXBlockA": 32 if mx else 0,
                        "MXBlockB": 32 if mx else 0},
        "PrefetchAcrossPersistent": pap,
        "StreamK": 3 if streamKMulticast else 0,
        "StreamKForceDPOnly": 1 if streamKMulticast else 0,
        "TDMFuse": tdmFuse,
    }


# --- selection -------------------------------------------------------------

class TestFind:
    # Mirrors the production call sites, which resolve the component via the
    # concrete ClusterLoadTDM.find(writer) (capability-gated selection).
    def test_find_returns_tdm_impl_on_gfx1250(self):
        from tensilelite.Components.ClusterLoad import ClusterLoadTDM
        comp = ClusterLoadTDM.find(_StubWriter(has_tdm=True, tdm_inst=3))
        assert isinstance(comp, ClusterLoadTDM)

    def test_find_returns_none_without_tdm(self):
        from tensilelite.Components.ClusterLoad import ClusterLoadTDM
        assert ClusterLoadTDM.find(_StubWriter(has_tdm=False, tdm_inst=0)) is None

    def test_find_returns_none_when_tdm_inst_not_3(self):
        from tensilelite.Components.ClusterLoad import ClusterLoadTDM
        assert ClusterLoadTDM.find(_StubWriter(has_tdm=True, tdm_inst=0)) is None


# --- topology decision -----------------------------------------------------

class TestUsesCombinedMask:
    def test_combined_when_both_tdm_multiwave_non_subtile(self):
        assert _c().usesCombinedMask(_kernel(tdmA=True, tdmB=True, numWaves=4, useSubtile=False))

    def test_split_when_subtile(self):
        assert not _c().usesCombinedMask(_kernel(useSubtile=True))

    def test_split_when_single_wave(self):
        assert not _c().usesCombinedMask(_kernel(numWaves=1))

    def test_split_when_single_tensor(self):
        assert not _c().usesCombinedMask(_kernel(tdmA=True, tdmB=False))


class TestMaskSgprName:
    # One row per resolvable name: wave-separated combined name (A, B); dense
    # split names (A, B); MXS-prefix strip (MXSA, MXSB); metadata; subtile split
    # names (A, B).
    @pytest.mark.parametrize("kkwargs, tc, call_kwargs, expected", [
        ({}, "A", {"waveSeparated": True}, "MulticastMask"),
        ({}, "B", {"waveSeparated": True}, "MulticastMask"),
        ({}, "A", {}, "MulticastMaskA"),
        ({}, "B", {}, "MulticastMaskB"),
        ({}, "MXSA", {}, "MulticastMaskA"),
        ({}, "MXSB", {}, "MulticastMaskB"),
        ({}, "Metadata", {}, "MulticastMaskMetadata"),
        ({"useSubtile": True}, "A", {"subtile": True}, "MulticastMaskA"),
        ({"useSubtile": True}, "B", {"subtile": True}, "MulticastMaskB"),
    ])
    def test_mask_sgpr_name(self, kkwargs, tc, call_kwargs, expected):
        assert _c().maskSgprName(_kernel(**kkwargs), tc, **call_kwargs) == expected


# --- SGPR declare / undeclare ----------------------------------------------

class TestDeclareUndeclare:
    def test_declare_combined(self):
        w = _StubWriter()
        _c().declareSgprs(w, _kernel())  # combined
        assert [n for n, _ in w.defined] == ["MulticastMask"]

    def test_declare_split(self):
        w = _StubWriter()
        _c().declareSgprs(w, _kernel(useSubtile=True))  # split
        assert [n for n, _ in w.defined] == ["MulticastMaskA", "MulticastMaskB"]

    def test_declare_metadata(self):
        w = _StubWriter()
        _c().declareSgprs(w, _kernel(useSubtile=True, sparse=1, tdmMeta=True))
        assert w.defined[-1] == ("MulticastMaskMetadata", 1)

    def test_declare_noop_when_multicast_off(self):
        w = _StubWriter()
        _c().declareSgprs(w, _kernel(multicast=False))
        assert w.defined == []

    def test_undeclare_combined(self):
        w = _StubWriter()
        _c().undeclareSgprs(w, _kernel())
        assert w.undefined == ["MulticastMask"]

    def test_undeclare_split(self):
        w = _StubWriter()
        _c().undeclareSgprs(w, _kernel(useSubtile=True))
        assert w.undefined == ["MulticastMaskA", "MulticastMaskB"]

    def test_undeclare_metadata(self):
        # The metadata SGPR is freed alongside the split A/B masks on the sparse
        # TDM path (enableTDMMetadata).
        w = _StubWriter()
        _c().undeclareSgprs(w, _kernel(useSubtile=True, sparse=1, tdmMeta=True))
        assert w.undefined == ["MulticastMaskA", "MulticastMaskB", "MulticastMaskMetadata"]

    @pytest.mark.parametrize("sparse", [1, 2])
    @pytest.mark.parametrize("strategy,cluster_dim", [
        ("DataParallel", (4, 1)), ("DataParallel", (2, 2)), ("DataParallel", (1, 4)),
        ("StreamK", (4, 1)), ("StreamK", (2, 2)), ("StreamK", (1, 4))])
    def test_persistent_metadata_mask_survives_descriptor_refresh(self, sparse, cluster_dim, strategy):
        # Sparse metadata descriptors are rebuilt for each persistent tile just
        # like A/B descriptors. A freed mask can be overwritten by store scratch
        # before the next tile uses it, corrupting multicast destinations.
        w = _StubWriter()
        kernel = _kernel(streamKMulticast=True, clusterDim=cluster_dim,
                         sparse=sparse, tdmMeta=True)
        kernel["StreamKForceDPOnly"] = int(strategy == "DataParallel")
        component = _c()
        component.declareSgprs(w, kernel)
        component.undeclareSgprs(w, kernel)
        live = {name for name, _ in w.defined} - set(w.undefined)
        assert "MulticastMaskMetadata" in live
        refresh = str(component.applyToDescriptor(w, kernel, "tdmMetadataGroup1", "Metadata",
                                                  group0="tdmMetadataGroup0"))
        assert "s[sgprMulticastMaskMetadata]" in refresh

    def test_undeclare_noop_when_multicast_off(self):
        w = _StubWriter()
        _c().undeclareSgprs(w, _kernel(multicast=False))
        assert w.undefined == []

    def test_undeclare_keeps_maskB_live_frees_selfonly_maskA_under_pap(self):
        # Keep B live for descriptor refresh; free self-only A to stay within
        # the SGPR budget and avoid replacement by an s_endpgm stub.
        w = _StubWriter()
        _c().undeclareSgprs(w, _kernel(streamKMulticast=True, pap=True, clusterDim=(2, 1)))
        assert w.undefined == ["MulticastMaskA"]

    @pytest.mark.parametrize("cluster", [(2, 2), (1, 4)])
    def test_undeclare_keeps_both_live_under_pap_with_n_peers(self, cluster):
        # With Ck > 1 the Ck peers reuse A on N-adjacent tiles, so A is a REAL
        # multicast rather than self-only. Both masks must stay live across the
        # PAP refresh (neither freed).
        w = _StubWriter()
        _c().undeclareSgprs(
            w, _kernel(streamKMulticast=True, pap=True, clusterDim=cluster))
        assert w.undefined == []

    @pytest.mark.parametrize("cluster", [(2, 1), (1, 4)])
    def test_streamk_refresh_uses_live_axis_masks(self, cluster):
        w, component = _StubWriter(), _c()
        kernel = _kernel(streamKMulticast=True, clusterDim=cluster, mx=True)
        kernel["StreamKForceDPOnly"] = 0
        component.declareSgprs(w, kernel)
        component.undeclareSgprs(w, kernel)
        expected = {"MulticastMaskB"} | ({"MulticastMaskA"} if cluster[1] > 1 else set())
        assert {name for name, _ in w.defined} - set(w.undefined) == expected
        for tc in ("A", "B", "MXSA", "MXSB"):
            refresh = str(component.applyToDescriptor(w, kernel, f"tdm{tc}Group1", tc,
                                                      group0=f"tdm{tc}Group0"))
            assert ("s[sgprMulticastMaskB]" in refresh) == tc.endswith("B")
            assert ("s[sgprMulticastMaskA]" in refresh) == (cluster[1] > 1 and tc.endswith("A"))


# --- computeMasks emitted asm ----------------------------------------------

class TestComputeMasks:
    def test_combined_parity_branch(self):
        # ClusterDim=[2,2] -> maskA = 1 | (1<<2) = 5 (0x5); maskB = (1<<2)-1 = 3 (0x3).
        mod = _c().computeMasks(_StubWriter(), _kernel(clusterDim=(2, 2)),
                                sgprWgX=61, sgprWgY=62, sgprNWgX=63, sTmp=60)
        src = str(mod)
        assert "Calculate multicast mask" in src
        # Parity election on WaveIdx + even/odd label blocks.
        assert "s_bitcmp1_b32 s[sgprWaveIdx], 0" in src
        assert "setMulticastMask_OddWave" in src
        assert "setMulticastMask_EvenWave" in src
        # Combined mask target, both maskA (even) and maskB (odd) into MulticastMask.
        assert "s_lshl_b32 s[sgprMulticastMask], 0x5, s61" in src
        assert "s_lshl_b32 s[sgprMulticastMask], 0x3, s62" in src
        # No split names on the combined path.
        assert "MulticastMaskA" not in src
        assert "MulticastMaskB" not in src

    def test_split_ab_branch(self):
        mod = _c().computeMasks(_StubWriter(), _kernel(clusterDim=(2, 2), useSubtile=True),
                                sgprWgX=61, sgprWgY=62, sgprNWgX=63, sTmp=60)
        src = str(mod)
        assert "s_lshl_b32 s[sgprMulticastMaskA], 0x5, s61" in src
        assert "s_lshl_b32 s[sgprMulticastMaskB], 0x3, s62" in src
        # Split path has no wave-parity election.
        assert "setMulticastMask_OddWave" not in src

    def test_noop_when_multicast_off(self):
        mod = _c().computeMasks(_StubWriter(), _kernel(multicast=False),
                                sgprWgX=61, sgprWgY=62, sgprNWgX=63, sTmp=60)
        assert str(mod).strip() == ""

    def test_metadata_mask_sparse_a(self):
        # Sparse==1: the metadata mask follows sparse A -- shift maskA (0x5 for
        # ClusterDim=[2,2]) by wg_x into MulticastMaskMetadata.
        mod = _c().computeMasks(
            _StubWriter(), _kernel(clusterDim=(2, 2), sparse=1, tdmMeta=True),
            sgprWgX=61, sgprWgY=62, sgprNWgX=63, sTmp=60)
        src = str(mod)
        assert "Setting metadata mask (follows sparse A)" in src
        assert "s_lshl_b32 s[sgprMulticastMaskMetadata], 0x5, s61" in src

    def test_metadata_mask_sparse_b(self):
        # Sparse==2: the metadata mask follows sparse B -- shift maskB (0x3) by
        # (wg_y * nwg_x) computed into the sTmp+4 scratch slot.
        mod = _c().computeMasks(
            _StubWriter(), _kernel(clusterDim=(2, 2), sparse=2, tdmMeta=True),
            sgprWgX=61, sgprWgY=62, sgprNWgX=63, sTmp=60)
        src = str(mod)
        assert "Shift factor: wg_y * nwg_x (metadata)" in src
        assert "Setting metadata mask (follows sparse B)" in src
        assert "s_lshl_b32 s[sgprMulticastMaskMetadata], 0x3, s64" in src


# --- applyToDescriptor emitted asm -----------------------------------------

class TestApplyToDescriptor:
    # One row per attach site. `expected=None` means the gate is not met and
    # applyToDescriptor must emit nothing.
    @pytest.mark.parametrize("kkwargs, group1, tc, call_kwargs, expected", [
        # dense split OR
        ({}, "tdmAGroup1", "A", {},
         "s_or_b32 s[sgprtdmAGroup1], s[sgprtdmAGroup1], s[sgprMulticastMaskA]"),
        # wave-separated combined OR
        ({}, "tdmAGroup1", "A", {"waveSeparated": True},
         "s_or_b32 s[sgprtdmAGroup1], s[sgprtdmAGroup1], s[sgprMulticastMask]"),
        # subtile split OR
        ({"useSubtile": True}, "tdmBGroup1", "B", {"subtile": True},
         "s_or_b32 s[sgprtdmBGroup1], s[sgprtdmBGroup1], s[sgprMulticastMaskB]"),
        # empty when Multicast off
        ({"multicast": False}, "tdmAGroup1", "A", {}, None),
        # empty when cluster disabled
        ({"clusterDim": (1, 1)}, "tdmAGroup1", "A", {}, None),
        # persistent subtile: the prologue mask, like the dense subtile
        ({"streamKMulticast": True, "useSubtile": True}, "tdmBGroup1", "B", {"subtile": True},
         "s_or_b32 s[sgprtdmBGroup1], s[sgprtdmBGroup1], s[sgprMulticastMaskB]"),
    ])
    def test_apply_to_descriptor(self, kkwargs, group1, tc, call_kwargs, expected):
        mod = _c().applyToDescriptor(_StubWriter(), _kernel(**kkwargs), group1, tc, **call_kwargs)
        if expected is None:
            assert str(mod).strip() == ""
        else:
            assert expected in str(mod)


# --- per-tile mask of a persistent cluster ----------------------------------

_MASK16 = 0xFFFF


def _run(src, regs):
    """Execute the scalar instructions of an emitted module on ``regs``."""
    def val(tok):
        tok = tok.strip()
        return regs[tok] if tok.startswith("s") else int(tok, 0) & 0xFFFFFFFF

    scc = False
    for line in str(src).splitlines():
        code = line.split("//")[0].strip()
        if not code.startswith("s_"):
            continue
        op, _, rest = code.partition(" ")
        args = [a.strip() for a in rest.split(",")]
        if op == "s_and_b32":
            regs[args[0]] = val(args[1]) & val(args[2])
        elif op == "s_or_b32":
            regs[args[0]] = val(args[1]) | val(args[2])
        elif op == "s_sub_u32":
            regs[args[0]] = (val(args[1]) - val(args[2])) & 0xFFFFFFFF
        elif op == "s_min_u32":
            regs[args[0]] = min(val(args[1]), val(args[2]))
        elif op == "s_lshl_b32":
            regs[args[0]] = (val(args[1]) << (val(args[2]) & 31)) & 0xFFFFFFFF
        elif op == "s_bfm_b32":
            regs[args[0]] = (((1 << (val(args[1]) & 31)) - 1) << (val(args[2]) & 31)) & 0xFFFFFFFF
        elif op == "s_cmp_lg_u32":
            scc = val(args[0]) != val(args[1])
        elif op == "s_cmov_b32":
            if scc:
                regs[args[0]] = val(args[1])
        else:
            raise AssertionError(f"unexpected instruction: {code}")
    return regs


def _persistent(clusterDim, **kwargs):
    return _kernel(streamKMulticast=True, clusterDim=clusterDim, **kwargs)


class TestPerTileMask:
    """A persistent cluster reduces each descriptor's mask to the tile's real
    peers and loads nothing on a phantom tile."""

    def test_only_persistent_non_subtile(self):
        c = _c()
        assert c.usesPerTileMask(_persistent((2, 2)))
        assert not c.usesPerTileMask(_persistent((2, 2)), subtile=True)
        assert not c.usesPerTileMask(_persistent((2, 2), multicast=False))
        assert not c.usesPerTileMask(_kernel(clusterDim=(2, 2)))

    def test_needs_group0(self):
        with pytest.raises(ValueError):
            _c().applyToDescriptor(_StubWriter(), _persistent((2, 2)), "tdmAGroup1", "A")

    def test_a_follows_rows(self):
        src = str(_c().applyToDescriptor(_StubWriter(), _persistent((2, 4)), "tdmAGroup1", "A",
                                         group0="tdmAGroup0"))
        lines = [l.split("//")[0].strip() for l in src.splitlines() if l.strip().startswith("s_")]
        assert lines == [
            "s_and_b32 s64, s[sgprWorkGroup1], 0xfffffffc",
            "s_sub_u32 s64, s[sgprNumWorkGroups1], s64",
            "s_min_u32 s64, s64, 4",
            "s_lshl_b32 s64, s64, 0x1",
            "s_bfm_b32 s65, s64, 0",
            "s_and_b32 s65, s65, s[sgprMulticastMaskA]",
            "s_cmp_lg_u32 s[sgprPersistentPhantomTile], 0",
            "s_cmov_b32 s65, 0",
            "s_cmov_b32 s[sgprtdmAGroup0+0], 0",
            "s_or_b32 s[sgprtdmAGroup1], s[sgprtdmAGroup1], s65",
        ]

    def test_b_follows_columns(self):
        src = str(_c().applyToDescriptor(_StubWriter(), _persistent((2, 4)), "tdmBGroup1", "B",
                                         group0="tdmBGroup0"))
        lines = [l.split("//")[0].strip() for l in src.splitlines() if l.strip().startswith("s_")]
        assert lines == [
            "s_and_b32 s64, s[sgprWorkGroup0], 0xfffffffe",
            "s_sub_u32 s64, s[sgprNumWorkGroups0], s64",
            "s_min_u32 s64, s64, 2",
            "s_and_b32 s65, s[sgprWorkGroup1], 0x3",
            "s_lshl_b32 s65, s65, 0x1",
            "s_bfm_b32 s65, s64, s65",
            "s_and_b32 s65, s65, s[sgprMulticastMaskB]",
            "s_cmp_lg_u32 s[sgprPersistentPhantomTile], 0",
            "s_cmov_b32 s65, 0",
            "s_cmov_b32 s[sgprtdmBGroup0+0], 0",
            "s_or_b32 s[sgprtdmBGroup1], s[sgprtdmBGroup1], s65",
        ]

    @pytest.mark.parametrize("pap", [False, True])
    def test_self_only_a_mask_is_not_referenced(self, pap):
        # Ck == 1 frees the self-only A mask; a phantom tile still loads nothing.
        src = str(_c().applyToDescriptor(_StubWriter(), _persistent((2, 1), pap=pap), "tdmAGroup1", "A",
                                         group0="tdmAGroup0"))
        lines = [l.split("//")[0].strip() for l in src.splitlines() if l.strip().startswith("s_")]
        assert lines == [
            "s_cmp_lg_u32 s[sgprPersistentPhantomTile], 0",
            "s_cmov_b32 s[sgprtdmAGroup0+0], 0",
        ]

    @pytest.mark.parametrize("sparse, tile", [(1, "WorkGroup1"), (2, "WorkGroup0")])
    def test_metadata_follows_its_sparse_operand(self, sparse, tile):
        k = _persistent((2, 2), sparse=sparse, tdmMeta=True)
        src = str(_c().applyToDescriptor(_StubWriter(), k, "tdmMetadataGroup1", "Metadata",
                                         group0="tdmMetadataGroup0"))
        assert f"s_and_b32 s64, s[sgpr{tile}], 0xfffffffe" in src
        assert "s_and_b32 s65, s65, s[sgprMulticastMaskMetadata]" in src
        assert "s_cmov_b32 s[sgprtdmMetadataGroup0+0], 0" in src

    def test_null_phantom_descriptors(self):
        c = _c()
        src = str(c.nullPhantomDescriptors(["tdmAGroup0+0", "tdmBGroup0+0"]))
        assert src.count("s_cmp_lg_u32 s[sgprPersistentPhantomTile], 0") == 1
        assert "s_cmov_b32 s[sgprtdmAGroup0+0], 0" in src
        assert "s_cmov_b32 s[sgprtdmBGroup0+0], 0" in src
        assert "s_cmp" not in str(c.nullPhantomDescriptors(["tdmAGroup0+0"], compare=False))

    @pytest.mark.parametrize("cs, ck", [(2, 1), (4, 1), (8, 1), (2, 2), (2, 4), (4, 2), (4, 4), (1, 4)])
    def test_masks_name_exactly_the_real_peers(self, cs, ck):
        # Walk every block shape a tile grid can end on and every peer of it.
        c, kernel = _c(), _persistent((cs, ck))
        maskA = sum(1 << (y * cs) for y in range(ck))
        maskB = (1 << cs) - 1
        group1Fields = 0x10000
        for tilesM in range(1, 2 * cs + 1):
            for tilesN in range(1, 2 * ck + 1):
                blockM, blockN = (tilesM - 1) // cs, (tilesN - 1) // ck
                for px in range(cs):
                    for py in range(ck):
                        m, n = blockM * cs + px, blockN * ck + py
                        phantom = m >= tilesM or n >= tilesN
                        real = lambda x, y: blockM * cs + x < tilesM and blockN * ck + y < tilesN
                        expected = {
                            "A": 0 if phantom else sum(1 << (y * cs + px) for y in range(ck) if real(px, y)),
                            "B": 0 if phantom else sum(1 << (py * cs + x) for x in range(cs) if real(x, py)),
                        }
                        if ck == 1:
                            expected["A"] = 0  # self-only: no mask
                        for tc in ("A", "B"):
                            regs = {
                                "s[sgprWorkGroup0]": min(m, tilesM - 1),
                                "s[sgprWorkGroup1]": min(n, tilesN - 1),
                                "s[sgprNumWorkGroups0]": tilesM,
                                "s[sgprNumWorkGroups1]": tilesN,
                                "s[sgprPersistentPhantomTile]": int(phantom),
                                "s[sgprMulticastMaskA]": (maskA << px) & _MASK16,
                                "s[sgprMulticastMaskB]": (maskB << (py * cs)) & _MASK16,
                                f"s[sgprtdm{tc}Group0+0]": 1,
                                f"s[sgprtdm{tc}Group1]": group1Fields,
                            }
                            _run(c.applyToDescriptor(_StubWriter(), kernel, f"tdm{tc}Group1", tc,
                                                     group0=f"tdm{tc}Group0"), regs)
                            where = (cs, ck, tilesM, tilesN, px, py, tc)
                            assert regs[f"s[sgprtdm{tc}Group1]"] == group1Fields | expected[tc], where
                            assert regs[f"s[sgprtdm{tc}Group0+0]"] == int(not phantom), where


_CLUSTERS = [(2, 4), (4, 2), (4, 4)]
_TENSORS = ("A", "B", "MXSA", "MXSB")


def _maskAxisOnWave(name, wave):
    if name == "MulticastMask":
        return "A" if wave % 2 == 0 else "B"
    return name[-1]


class TestMaskAxisPerGrouping:
    """A/MXSA multicast along the maskA axis and B/MXSB along the maskB axis."""

    @pytest.mark.parametrize("clusterDim", _CLUSTERS)
    @pytest.mark.parametrize("tdmFuse", [0, 1, 2, 3])
    def test_every_wave_uses_its_tensors_axis(self, tdmFuse, clusterDim):
        comp = _c()
        from tensilelite.Components.TDMFuse import tdmWavePartition
        k = _kernel(clusterDim=clusterDim, tdmFuse=tdmFuse, mx=True)
        for tc in _TENSORS:
            name = comp.maskSgprName(k, tc, waveSeparated=True)
            _, waves = tdmWavePartition(k, tc)
            assert waves, tc
            for w in waves:
                assert _maskAxisOnWave(name, w) == tc[-1], (tdmFuse, tc, w, name)

    @pytest.mark.parametrize("clusterDim", _CLUSTERS)
    @pytest.mark.parametrize("tdmFuse, combined", [(0, True), (1, False), (2, False), (3, False)])
    def test_combined_only_for_mx_ab(self, tdmFuse, combined, clusterDim):
        k = _kernel(clusterDim=clusterDim, tdmFuse=tdmFuse, mx=True)
        assert _c().usesCombinedMask(k) is combined
        w = _StubWriter()
        _c().declareSgprs(w, k)
        expected = ["MulticastMask"] if combined else ["MulticastMaskA", "MulticastMaskB"]
        assert [n for n, _ in w.defined] == expected
        w = _StubWriter()
        _c().undeclareSgprs(w, k)
        assert w.undefined == expected

    @pytest.mark.parametrize("tdmFuse", [1, 2, 3])
    def test_split_masks_computed_and_attached(self, tdmFuse):
        # ClusterDim=[2,4] -> maskA = 1|4|16|64 = 0x55, maskB = 0x3.
        k = _kernel(clusterDim=(2, 4), tdmFuse=tdmFuse, mx=True)
        src = str(_c().computeMasks(_StubWriter(), k, sgprWgX=61, sgprWgY=62,
                                    sgprNWgX=63, sTmp=60))
        assert "s_lshl_b32 s[sgprMulticastMaskA], 0x55, s61" in src
        assert "s_lshl_b32 s[sgprMulticastMaskB], 0x3, s62" in src
        assert "setMulticastMask_OddWave" not in src
        for tc in ("MXSA", "MXSB"):
            group1 = "tdm%sGroup1" % tc
            mod = _c().applyToDescriptor(_StubWriter(), k, group1, tc, waveSeparated=True)
            assert ("s_or_b32 s[sgpr%s], s[sgpr%s], s[sgprMulticastMask%s]"
                    % (group1, group1, tc[-1])) in str(mod)

    @pytest.mark.parametrize("tdmFuse", [1, 2, 3])
    def test_rows_without_scales_give_each_data_tensor_its_own_mask(self, tdmFuse):
        # Without MX scales TDMFuse 1-3 reduce to {A} + {B}, each over every wave, so no parity branch.
        k = _kernel(clusterDim=(2, 4), tdmFuse=tdmFuse, mx=False)
        assert _c().usesCombinedMask(k) is False
        for tc in ("A", "B"):
            group1 = "tdm%sGroup1" % tc
            mod = str(_c().applyToDescriptor(_StubWriter(), k, group1, tc, waveSeparated=True))
            assert ("s_or_b32 s[sgpr%s], s[sgpr%s], s[sgprMulticastMask%s]"
                    % (group1, group1, tc)) in mod, (tc, mod)
            assert "OddWave" not in mod, (tc, mod)

    def test_declined_grouping_keeps_combined_mask(self):
        # TDMSplit declines TDMFuse=1, which falls back to the MX_AB row.
        k = _kernel(clusterDim=(2, 4), tdmFuse=1, mx=True)
        k["TDMSplit"] = True
        assert _c().usesCombinedMask(k)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
