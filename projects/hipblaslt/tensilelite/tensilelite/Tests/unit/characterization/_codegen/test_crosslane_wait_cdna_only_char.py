# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""CrosslaneWait: the explicit pre-``v_readfirstlane_b32`` wait is CDNA-only.

``lwaFirstOffset`` copies a DirectToLds local-write address out of a VGPR into
an SGPR with ``v_readfirstlane_b32`` (comment ``Copy lds write address VGPR to
SGPR``). On CDNA (gfx942/gfx950) a VALU write to that VGPR is not yet visible to
the cross-lane read, so an explicit
``s_nop 0 // 1 wait states required before reading vgpr by lane`` must precede it.
``archCaps["CrosslaneWait"]`` marks exactly the archs that need it
(``{9,4,2}``/``{9,5,0}``).

Mechanism (W3 hazard family, same as TransOpWait / SDWAWait): the two packed
``s_nop + readfirstlane`` sites now emit a single arch-neutral
``VReadfirstlaneB32Crosslane`` composite; its ``setupInstructions()`` decides
the s_nop from ``archCaps`` and is expanded in the rocisa lowering
(``compositeToInstruction``), NOT by a writer cap branch. One lone retrospective
wait in the StoreSwapAddr block (a bare s_nop with no adjacent readfirstlane)
cannot be packed, so it emits the payload-free ``SNopCrosslaneWait`` pseudo --
same cap predicate, expanded the same way, no writer cap branch. The pseudo's
per-arch expansion (and the shared ``CrosslaneWait && !HasSchedMode`` predicate
that future-proofs it against a HasSchedMode arch flipping the cap on) is pinned
directly in ``test_crosslane_wait_composite.py``.

gfx1250 emits neither for two independent reasons: (1) ``CrosslaneWait`` is false
because the hardware scoreboard (``HasSchedMode``) interlocks the dependency, so
the composite expands to just the readfirstlane and the gate is False; and (2)
the DirectToLds ``LocalWriteUseSgpr`` path that hosts these sites is not taken on
gfx1250 (it loads to LDS via TDM), so the ``Copy lds write address VGPR to SGPR``
readfirstlane does not even appear. This test pins the per-arch behavior so a
cap, composite, or guard change cannot silently regress it.

Verified counts (limit=8): gfx942 dtl.yaml emits one guarding s_nop per
``Copy lds write address VGPR to SGPR`` readfirstlane; gfx1250 direct_to_lds.yaml
emits 0 and never takes the lwaFirstOffset DTL path.
"""

import pytest

from config_harness import emit_kernels_from_config

pytestmark = pytest.mark.unit

# The CrosslaneWait s_nop carries this distinctive comment at both sites that
# fire (KernelWriterAssembly.lwaFirstOffset); matching the phrase avoids
# colliding with any other "1 wait states" nop.
_CROSSLANE_NOP = "reading vgpr by lane"
# The readfirstlane the CrosslaneWait s_nop guards (DirectToLds LocalWriteUseSgpr).
_LWA_READFIRSTLANE = "Copy lds write address VGPR to SGPR"

# DirectToLds gemm configs. dtl.yaml is gfx942-only (DirectToLds: [1]);
# gfx12/direct_to_lds.yaml is the gfx1250 DirectToLds-named config.
_CDNA_DTL = "tensilelite/Tests/common/gemm/dtl.yaml"
_GFX1250_DTL = "tensilelite/Tests/common/gemm/gfx12/direct_to_lds.yaml"


def _emit(cfg, arch, limit=8):
    sources = []
    for base, src, err in emit_kernels_from_config(cfg, limit=limit, arch=arch):
        assert err == 0, f"kernel {base!r} emitted with err={err}"
        if isinstance(src, (bytes, bytearray)):
            src = src.decode("replace")
        sources.append(src)
    assert sources, f"expected >=1 emitted kernel for {cfg} on {arch}"
    return sources


def test_crosslane_wait_kept_on_cdna_gfx942():
    """gfx942 (CrosslaneWait=true): every DirectToLds ``v_readfirstlane_b32``
    that copies the LDS write address is guarded by the 1-wait-state s_nop."""
    sources = _emit(_CDNA_DTL, "gfx942")
    lwa_sites = sum(s.count(_LWA_READFIRSTLANE) for s in sources)
    crosslane_nop = sum(s.count(_CROSSLANE_NOP) for s in sources)
    assert lwa_sites > 0, "expected the DirectToLds lwaFirstOffset readfirstlane"
    # One guarding s_nop per guarded readfirstlane site.
    assert crosslane_nop == lwa_sites, (
        f"CDNA must guard every lwaFirstOffset readfirstlane: "
        f"{crosslane_nop} s_nop vs {lwa_sites} sites"
    )


def test_crosslane_wait_dropped_on_gfx1250():
    """gfx1250 (CrosslaneWait=false, HasSchedMode): the CrosslaneWait s_nop is
    never emitted. gfx1250 also does not take the DirectToLds LocalWriteUseSgpr
    path, so the guarded readfirstlane site is absent too."""
    sources = _emit(_GFX1250_DTL, "gfx1250")
    crosslane_nop = sum(s.count(_CROSSLANE_NOP) for s in sources)
    lwa_sites = sum(s.count(_LWA_READFIRSTLANE) for s in sources)
    assert crosslane_nop == 0, "gfx1250 must not emit the CrosslaneWait s_nop"
    assert lwa_sites == 0, "gfx1250 does not take the DirectToLds lwaFirstOffset path"
