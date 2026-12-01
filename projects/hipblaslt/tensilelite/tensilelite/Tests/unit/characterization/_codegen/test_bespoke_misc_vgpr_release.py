# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Dead misc address VGPRs at the Stream-K fixup, through real CPU codegen.

Feature: stock returns the misc VGPRs (global read offsets, local write and
read addresses) to the pool at the end of a one-iteration (mEnd == 1) tail
loop. BespokeNarrowing removes that tail loop for an asserted K and must keep
the release. Losing it leaves the registers unavailable for the whole epilogue.
Preservation: DirectToLds kernels with mEnd > 1 and prefetch-across-persistent
kernels keep the range reserved. Stock emitted source, including a keyless
NoTailLoop variant, is pinned by test_stock_bespoke_sources.py.
"""
import pytest

import codegen_harness as H
from stock_source_common import STORE_DATA, logic_variant

pytestmark = pytest.mark.unit
NARROW_PROBLEM = {"Activation": False, "ActivationType": "none", "UseBias": 0,
                  "BiasDataTypeList": [], "UseScaleAlphaVec": 0}


def fixup_pools(logic):
    """Pool records at each StreamK.fixupStep entry of the emitted kernel."""
    from tensilelite.Components.StreamK import StreamK

    records = []
    original = StreamK.fixupStep

    def observe(self, writer, *args, **kwargs):
        pool = writer.vgprPool.getPool()
        start, stop = writer.states.startVgprMisc, writer.states.startVgpr
        misc = list(range(start, stop))
        for tensor in (writer.states.a, writer.states.b):
            if tensor.startVgprLocalReadAddr > stop:
                misc.extend(range(tensor.startVgprLocalReadAddr,
                                  tensor.startVgprLocalReadAddr + tensor.numVgprLocalReadAddr))
        records.append({
            "unavailable": sum(r.status.name == "Unavailable" for r in pool),
            "misc": tuple(misc),
            "misc_unavailable": tuple(i for i in misc if pool[i].status.name == "Unavailable")})
        return original(self, writer, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(StreamK, "fixupStep", observe)
        (_, _, error), = H.emit_kernels_from_logic(logic)
    assert error == 0, f"{logic.name}: generation returned {error}"
    assert records, f"{logic.name}: emitter did not reach the Stream-K fixup"
    return records


def emit_pair(recipe, out, *, problem=None, sizes):
    stock = fixup_pools(logic_variant(STORE_DATA / recipe, out / "stock.yaml"))
    bespoke = logic_variant(STORE_DATA / recipe, out / "bespoke.yaml",
                            problem={**NARROW_PROBLEM, **(problem or {})},
                            solution={"BespokeNarrowing": True, "AssertSizeEqual": sizes,
                                      "AssertFree0ElementMultiple": 256,
                                      "AssertFree1ElementMultiple": 256,
                                      "AssertSummationElementMultiple": 256})
    return {"stock": stock, "bespoke": fixup_pools(bespoke)}


@pytest.fixture(scope="module")
def fixup_pair(tmp_path_factory):
    # The de4daadc call: f32 MT160x128x32 Stream-K, mEnd == 1, beta narrowed away.
    return emit_pair("f32_streamk_fixup.yaml", tmp_path_factory.mktemp("fixup"),
                     problem={"UseBeta": False}, sizes={0: 5120, 1: 2048, 2: 1, 3: 8192})


@pytest.fixture(scope="module")
def dtl_pair(tmp_path_factory):
    return emit_pair("bf16_streamk_dtl.yaml", tmp_path_factory.mktemp("dtl"),
                     sizes={0: 4096, 1: 1024, 2: 1, 3: 14336})


def test_bespoke_holds_no_more_unavailable_vgprs_than_stock_at_fixup(fixup_pair):
    # Pass: release the misc range where the removed tail loop would have.
    # Fail: leave GlobalReadOffset/LocalWriteAddr/LocalReadAddr unavailable.
    stock, bespoke = fixup_pair["stock"], fixup_pair["bespoke"]
    assert len(bespoke) == len(stock)
    assert all(s["misc"] and not s["misc_unavailable"] for s in stock), \
        "stock no longer releases its misc range before the fixup"
    excess = [(s["unavailable"], b["unavailable"], b["misc_unavailable"])
              for s, b in zip(stock, bespoke)
              if b["unavailable"] > s["unavailable"] or b["misc_unavailable"]]
    assert not excess, f"dead misc VGPRs held at SK-fixup (stock, bespoke, reserved range): {excess}"


def test_direct_to_lds_multi_iter_keeps_misc_reserved(dtl_pair):
    # Pass: keep stock's mEnd == 1 gate. Fail: release mEnd == 2 misc addresses.
    (solution,) = H.solutions_from_logic(STORE_DATA / "bf16_streamk_dtl.yaml")
    assert solution["DirectToLdsA"] and solution["DirectToLdsB"]
    assert solution["DepthU"] // (solution["MatrixInstK"] * solution["LocalSplitU"]) == 2
    for arm in ("stock", "bespoke"):
        assert all(r["misc"] and r["misc_unavailable"] == r["misc"] for r in dtl_pair[arm]), \
            f"{arm}: DirectToLds mEnd=2 misc address range was released"


def test_prefetch_across_persistent_keeps_misc_reserved(tmp_path):
    # Pass: exclude PAP from the bespoke release. Fail: remove that exclusion.
    base = {"BespokeNarrowing": True, "AssertSizeEqual": {0: 5120, 1: 2048, 2: 1, 3: 8192},
            "AssertFree0ElementMultiple": 256, "AssertFree1ElementMultiple": 256,
            "AssertSummationElementMultiple": 256, "1LDSBuffer": 0}
    for prefetch in (0, 1):
        path = logic_variant(STORE_DATA / "f32_streamk_fixup.yaml",
                             tmp_path / f"pap{prefetch}.yaml", problem=NARROW_PROBLEM,
                             solution={**base, "PrefetchAcrossPersistent": prefetch})
        (solution,) = H.solutions_from_logic(path)
        assert solution["Valid"] and solution["NoTailLoop"]
        assert solution["BespokeNarrowing"] is True
        assert solution["_PrefetchAcrossPersistentEnabled"] is bool(prefetch)
        assert not solution["ReuseAcrossPersistent"] and not solution["TailloopInNll"]
        assert not any(solution[key] for key in ("DirectToLdsA", "DirectToLdsB",
                                                "DirectToVgprA", "DirectToVgprB"))
        records = fixup_pools(path)
        assert all(r["misc"] for r in records)
        if prefetch:
            assert all(r["misc_unavailable"] == r["misc"] for r in records), \
                "prefetch-across-persistent misc address range was released"
        else:
            assert all(not r["misc_unavailable"] for r in records), \
                "positive control did not release its dead misc address range"
