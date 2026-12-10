# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Observe imports, dumps and checks the GIR frame contract and then drops it, so the kernel must
come out exactly as with the mode off. CPU-only: gfx1250 assembly is emitted, nothing runs on a
GPU."""

import os
import re

import pytest

import legacy_gir_corpus as corpus
from config_harness import emit_kernels_from_config
from tensilelite.Components.GirFrame import Families

pytestmark = pytest.mark.unit

_ULM = "tensilelite/Tests/common/gemm/gfx12/ulm_bf16_tn_wio12_gfx1250.yaml"
_TDMPLUSLDS = os.path.join(corpus._DESIGNED, "loopmodel_tdmpluslds.yaml")
_OWN_TDM3 = {"StinkyTofuGirFrameMode": "", "StinkyTofuGirFrameOwnFamilies": ["tdm3"]}


def _mode(value):
    return {"StinkyTofuGirFrameMode": value}


def test_loop_model_kernels_come_out_of_observe_as_of_off():
    # The first problem of each config builds UseLoopModel kernels, the only ones with a contract.
    entries = tuple(corpus.configEntries(path)[0] for path in (_ULM, _TDMPLUSLDS))
    off = corpus.digestManifest(entries, tokens=False, overrides=_mode("off"))
    observe = corpus.digestManifest(entries, tokens=False, overrides=_mode("observe"))
    assert not off["failures"] and not observe["failures"]
    assert sum(kernel["family"] == "loop_model" for kernel in off["kernels"]) >= 2
    assert corpus.compareDigests(off, observe, asmOnly=True) == []


def test_legacy_kernels_come_out_of_observe_unchanged(tmp_path):
    # No legacy kernel has a contract yet, so Observe has nothing to import, and must not even
    # change the token stream.
    entries = tuple(entry for entry in corpus.MANIFEST
                    if os.path.basename(entry.config) == "legacy_gir_corpus.yaml"
                    and entry.problem in (0, 1))
    default = corpus.digestManifest(entries, os.path.join(str(tmp_path), "default"))
    observe = corpus.digestManifest(entries, os.path.join(str(tmp_path), "observe"),
                                    overrides=_mode("observe"))
    assert default["kernels"]
    assert corpus.compareDigests(default, observe) == []


def test_owning_tdm3_changes_the_tdm3_kernels_alone():
    # The corpus's tdm3 entries emit in Observe; owning tdm3 overrides it.
    entries = tuple(entry for entry in corpus.MANIFEST
                    if any(family == Families.TDM3 for family, _ in entry.expect)) \
        + (corpus.MANIFEST[0],)
    observed = corpus.digestManifest(entries, tokens=False, overrides=_mode("observe"))
    owned = corpus.digestManifest(entries, tokens=False, overrides=_OWN_TDM3)
    assert not observed["failures"] and not owned["failures"]
    families = {(kernel["entry"], kernel["kernel"]): kernel["family"] for kernel in owned["kernels"]}
    changed = {(entry, kernel) for _what, entry, kernel
               in corpus.compareDigests(observed, owned, asmOnly=True)}
    tdm3 = {key for key, family in families.items() if family == Families.TDM3}
    assert tdm3 and changed == tdm3


def test_an_owned_tdm3_kernel_takes_gir_s_fences_in_place_of_the_writer_s():
    results = emit_kernels_from_config(corpus.CORPUS_CONFIG, limit=1, arch="gfx1250",
                                       canonical=False, problem_index=6,
                                       global_overrides=_OWN_TDM3, with_kernels=True)
    [(_base, src, err, kernel)] = results
    assert err == 0 and Families.classify(kernel) == Families.TDM3
    assert "GIR fence" in src
    assert "bypass sync" not in src and "auto token transition barrier" not in src


@pytest.mark.parametrize("problem", [6, 9])
def test_an_owned_tdm3_kernel_keeps_a_fill_in_flight_through_its_main_loop(problem):
    # Each trip reads the buffer filled two trips before, so no wait of the loop drains the tensor
    # counter, the scales' read of MX problem 6 included. A short trip reaches the loop's guard with
    # the first prefetch alone, and the guard sends it to the one-trip exit, which drains: the
    # loop's entry has both prefetches in flight and drains nothing.
    [(_base, src, err, kernel)] = emit_kernels_from_config(
        corpus.CORPUS_CONFIG, limit=1, arch="gfx1250", canonical=False, problem_index=problem,
        global_overrides=_OWN_TDM3, with_kernels=True)
    assert err == 0 and Families.classify(kernel) == Families.TDM3
    start = src.index("\nlabel_LoopBeginL:")
    end = re.compile(r"s_cbranch_\w+\s+label_LoopBeginL\b").search(src, start).start()
    waits = re.findall(r"s_wait_tensorcnt (\d+)", src[start:end])
    assert waits and "0" not in waits
    entry = src.index("\nlabel_openLoopL:")
    assert "s_wait_tensorcnt 0" not in src[entry:src.index("s_barrier_signal", entry)]
    assert "s_wait_tensorcnt 0" in src[src.index("\nlabel_toPGR1:"):]
