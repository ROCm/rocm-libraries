# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Observe imports, dumps and checks the GIR frame contract and then drops it, so the kernel must
come out exactly as with the mode off. CPU-only: gfx1250 assembly is emitted, nothing runs on a
GPU."""

import os

import pytest

import legacy_gir_corpus as corpus

pytestmark = pytest.mark.unit

_ULM = "tensilelite/Tests/common/gemm/gfx12/ulm_bf16_tn_wio12_gfx1250.yaml"
_TDMPLUSLDS = os.path.join(corpus._DESIGNED, "loopmodel_tdmpluslds.yaml")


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
