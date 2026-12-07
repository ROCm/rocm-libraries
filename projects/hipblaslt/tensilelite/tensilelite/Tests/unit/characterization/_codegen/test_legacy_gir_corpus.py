# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The corpus of gfx1250 kernels written without the loop model, which the token-to-contract
migration is checked against.

The corpus must keep emitting, keep covering every family the migration hands over, and give
the same digest every time; otherwise a before/after comparison means nothing. No digest value is
pinned: another toolchain emits other assembly. CPU-only: nothing runs on a GPU.
"""

import os

import pytest

import legacy_gir_corpus as corpus
from tensilelite.Components.GirFrame import Families

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def manifest(tmp_path_factory):
    dumps = str(tmp_path_factory.mktemp("legacy_gir_corpus"))
    return dumps, corpus.digestManifest(corpus.MANIFEST, dumps)


def test_every_entry_emits_its_families_with_a_token_dump(manifest):
    _dumps, digest = manifest
    assert digest["kernels"]
    assert corpus.checkManifest(digest) == []


def test_every_family_and_tile_loop_is_covered(manifest):
    _dumps, digest = manifest
    families = {kernel["family"] for kernel in digest["kernels"]}
    # Without the loop model TDMPlusLdsBuf falls back to two LDS buffers, so no kernel is tdm3.
    assert set(Families.ROLLOUT_ORDER) - {Families.TDM3} <= families
    persistence = {kernel["persistence"] for kernel in digest["kernels"]}
    assert {Families.NOT_PERSISTENT, Families.DATA_PARALLEL, Families.STREAM_K} <= persistence
    for family in (Families.TDM2_PGR2, Families.TDM2_PGR1):
        tileLoops = {kernel["persistence"] for kernel in digest["kernels"]
                     if kernel["family"] == family}
        assert {Families.NOT_PERSISTENT, Families.STREAM_K} <= tileLoops, family


def test_inventory_counts_what_the_dumps_hold(manifest):
    dumps, digest = manifest
    tallies = corpus.inventory(dumps, digest)
    lds = sum(t.count for (_family, isLds), t in tallies["family"].items() if isLds)
    assert lds == sum(kernel["lds"] for kernel in digest["kernels"])
    untokened = sum(t.untokened for t in tallies["detail"].values())
    assert untokened == sum(kernel["untokened_lds"] for kernel in digest["kernels"])
    assert corpus.renderInventory(tallies).count("| family |") == 1


def _entry(config, problem):
    return next(entry for entry in corpus.MANIFEST
                if os.path.basename(entry.config) == config and entry.problem == problem)


# The production shape, and the cluster entry whose labels end in random letters.
_SUBSET = (_entry("legacy_gir_corpus.yaml", 0), _entry("streamk_pap_cluster_multicast.yaml", 0))


def test_a_digest_does_not_change_between_runs(tmp_path):
    first = corpus.digestManifest(_SUBSET, os.path.join(str(tmp_path), "first"))
    second = corpus.digestManifest(_SUBSET, os.path.join(str(tmp_path), "second"))
    assert len(first["kernels"]) >= 2
    assert corpus.compareDigests(first, second) == []


def test_the_token_dump_changes_no_assembly(tmp_path):
    on = corpus.digestManifest(_SUBSET, str(tmp_path))
    off = corpus.digestManifest(_SUBSET, tokens=False)
    assert all(kernel["tokens"] is None for kernel in off["kernels"])
    assert corpus.checkManifest(off, _SUBSET, tokens=False) == []
    assert corpus.compareDigests(on, off, asmOnly=True) == []


def test_random_label_suffixes_are_renamed_by_first_appearance():
    one = ("s_cbranch_scc0 label_skipCBPreSignal_3zkY9jL7kopy33Nw\n"
           "label_skipCBPreSignal_3zkY9jL7kopy33Nw:\n"
           "label_InitCIterWmma_label_skipCBPreSignal_iRbcsxXNTi8CFNus_0:\n"
           "s_mov_b32 s0, 0 // abcdefghijklmnop_ is no label\n")
    two = one.replace("3zkY9jL7kopy33Nw", "c0eVCnX25qocb4Ai").replace("iRbcsxXNTi8CFNus", "5CBEl4zlZkF7AxPk")
    assert corpus.canonicalLabels(one) == corpus.canonicalLabels(two)
    assert "label_skipCBPreSignal_RND0:" in corpus.canonicalLabels(one)
    assert "label_InitCIterWmma_label_skipCBPreSignal_RND1_0:" in corpus.canonicalLabels(one)
    assert "abcdefghijklmnop_ is no label" in corpus.canonicalLabels(one)


def test_a_random_suffix_of_upper_case_letters_and_digits_only_is_renamed_like_any_other():
    """StinkyTofu draws a random suffix from both cases, so one now and then has the form
    `canonicalize_asm` renames by itself."""
    text = ("s_cbranch_scc0 label_skipCBPreSignal_{0}\n"
            "label_skipCBPreSignal_{0}:\n"
            "label_skipCBPreSignal_{1}:\n"
            "v_wmma_f32_16x16x32_bf16 v[0:7], v[8:15], v[16:23], v[0:7] matrix_a_reuse\n")
    mixed = text.format("3zkY9jL7kopy33Nw", "c0eVCnX25qocb4Ai")
    upper = text.format("3ZKY9JL7KOPY33NW", "c0eVCnX25qocb4Ai")
    assert corpus.canonicalAsm(upper) == corpus.canonicalAsm(mixed)
    assert "label_skipCBPreSignal_RND1:" in corpus.canonicalAsm(upper)
    assert "matrix_a_reuse" not in corpus.canonicalAsm(upper)


def _kernel(name, **fields):
    record = {"entry": "e-0", "kernel": name, "err": 0, "family": Families.TDM2_PGR2,
              "persistence": Families.NOT_PERSISTENT, "asm": "a", "tokens": "t"}
    record.update(fields)
    return record


def test_compare_names_each_kind_of_change():
    before = {"kernels": [_kernel("k1"), _kernel("k2"), _kernel("k3"), _kernel("gone")]}
    after = {"kernels": [_kernel("k1"), _kernel("k2", asm="b"), _kernel("k3", tokens="u"),
                         _kernel("added")]}
    assert corpus.compareDigests(before, after) == [
        ("missing", "e-0", "gone"), ("new", "e-0", "added"), ("asm", "e-0", "k2"),
        ("tokens", "e-0", "k3")]
    assert ("tokens", "e-0", "k3") not in corpus.compareDigests(before, after, asmOnly=True)
