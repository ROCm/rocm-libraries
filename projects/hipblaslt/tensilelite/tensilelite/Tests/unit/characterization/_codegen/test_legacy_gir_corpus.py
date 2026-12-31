# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The corpus of gfx1250 kernels written without the loop model, which the token-to-contract
migration is checked against.

The corpus must keep emitting, keep covering every family the migration hands over, and give
the same digest every time; otherwise a before/after comparison means nothing. No digest value is
pinned: another toolchain emits other assembly. CPU-only: nothing runs on a GPU.
"""

import json

import pytest

import legacy_gir_corpus as corpus
from tensilelite.Components.GirFrame import Families, Mode

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def manifest(tmp_path_factory):
    dumps = str(tmp_path_factory.mktemp("legacy_gir_corpus"))
    return dumps, corpus.digestManifest(corpus.MANIFEST, dumps)


def test_every_entry_emits_its_families_with_a_token_dump(manifest):
    _dumps, digest = manifest
    assert digest["kernels"]
    assert corpus.checkManifest(digest) == []


def test_the_manifest_holds_tdm3_with_and_without_the_tile_loop():
    pairs = {pair for entry in corpus.MANIFEST for pair in entry.expect}
    assert {(Families.TDM3, Families.NOT_PERSISTENT), (Families.TDM3, Families.STREAM_K)} <= pairs


def test_inventory_counts_what_the_dumps_hold(manifest):
    dumps, digest = manifest
    tallies = corpus.inventory(dumps, digest)
    lds = sum(t.count for (_family, isLds), t in tallies["family"].items() if isLds)
    assert lds == sum(kernel["lds"] for kernel in digest["kernels"])
    untokened = sum(t.untokened for t in tallies["detail"].values())
    assert untokened == sum(kernel["untokened_lds"] for kernel in digest["kernels"])
    assert corpus.renderInventory(tallies).count("| family |") == 1


def test_a_digest_does_not_change_between_runs(manifest, tmp_path):
    _dumps, first = manifest
    second = corpus.digestManifest(corpus.MANIFEST, str(tmp_path))
    assert len(first["kernels"]) == len(corpus.MANIFEST)
    assert corpus.compareDigests(first, second) == []


def test_the_token_dump_changes_no_assembly(manifest):
    _dumps, on = manifest
    off = corpus.digestManifest(corpus.MANIFEST, tokens=False)
    assert all(kernel["tokens"] is None for kernel in off["kernels"])
    assert corpus.checkManifest(off, tokens=False) == []
    assert corpus.compareDigests(on, off, asmOnly=True) == []


def test_a_cluster_barrier_label_digests_alike_whatever_the_case_of_its_hash():
    """The harness renames a cluster-barrier label's hash before `canonicalize_asm`, which on its
    own renames only an upper-case one and would shift the numbering of every later label."""
    text = ("s_cbranch_scc0 label_skipCBPreSignal_{0}\n"
            "label_skipCBPreSignal_{0}:\n"
            "label_skipCBPreSignal_{1}:\n"
            "v_wmma_f32_16x16x32_bf16 v[0:7], v[8:15], v[16:23], v[0:7] matrix_a_reuse\n")
    mixed = text.format("3zkY9jL7kopy33Nw", "c0eVCnX25qocb4Ai")
    upper = text.format("3ZKY9JL7KOPY33NW", "c0eVCnX25qocb4Ai")
    assert corpus.canonicalAsm(upper) == corpus.canonicalAsm(mixed)
    assert "matrix_a_reuse" not in corpus.canonicalAsm(upper)


def test_a_logic_emit_derives_its_solutions_under_its_overrides(monkeypatch):
    import codegen_harness
    from tensilelite.Common.GlobalParameters import globalParameters
    from tensilelite.create_library import run

    seen = []
    monkeypatch.setattr(codegen_harness, "_solutions_from_logic_unguarded",
                        lambda path: seen.append(globalParameters.get("StinkyTofuMemTokenDumpDir")))
    monkeypatch.setattr(run, "generateKernelObjectsFromSolutions", lambda solutions: [])
    assert codegen_harness.emit_kernels_from_logic(
        "logic.yaml", global_overrides={"StinkyTofuMemTokenDumpDir": "dumps"}) == []
    assert seen == ["dumps"]
    assert not globalParameters.get("StinkyTofuMemTokenDumpDir")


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


def test_compare_names_what_failed_to_emit_even_the_same_way_twice():
    failing = _kernel("k1", err=1, asm=corpus._sha256(""))
    digest = {"kernels": [failing, _kernel("k2")], "failures": [{"entry": "e-1", "error": "boom"}]}
    assert corpus.compareDigests(digest, dict(digest)) == [("failed", "e-1", "-"),
                                                           ("failed", "e-0", "k1")]


def test_a_digest_records_the_mode_each_kernel_was_written_in(manifest):
    _dumps, digest = manifest
    assert {kernel["entry"] for kernel in digest["kernels"]} \
        == {corpus.entryName(entry) for entry in corpus.MANIFEST}
    modes = {Families.TDM3: "own", Families.DCP: "own",
             **dict.fromkeys(Mode.LOWERED_FAMILIES, "lower")}
    for kernel in digest["kernels"]:
        assert kernel["mode"] == modes.get(kernel["family"], "off"), kernel
    # An entry may force a mode of its own, which the digest must see too.
    entry = next(entry for entry in corpus.MANIFEST if (Families.TDM3, "none") in entry.expect)
    forced = corpus.digestManifest((entry._replace(overrides={"StinkyTofuGirFrameMode": "off"}),),
                                   tokens=False)
    assert [kernel["mode"] for kernel in forced["kernels"]] == ["off"]


def test_compare_counts_the_kernels_that_changed_their_mode_and_nothing_else(tmp_path, capsys):
    before = {"kernels": [_kernel("k1", mode="off"), _kernel("k2", mode="off")]}
    after = {"kernels": [_kernel("k1", mode="own"), _kernel("k2", mode="off"),
                         _kernel("added", mode="own")]}
    assert corpus.modeChanges(before, after) == {("off", "own"): 1, ("off", "off"): 1}
    after["kernels"].pop()
    paths = [str(tmp_path / name) for name in ("before.json", "after.json")]
    for path, digest in zip(paths, (before, after)):
        with open(path, "w", encoding="utf-8") as out:
            json.dump(digest, out)
    assert corpus.main(["compare"] + paths) == 0
    assert "1 kernels in mode off, then own" in capsys.readouterr().out


def test_limit_0_digests_every_kernel_of_a_config(monkeypatch, tmp_path):
    asked = []
    monkeypatch.setattr(corpus, "digestManifest", lambda manifest, *args, **kwargs: asked.append(
        [entry.limit for entry in manifest]) or corpus._digest("x", [], []))
    for argv in ([], ["--limit", "3"], ["--limit", "0"]):
        assert corpus.main(["digest", "--config", corpus.CORPUS_CONFIG] + argv) == 0
    assert [set(limits) for limits in asked] == [{corpus.CONFIG_LIMIT}, {3}, {None}]
    with pytest.raises(SystemExit):
        corpus.main(["digest", "--limit", "3"])


def _withoutTdm():
    """The manifest entry of the kernel without TDM."""
    return next(entry for entry in corpus.MANIFEST
                if (Families.LOCAL_WRITE, Families.NOT_PERSISTENT) in entry.expect)


def test_a_manifest_digest_that_misses_an_expected_family_exits_1(monkeypatch, tmp_path, capsys):
    entry = _withoutTdm()
    monkeypatch.setattr(corpus, "MANIFEST", (entry._replace(expect={(Families.DCP, "none")}),))
    assert corpus.main(["digest", "--dumps", str(tmp_path)]) == 1
    assert "error: %s: no dcp/none kernel" % corpus.entryName(entry) in capsys.readouterr().out


def test_a_digest_empties_an_entry_s_dump_directory_first(tmp_path):
    entry = _withoutTdm()
    stale = tmp_path / corpus.entryName(entry) / "earlier_kernel.tokens"
    stale.parent.mkdir()
    stale.write_text("gir-memtoken-dump kernel=earlier_kernel\n", encoding="utf-8")
    digest = corpus.digestManifest((entry,), str(tmp_path))
    assert not stale.exists() and digest["kernels"][0]["tokens"] is not None
