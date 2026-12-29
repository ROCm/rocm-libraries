# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Lower derives the memory tokens from the GIR frame contract and then drops it, so the kernel must
come out exactly as with the mode off; Own places the fences itself. CPU-only: gfx1250 assembly is
emitted, nothing runs on a GPU."""

import os
import re

import pytest

import legacy_gir_corpus as corpus
from config_harness import emit_kernels_from_config
from tensilelite.Components.GirFrame import Families

pytestmark = pytest.mark.unit

_ULM = "tensilelite/Tests/common/gemm/gfx12/ulm_bf16_tn_wio1_gfx1250.yaml"
_TDM = "tensilelite/Tests/common/gemm/gfx12/tdm_gfx1250.yaml"
_ZGEMM = "tensilelite/Tests/common/gemm/gfx12/zgemm_gfx1250.yaml"
_STREAMK = "tensilelite/Tests/common/streamk/gfx1250/core/"
_TDMPLUSLDS = os.path.join(corpus._DESIGNED, "loopmodel_tdmpluslds.yaml")


#: Kernels Lower takes, by what each entry brings: `(config, problem, limit)`.
_LOWERED = {
    "tdm2_pgr2": (corpus.CORPUS_CONFIG, 0, 1),
    "tdm2_pgr1": ("tensilelite/Tests/common/gsu/store_remap_accumulation_gfx1250.yaml", 0, 1),
    "tdm2_pgr1_one_wave": ("tensilelite/Tests/common/gemm/gfx12/cgemm_gfx1250.yaml", 1, 1),
    "tdm2_eps": (corpus.CORPUS_CONFIG, 4, 1),
    "tdm2_eps_streamk": (corpus.CORPUS_CONFIG, 8, 1),
    "tdm_store": ("tensilelite/Tests/common/gemm/gfx12/tdm_store_beta_gfx1250.yaml", 4, 1),
    "a2a_gemm": ("tensilelite/Tests/common/comm/gfx1250/a2a_gemm.yaml", 0, 6),
    "gemm_a2a": ("tensilelite/Tests/common/comm/gfx1250/gemm_a2a.yaml", 0, 1),
    # Local writes fill the buffers, the second time with ExpandPointerSwap.
    "local_write": (corpus.CORPUS_CONFIG, 5, 1),
    "local_write_eps": (_ZGEMM, 0, 2),
    # The metadata of a sparse operand is one more storage: with TDM and without.
    "sparse": ("tensilelite/Tests/common/sparse/gfx1250/spmm_tdm_halfplr.yaml", 0, 4),
    "sparse_local_write": (corpus.CORPUS_CONFIG, 12, 1),
    # Two copies of the compute section, in no loop.
    "rap": ("tensilelite/Tests/common/gemm/gfx12/rap_gfx1250.yaml", 11, 3),
    # DataParallel and StreamK.
    "tdm2_pap": (_STREAMK + "sk_mxf8gemm_tdm_split_pap.yaml", 0, 4),
    "half_plr": (_STREAMK + "sk_mxf8gemm_tdm_split.yaml", 1, 8),
}

#: The parameters some lowered kernel of an entry must have, or the entry tests something else: the
#: kernels a limit leaves depend on the order the config forks them in.
_BRINGS = {
    "tdm2_eps": [{"ExpandPointerSwap": True}],
    "tdm2_eps_streamk": [{"ExpandPointerSwap": True}],
    "tdm_store": [{"TDMStoreInst": True}],
    "local_write": [{"enableTDMA": False}],
    "local_write_eps": [{"enableTDMA": False, "ExpandPointerSwap": True}],
    "sparse_local_write": [{"enableTDMA": False}],
    "rap": [{"ReuseAcrossPersistent": 1}],
    "tdm2_pap": [{"PrefetchAcrossPersistent": 1, "TileProcessingStrategy": "DataParallel"},
                 {"PrefetchAcrossPersistent": 1, "TileProcessingStrategy": "StreamK"}],
    "half_plr": [{"HalfPLR": 1, "PrefetchGlobalRead": 1},
                 {"HalfPLR": 1, "PrefetchGlobalRead": 2}],
}


def _mode(value):
    return {"StinkyTofuGirFrameMode": value}


def test_a_forced_lower_changes_the_kernels_with_three_buffers_alone(tmp_path):
    # A kernel that cannot be lowered keeps its mode, a UseLoopModel one included. A forced mode
    # takes the third LDS buffer from a kernel written without the loop model, by design.
    entries = tuple(entry for entry in corpus.MANIFEST
                    if all(family != Families.TDM3 for family, _ in entry.expect)) \
        + tuple(corpus.configEntries(path)[0] for path in (_ULM, _TDMPLUSLDS))
    default = corpus.digestManifest(entries, os.path.join(str(tmp_path), "default"))
    lower = corpus.digestManifest(entries, os.path.join(str(tmp_path), "lower"),
                                  overrides=_mode("lower"))
    assert sum(kernel["family"] == "loop_model" for kernel in default["kernels"]) >= 2
    assert corpus.compareDigests(default, lower) == []


@pytest.mark.parametrize("skipped", [1, 2])
def test_a_recorded_kernel_whose_read_cursor_misses_a_swap_is_refused(monkeypatch, capsys, skipped):
    """The storage check cannot see this fault: it takes its candidates from the cursor that is
    wrong. K6 compares the tokens with the swaps of the read address."""
    from tensilelite.Components.GirFrame import Recorder
    entry = next(entry for entry in corpus.MANIFEST
                 if any(family == Families.TDM2_PGR2 for family, _ in entry.expect))
    swapRead, calls = Recorder.LdsCursor.swapRead, []

    def missing(cursor):
        calls.append(cursor)
        if len(calls) != skipped:
            swapRead(cursor)

    monkeypatch.setattr(Recorder.LdsCursor, "swapRead", missing)
    (kernel,) = corpus.digestManifest((entry,), tokens=False)["kernels"]
    assert len(calls) >= skipped
    # The writer turns the refusal into a warning and an error code.
    assert kernel["err"] != 0
    assert "LDS read(s) carry the token of another LDS buffer" in capsys.readouterr().out


def test_every_read_ahead_names_the_buffer_the_read_address_moved_to():
    """A trip that prefetches two or three sub-iterations of the next one moves its read address
    once, so all of those reads name one buffer. K6 refuses a kernel whose tokens move again."""
    entry = corpus.configEntries(_TDM)[7]
    seen = set()
    for base, src, err, kernel in emit_kernels_from_config(
            entry.config, limit=entry.limit, arch="gfx1250", canonical=False,
            problem_index=entry.problem, with_kernels=True):
        if Families.classify(kernel) == Families.TDM2_PGR2:
            assert err == 0 and src, base
            seen.add(kernel["PrefetchLocalRead"])
    assert seen == {2, 3}


def test_the_trip_after_an_expand_pointer_swap_loop_reads_the_buffer_it_filled():
    """The even exit of an ExpandPointerSwap loop moves the local-write address on by one buffer and
    the offset back by one. The write token must stay with them: the trip after the loop reads what
    it wrote, so its stores and its last reads name one buffer, and its first reads the other."""
    results = emit_kernels_from_config(_ZGEMM, limit=2, arch="gfx1250", canonical=False,
                                       problem_index=0, with_kernels=True)
    assert results
    for base, src, err, kernel in results:
        assert err == 0 and kernel["ExpandPointerSwap"] and kernel["PrefetchGlobalRead"] == 2, base
        start = src.index("\nlabel_LoopEndL:")
        trip = re.findall(r"^ds_(store|load)_\w+ .*sync LDS(\d)", src[start:src.index(
            "\nlabel_", start + 1)], re.M)
        kinds = [kind for kind, _token in trip]
        assert kinds[0] == kinds[-1] == "load" and "store" in kinds, base
        filled = {token for kind, token in trip if kind == "store"}
        assert filled == {trip[-1][1]} and trip[0][1] not in filled, base


@pytest.mark.parametrize("name", _LOWERED)
def test_a_lowered_kernel_comes_out_as_written_with_tokens_and_its_frame_dumps_agree(
        name, tmp_path, monkeypatch):
    """Lowering takes the recorder, Finalize, the contract StinkyTofu imports, the tokens it derives
    and both frame dumps through a real kernel. StinkyTofu refuses a kernel whose derived tokens
    are not its writer's, and FrameDiff finds TensileLite's frame and StinkyTofu's in agreement."""
    from tensilelite.Components.GirFrame.FrameDiff import compare_directory
    entry = corpus.Entry(*_LOWERED[name], frozenset())
    frames = os.path.join(str(tmp_path), "frames")
    lowered, withModes = [], corpus.withModes

    def noted(results, overrides=None):
        results = withModes(results, overrides)
        lowered.extend((src, kernel) for _, src, _, kernel, mode in results if mode == "lower")
        return results

    monkeypatch.setattr(corpus, "withModes", noted)
    off = corpus.digestManifest((entry,), os.path.join(str(tmp_path), "off"),
                                overrides=_mode("off"))
    lower = corpus.digestManifest((entry,), os.path.join(str(tmp_path), "lower"),
                                  overrides={"StinkyTofuGirFrameDumpDir": frames})
    assert not lower["failures"] and not [kernel for kernel in lower["kernels"] if kernel["err"]]
    assert corpus.modeChanges(off, lower)[("off", "lower")]
    assert corpus.compareDigests(off, lower) == []
    for brings in _BRINGS.get(name, []):
        assert any(all(kernel[key] == value for key, value in brings.items())
                   for _, kernel in lowered), brings
    reports = compare_directory(frames)
    errors = [str(error) for report in reports for error in report.errors()]
    assert reports
    if name != "rap":
        assert not errors
        return
    # The writer guards the reuse copy with a branch that is always taken, so that StinkyTofu sees
    # an edge into it from the first copy. FrameDiff follows that edge and finds no barrier. Control
    # gets there from the end of a tile, outside the region the dumps cover, behind a barrier.
    assert errors and all("no barrier of the kernel covers" in error for error in errors), errors
    (reuse,) = [src for src, kernel in lowered if kernel["ReuseAcrossPersistent"]]
    handoff = reuse[reuse.index("\nlabel_PersistentLoopClose:"):
                    reuse.index("// branch to label_RAP_IterN")]
    assert re.search(r"^s_wait_dscnt 0.*\ns_barrier_signal.*\ns_barrier_wait", handoff, re.M)


@pytest.mark.parametrize("problem", [0, 5], ids=["tdm2_pgr2", "local_write"])
def test_lowering_a_gfx1251_kernel_changes_nothing(tmp_path, problem):
    entry = corpus.Entry(corpus.CORPUS_CONFIG, problem, 1, frozenset())
    off = corpus.digestManifest((entry,), os.path.join(str(tmp_path), "off"), arch="gfx1251",
                                overrides=_mode("off"))
    lower = corpus.digestManifest((entry,), os.path.join(str(tmp_path), "lower"), arch="gfx1251")
    assert corpus.modeChanges(off, lower) == {("off", "lower"): 1}
    assert corpus.compareDigests(off, lower) == []


def test_lowering_keeps_the_gap_the_writer_leaves_with_one_lds_buffer(tmp_path):
    """Each trip reads the one buffer and fills it again. The writer puts a barrier between the fill
    and its reads, and none between the reads and the next fill, so a wave can fill the buffer while
    another still reads it. Lower derives the tokens of what the writer wrote, and FrameDiff reports
    that gap and nothing else."""
    from tensilelite.Components.GirFrame.FrameDiff import compare_directory
    entry = corpus.Entry(corpus.CORPUS_CONFIG, 13, 2, frozenset())
    frames = os.path.join(str(tmp_path), "frames")
    off = corpus.digestManifest((entry,), os.path.join(str(tmp_path), "off"),
                                overrides=_mode("off"))
    lower = corpus.digestManifest((entry,), os.path.join(str(tmp_path), "lower"),
                                  overrides={"StinkyTofuGirFrameDumpDir": frames})
    assert corpus.modeChanges(off, lower) == {("off", "lower"): 2}
    assert corpus.compareDigests(off, lower) == []
    reports = compare_directory(frames)
    assert len(reports) == 2
    for report in reports:
        errors = [str(error) for error in report.errors()]
        assert errors and all("cross-agent WAR" in error
                              and "no barrier of the kernel covers" in error
                              for error in errors), report


@pytest.mark.parametrize("mode", ["off", "lower"])
def test_a_forced_mode_changes_the_tdm3_kernels_alone(mode):
    # No token orders three buffers, so a tdm3 kernel falls back to two, under the name of a
    # two-buffer kernel.
    entries = tuple(entry for entry in corpus.MANIFEST
                    if any(family == Families.TDM3 for family, _ in entry.expect)) \
        + (corpus.MANIFEST[0],)
    default = corpus.digestManifest(entries, tokens=False)
    forced = corpus.digestManifest(entries, tokens=False, overrides=_mode(mode))
    assert not default["failures"] and not forced["failures"]
    tdm3 = {(kernel["entry"], kernel["kernel"]) for kernel in default["kernels"]
            if kernel["family"] == Families.TDM3}
    assert len(tdm3) == len(entries) - 1
    assert not [kernel for kernel in forced["kernels"] if kernel["family"] == Families.TDM3]
    changes = corpus.compareDigests(default, forced, asmOnly=True)
    assert {(entry, kernel) for what, entry, kernel in changes if what == "missing"} == tdm3
    assert sorted(what for what, _entry, _kernel in changes) \
        == ["missing"] * len(tdm3) + ["new"] * len(tdm3)


@pytest.mark.parametrize("problem", [6, 10, 11])
def test_an_owned_tdm3_kernel_takes_gir_s_fences_in_place_of_the_writer_s(problem):
    # Problems 10 and 11 have LocalSplitU 2. StinkyTofu aborts when a cross-wave hazard of an owned
    # kernel reaches its consumer on a path without a fence, so emitting one checks its fences.
    results = emit_kernels_from_config(corpus.CORPUS_CONFIG, limit=1, arch="gfx1250",
                                       canonical=False, problem_index=problem,
                                       with_kernels=True)
    [(_base, src, err, kernel)] = results
    assert err == 0 and Families.classify(kernel) == Families.TDM3
    assert "GIR fence" in src
    assert "bypass sync" not in src and "auto token transition barrier" not in src


def test_an_owned_tdm3_kernel_drains_on_the_short_arm_alone():
    # The arm that skips the second prefetch holds no instruction of its own. Finalize anchors it, so
    # it stays a path of the frame and pays for its own drain; the join keeps the long arm's last
    # fill in flight. Without the anchor every tile waits for both fills at the join.
    [(_base, src, err, kernel)] = emit_kernels_from_config(
        "tensilelite/Tests/common/gemm/gfx12/tdm_3lds_buffers_gfx1250.yaml", limit=1, arch="gfx1250",
        canonical=False, problem_index=0, with_kernels=True)
    assert err == 0 and Families.classify(kernel) == Families.TDM3
    arm, join = src.index("\nlabel_skipPGR2_1:"), src.index("\nlabel_skipPGR2_2:")
    assert re.findall(r"s_wait_tensorcnt (\d+)", src[arm:join]) == ["0"]
    assert re.search(r"s_wait_tensorcnt (\d+)", src[join:]).group(1) == "1"


@pytest.mark.parametrize("problem", [6, 9])
def test_an_owned_tdm3_kernel_keeps_a_fill_in_flight_through_its_main_loop(problem):
    # Each trip reads the buffer filled two trips before, so no wait of the loop drains the tensor
    # counter, the scales' read of MX problem 6 included. A short trip reaches the loop's guard with
    # the first prefetch alone, and the guard sends it to the one-trip exit, which drains: the
    # loop's entry has both prefetches in flight and drains nothing.
    [(_base, src, err, kernel)] = emit_kernels_from_config(
        corpus.CORPUS_CONFIG, limit=1, arch="gfx1250", canonical=False, problem_index=problem,
        with_kernels=True)
    assert err == 0 and Families.classify(kernel) == Families.TDM3
    start = src.index("\nlabel_LoopBeginL:")
    end = re.compile(r"s_cbranch_\w+\s+label_LoopBeginL\b").search(src, start).start()
    waits = re.findall(r"s_wait_tensorcnt (\d+)", src[start:end])
    assert waits and "0" not in waits
    entry = src.index("\nlabel_openLoopL:")
    assert "s_wait_tensorcnt 0" not in src[entry:src.index("s_barrier_signal", entry)]
    assert "s_wait_tensorcnt 0" in src[src.index("\nlabel_toPGR1:"):]
