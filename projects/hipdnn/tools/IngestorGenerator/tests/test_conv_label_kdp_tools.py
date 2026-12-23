# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Refusals and ordinal handling of the conv label pack tools (make_conv_flex_kdp.py,
make_conv_direct_label_kdp.py, make_conv_implicit_label_kdp.py, make_conv_direct_kdp.py)
and of their shared conv_label_kdp_common.py.

The tool runs work on a temporary copy of a shipped gfx950 bundle; they are skipped when
numpy (the rocKE builders) is missing or the bundle's DVC outputs are not pulled."""

import collections
import json
import shutil
import sys
from pathlib import Path

import pytest

_TOOLS = Path(__file__).resolve().parent.parent / "tools"
sys.path.insert(0, str(_TOOLS))

import conv_label_kdp_common as common  # noqa: E402
import launch_surface  # noqa: E402

_REPO = launch_surface.find_repo_root(_TOOLS)
_DESCRIPTORS = (
    _REPO
    / "dnn-providers/hip-kernel-provider/src/engines/kernel_ingestor_engine"
    / "descriptors/rocKE"
)
_FIXTURES = Path(__file__).resolve().parent / "fixtures" / "conv_label_packs"
_FWD = "gfx950_conv_fwd_aot"
_DGRAD = "gfx950_conv_dgrad_aot"


def _pack(path: Path, entries):
    """A pack holding ``entries``: (instance_id, ordinal or None)."""
    descs = []
    for iid, ordinal in entries:
        md = {"instance_id": iid}
        if ordinal is not None:
            md["block_q"] = ordinal
        descs.append({"metadata": md})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"kernelDescriptors": descs}))
    return path


# ---------------------------------------------------------------------------
# conv_label_kdp_common: Kept, pack_path, check_dvc_outputs
# ---------------------------------------------------------------------------


def _number(kept, groups):
    entries = {iid: {"iid": iid} for group in groups for iid in group}
    kept.number(
        [[entries[i] for i in group] for group in groups],
        lambda e: e,
        lambda e: e["iid"],
    )
    return {iid: e.get("block_q") for iid, e in entries.items()}


def test_kept_entries_keep_their_ordinal_and_new_ones_take_the_next(tmp_path):
    pack = _pack(tmp_path / "p.kdp.json", [("a", 7), ("b", 3), ("c", 0)])
    kept = common.Kept([pack], "block_q")
    # a and b share a tuple with the new x and y; c and z are alone in theirs.
    got = _number(kept, [["x", "a", "b", "y"], ["c"], ["z"]])
    assert got == {"a": 7, "b": 3, "x": 8, "y": 9, "c": 0, "z": None}


def test_new_entries_of_a_new_tuple_are_numbered_from_one(tmp_path):
    kept = common.Kept([tmp_path / "missing.kdp.json"], "block_q")
    assert _number(kept, [["x", "y"], ["z"]]) == {"x": 1, "y": 2, "z": None}


def test_renumber_ignores_the_existing_packs(tmp_path):
    pack = _pack(tmp_path / "p.kdp.json", [("a", 7), ("b", 3)])
    kept = common.Kept([pack], "block_q", renumber=True)
    assert _number(kept, [["b", "a"]]) == {"b": 1, "a": 2}
    assert kept.sorted("p.kdp.json", ["b", "a"], lambda e: e) == ["b", "a"]


def test_kept_entries_keep_their_place_and_new_ones_follow(tmp_path):
    pack = _pack(tmp_path / "p.kdp.json", [("c", 1), ("a", 2), ("b", 3)])
    kept = common.Kept([pack], "block_q")
    assert kept.sorted("p.kdp.json", ["a", "x", "b", "c", "w"], lambda e: e) == [
        "c",
        "a",
        "b",
        "x",
        "w",
    ]
    # another pack's order does not apply
    assert kept.sorted("q.kdp.json", ["b", "a"], lambda e: e) == ["b", "a"]


def test_ordinals_of_other_packs_count_as_in_use(tmp_path):
    """A fresh entry numbers past the ordinals the bundle's other packs use for its
    tuple, and is not 'alone' (no ordinal) when another pack holds the tuple."""
    kept = common.Kept([tmp_path / "missing.kdp.json"], "block_q")
    entries = {iid: {"iid": iid} for iid in "xyz"}
    kept.number(
        {("t",): [entries["x"], entries["y"]], ("u",): [entries["z"]]},
        lambda e: e,
        lambda e: e["iid"],
        taken={("t",): {0, 1, 2}, ("u",): {0}},
    )
    assert [entries[i].get("block_q") for i in "xyz"] == [3, 4, 1]


def test_bundle_tuples_read_every_pack_but_the_skipped_ones(tmp_path):
    kmd = {"fields": [{"name": "block_q", "default_value": 0}]}
    ued = {"knobs": ["tile_h", "block_q"]}
    for name, ordinal in (("own.kdp.json", 1), ("other.kdp.json", 2)):
        (tmp_path / name).write_text(
            json.dumps(
                {
                    "kernelDescriptors": [
                        {
                            "metadata": {
                                "dtype": "bf16",
                                "tile_h": 4,
                                "block_q": ordinal,
                                "filter_h": 1,
                            }
                        }
                    ]
                }
            )
        )
    taken, full = common.bundle_tuples(
        tmp_path, kmd, ued, "block_q", lambda name: name == "own.kdp.json"
    )
    assert taken == {("bf16", 4): {2}}
    assert sum(full.values()) == 1


def test_pack_path_is_the_bundles_artifacts_unless_told_otherwise(tmp_path):
    bundle = tmp_path / "b"
    assert common.pack_path(bundle, "n.kdp.json") == bundle / "artifacts/n.kdp.json"
    # A pack beside the descriptors is not where the bundle ships it.
    bundle.mkdir()
    (bundle / "n.kdp.json").write_text("{}")
    assert common.pack_path(bundle, "n.kdp.json") == bundle / "artifacts/n.kdp.json"
    assert common.pack_path(bundle, "n.kdp.json", tmp_path) == tmp_path / "n.kdp.json"


def test_a_bundle_whose_dvc_outputs_are_not_pulled_is_refused(tmp_path):
    bundle = tmp_path / "b"
    bundle.mkdir()
    (bundle / "artifacts.dvc").write_text(
        "outs:\n- md5: x.dir\n  nfiles: 2\n  path: artifacts\n"
    )
    with pytest.raises(SystemExit, match="not pulled"):
        common.check_dvc_outputs(bundle)
    (bundle / "artifacts").mkdir()
    (bundle / "artifacts/one.kdp.json").write_text("{}")
    with pytest.raises(SystemExit, match="found 1"):
        common.check_dvc_outputs(bundle)
    (bundle / "artifacts/two.kdp.json").write_text("{}")
    common.check_dvc_outputs(bundle)


# ---------------------------------------------------------------------------
# The tools on a copy of a shipped bundle
# ---------------------------------------------------------------------------


@pytest.fixture
def rocke():
    pytest.importorskip("numpy", reason="the rocKE builders need numpy")
    import conv_aot_common

    # The tests import rocKE's kernels before any tool binds it.
    conv_aot_common.bind_rocke(common.DEFAULT_ROCKE_ROOT)


def _bundle(name, tmp_path):
    source = _DESCRIPTORS / name
    try:
        common.check_dvc_outputs(source)
    except SystemExit as exc:
        pytest.skip(str(exc))
    target = tmp_path / name
    shutil.copytree(source, target)
    return target


def _labels(name):
    return [
        line.split("#", 1)[0].strip()
        for line in (_FIXTURES / name).read_text().splitlines()
        if line.split("#", 1)[0].strip()
    ]


def _write(tmp_path, name, labels):
    path = tmp_path / name
    path.write_text("".join(f"{label}\n" for label in labels))
    return str(path)


def _descs(path):
    return json.loads(Path(path).read_text())["kernelDescriptors"]


def _unpulled_bundle(name, tmp_path):
    """The bundle as git tracks it: its descriptors and ``.dvc`` files, none of the DVC
    outputs (artifacts/, heuristics/). Built from the checkout, so it exists whether
    or not the real bundle is pulled."""
    target = tmp_path / name
    shutil.copytree(
        _DESCRIPTORS / name,
        target,
        ignore=shutil.ignore_patterns("artifacts", "heuristics"),
    )
    return target


def test_every_tool_refuses_a_bundle_without_its_dvc_outputs(tmp_path):
    import make_conv_direct_kdp
    import make_conv_direct_label_kdp
    import make_conv_flex_kdp
    import make_conv_implicit_label_kdp

    bundle = _unpulled_bundle(_FWD, tmp_path)
    assert list(bundle.glob("*.dvc")), "the bundle tracks no .dvc file"
    labels = str(_FIXTURES / "fwd_label.txt")
    for main in (
        make_conv_flex_kdp.main,
        make_conv_direct_label_kdp.main,
        make_conv_implicit_label_kdp.main,
        make_conv_direct_kdp.main,
    ):
        with pytest.raises(SystemExit, match="not pulled"):
            main(["--bundle", str(bundle), "--direction", "fwd", "--labels", labels])


def test_a_renamed_bundle_folder_is_reported_not_a_traceback(tmp_path):
    bundle = _unpulled_bundle(_FWD, tmp_path)
    renamed = bundle.rename(tmp_path / "renamed")
    with pytest.raises(SystemExit, match="renamed"):
        common.load_bundle(renamed)


def test_check_dvc_outputs_compares_content_not_only_counts(tmp_path):
    """A stale pull has the recorded number of files: the .dir md5 tells."""
    bundle = tmp_path / "b"
    (bundle / "heuristics").mkdir(parents=True)
    (bundle / "heuristics/a.json").write_text("{}")
    md5 = common.dir_md5(bundle / "heuristics")
    (bundle / "heuristics.dvc").write_text(
        f"outs:\n- md5: {md5}.dir\n  nfiles: 1\n  path: heuristics\n"
    )
    common.check_dvc_outputs(bundle)
    (bundle / "heuristics/a.json").write_text('{"stale": 1}')
    with pytest.raises(SystemExit, match="differs"):
        common.check_dvc_outputs(bundle)


def test_check_dvc_outputs_only_warns_on_the_tools_own_output(tmp_path, capsys):
    bundle = tmp_path / "b"
    (bundle / "artifacts").mkdir(parents=True)
    (bundle / "artifacts/a.kdp.json").write_text("{}")
    (bundle / "artifacts.dvc").write_text(
        f"outs:\n- md5: {'0' * 32}.dir\n  nfiles: 1\n  path: artifacts\n"
    )
    common.check_dvc_outputs(bundle)
    assert "differs from artifacts.dvc" in capsys.readouterr().err


def test_check_unambiguous_refuses_a_tuple_another_pack_holds():
    ued = {"knobs": ["tile_h", "block_q"]}
    mine = [{"dtype": "bf16", "tile_h": 1, "block_q": 1, "filter_h": 1}]
    other = collections.Counter((("bf16", 1, 1, 1) + (None,) * (len(common.CAPS) - 1),))
    common.check_unambiguous(mine, collections.Counter(()), ued)
    with pytest.raises(SystemExit, match="still collide"):
        common.check_unambiguous(mine, other, ued)
    # the same knobs with another capability never serve one graph
    mine[0]["filter_h"] = 3
    common.check_unambiguous(mine, other, ued)
    with pytest.raises(SystemExit, match="still collide"):
        common.check_unambiguous(mine + mine, collections.Counter(()), ued)


def test_wgrad_knob_tuples_are_per_dtype():
    """A wgrad ig run checks a label's knob tuple against the bundle's other packs, the
    other dtype's ig pack among them: mirrored labels share every knob, so the tuple
    carries the dtype (as bundle_tuples keys it) or a second-dtype run drops them all.
    """
    import make_conv_implicit_label_kdp as tool

    knobs = ["tile_m", "split_k"]
    bf16 = {"dtype": "bf16", "tile_m": 128, "split_k": 2}
    taken = {tool.knob_tuple(bf16, knobs)}
    assert tool.knob_tuple(dict(bf16, dtype="fp16"), knobs) not in taken
    assert tool.knob_tuple(dict(bf16), knobs) in taken
    assert tool.knob_tuple(dict(bf16, tile_m=64), knobs) not in taken


def test_a_rerun_appends_a_new_label_and_keeps_every_other(rocke, tmp_path, capsys):
    """Dropping a label and adding it back puts it last with the next free ordinal of
    its knob tuple; every other instance keeps its ordinal and place."""
    import make_conv_direct_label_kdp as tool

    bundle = _bundle(_FWD, tmp_path)
    run = lambda labels: tool.main(  # noqa: E731
        [
            "--bundle",
            str(bundle),
            "--direction",
            "fwd",
            "--rr-udd",
            str(bundle / f"{_FWD}_label_rr.udd.json"),
            "--labels",
            _write(tmp_path, "l.txt", labels),
        ]
    )
    pack = common.pack_path(bundle, f"{_FWD}_label_fp16.kdp.json")
    shipped = _descs(pack)
    # A label whose knob tuple other shipped labels share (it carries an ordinal).
    ued = json.loads((bundle / f"{_FWD}.ued.json").read_text())["knobs"]
    tup = lambda d: tuple(  # noqa: E731
        d["metadata"].get(k) for k in ued if k != "block_q"
    )
    shared = [d for d in shipped if sum(tup(o) == tup(d) for o in shipped) > 1]
    assert shared, "the fp16 label pack has no shared knob tuple to test with"
    moved = shared[0]["metadata"]["instance_id"]
    labels = _labels("fwd_label.txt")
    run([x for x in labels if x != moved])
    without = _descs(pack)
    assert [d["metadata"]["instance_id"] for d in without] == [
        d["metadata"]["instance_id"]
        for d in shipped
        if d["metadata"]["instance_id"] != moved
    ]
    run(labels)
    back = _descs(pack)
    assert back[:-1] == without
    assert back[-1]["metadata"]["instance_id"] == moved
    used = {d["metadata"]["block_q"] for d in without if tup(d) == tup(shared[0])}
    assert back[-1]["metadata"]["block_q"] == max(used) + 1
    # --renumber restores the tool's own order and 1..n numbering
    tool.main(
        [
            "--bundle",
            str(bundle),
            "--direction",
            "fwd",
            "--rr-udd",
            str(bundle / f"{_FWD}_label_rr.udd.json"),
            "--labels",
            _write(tmp_path, "l.txt", labels),
            "--renumber",
        ]
    )
    ids = [d["metadata"]["instance_id"] for d in _descs(pack)]
    assert ids == sorted(ids)
    capsys.readouterr()


def test_flex_refuses_a_split_c_prep_flip_label(rocke, tmp_path, capsys):
    import make_conv_flex_kdp as tool

    bundle = _bundle(_DGRAD, tmp_path)
    split = [
        x
        for x in _labels("fwd_nchw_flex.txt")
        if x.startswith("fwd-") and "-split_c=1-" not in x and "-wt=" not in x
    ]
    assert split, "no split-C forward flex label in the fixtures"
    with pytest.raises(SystemExit, match="split_c 1"):
        tool.main(
            [
                "--bundle",
                str(bundle),
                "--direction",
                "dgrad",
                "--labels",
                _write(tmp_path, "none.txt", []),
                "--prep-flip-labels",
                _write(tmp_path, "flip.txt", split[:1]),
                "--udd",
                f"split_c={bundle / (_DGRAD + '_nchw_flex_split_c.udd.json')}",
                "--out-dir",
                str(tmp_path / "out"),
            ]
        )
    assert not (tmp_path / "out").exists()


def _implicit(bundle, tmp_path, direction, labels, *extra):
    import make_conv_implicit_label_kdp as tool

    return tool.main(
        [
            "--bundle",
            str(bundle),
            "--direction",
            direction,
            "--labels",
            _write(tmp_path, "ig.txt", labels),
            "--out-dir",
            str(tmp_path / "out"),
            *extra,
        ]
    )


def test_implicit_refuses_split_k_for_dgrad_before_writing(rocke, tmp_path, capsys):
    bundle = _bundle(_DGRAD, tmp_path)
    label = _labels("dgrad_ig_fp16.txt")[0]
    with pytest.raises(SystemExit):
        _implicit(bundle, tmp_path, "dgrad", [label, f"{label} @split_k=4"])
    assert "@split_k" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_implicit_refuses_split_k_without_its_udd_before_writing(
    rocke, tmp_path, capsys
):
    bundle = _bundle(_FWD, tmp_path)
    labels = _labels("fwd_ig_fp16.txt")
    assert any("@split_k" in x for x in labels)
    with pytest.raises(SystemExit):
        _implicit(bundle, tmp_path, "fwd", labels)
    assert "--split-udd" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_implicit_refuses_a_run_that_keeps_no_label(rocke, tmp_path, capsys):
    bundle = _bundle(_FWD, tmp_path)
    # a dgrad label is no forward label: dropped, and nothing is left to write
    dgrad = _labels("dgrad_ig_fp16.txt")[0]
    with pytest.raises(SystemExit, match="no label was kept"):
        _implicit(bundle, tmp_path, "fwd", [dgrad])
    assert not (tmp_path / "out").exists()
    assert not list(bundle.rglob("*_ig_None*"))


def test_implicit_drops_a_forward_label_in_a_dgrad_run(rocke, tmp_path, capsys):
    """A label that is no dgrad implicit-GEMM identity is dropped and reported, like a
    dgrad label in a forward run (here nothing is left to write), not a traceback."""
    bundle = _bundle(_DGRAD, tmp_path)
    fwd = _labels("fwd_ig_fp16.txt")[0]
    with pytest.raises(SystemExit, match=r"no label was kept \(1 dropped\)"):
        _implicit(bundle, tmp_path, "dgrad", [fwd])
    assert not (tmp_path / "out").exists()


def _shipped_ids(bundle, mark):
    return {
        d["metadata"]["instance_id"]
        for p in bundle.rglob("*.kdp.json")
        if mark in p.name
        for d in _descs(p)
    }


def test_label_tool_drops_a_kernel_an_fx_pack_ships(rocke, tmp_path, capsys):
    """One kernel never ships in two packs: a label whose stable hash an fx pack
    holds (under its hash id) is dropped from the label packs."""
    import make_conv_direct_label_kdp as tool
    from kernels.conv.kernel_identity import KernelIdentity

    bundle = _bundle(_FWD, tmp_path)
    fx_hashes = _shipped_ids(bundle, "_fx_")
    label = next(
        x
        for x in _labels("fwd_fx.txt")
        if x.startswith("fwd-direct_depthwise_win-")
        and KernelIdentity.from_label(x).stable_hash() in fx_hashes
    )
    out = tmp_path / "out"
    out.mkdir()
    report = tmp_path / "report.json"
    assert tool.main(
        [
            "--bundle",
            str(bundle),
            "--direction",
            "fwd",
            "--labels",
            _write(tmp_path, "l.txt", [label]),
            "--out-dir",
            str(out),
            "--report",
            str(report),
        ]
    ) in (0, None)
    dropped = json.loads(report.read_text())["dropped"]
    assert "shipped already" in dropped[label]
    assert not list(out.glob("*.kdp.json"))


def test_fx_tool_drops_a_kernel_a_label_pack_ships(rocke, tmp_path, capsys):
    """The fx tool compares hashes with the label packs' label ids: a label a label
    pack ships is dropped there (the instance_id of an fx spec is a hash)."""
    import make_conv_direct_kdp as tool

    bundle = _bundle(_FWD, tmp_path)
    shipped = sorted(_shipped_ids(bundle, "_label_fp16"))
    label = next(x for x in shipped if x.startswith("fwd-direct_depthwise_win-fp16"))
    out = tmp_path / "out"
    out.mkdir()
    report = tmp_path / "report.json"
    code = tool.main(
        [
            "--bundle",
            str(bundle),
            "--direction",
            "fwd",
            "--labels",
            _write(tmp_path, "l.txt", [label]),
            "--out-dir",
            str(out),
            "--report",
            str(report),
        ]
    )
    assert code in (0, None)
    dropped = dict(json.loads(report.read_text())["dropped"])
    assert dropped.get(label) == "shipped already"
    assert not list(out.glob("*.kdp.json"))


# ---------------------------------------------------------------------------
# Several runs into one bundle: ordinals and collisions look at every pack
# ---------------------------------------------------------------------------

_F1X1 = (
    "fwd-direct_fwd_flex_mfma-bf16-2d-f1x1-p0x0-s2x2-d1x1-c0k0-bk=256-{}"
    "-split_c=1-wave64-gfx950-llvm24"
)
#: Fresh forward flex labels of one capability set: flex metadata leaves bk / bx / flat /
#: xcd at their defaults, so their enrolled knob tuples differ only in the ordinal.
_FRESH = [_F1X1.format(x) for x in ("bx=128-xcd=true", "flat=true-xcd=true")]
_FRESH_B = [_F1X1.format(x) for x in ("bx=128-flat=true", "bx=128-flat=true-xcd=true")]


def _flex(bundle, tmp_path, labels, *extra, direction="fwd"):
    import make_conv_flex_kdp as tool

    return tool.main(
        [
            "--bundle",
            str(bundle),
            "--direction",
            direction,
            "--labels",
            _write(tmp_path, f"flex{len(extra)}{abs(hash(tuple(labels)))}.txt", labels),
            *extra,
        ]
    )


def _enrolled(bundle, pack_names):
    """The whole enrolled tuple (dtype, every UED knob, the capabilities) of every
    instance of the packs."""
    ued = json.loads((bundle / f"{bundle.name}.ued.json").read_text())["knobs"]
    names = ("dtype", *ued, *common.CAPS)
    return [
        tuple(d["metadata"].get(n) for n in names)
        for name in pack_names
        for d in _descs(common.pack_path(bundle, name))
    ]


def test_two_suffix_runs_never_hand_out_the_same_ordinal(rocke, tmp_path, capsys):
    """Regression: a bundle gets several flex runs (one per suffix). Each numbered its
    own new labels from 1, so two runs gave two kernels one enrolled knob tuple; the
    generic plan builder then throws "Ambiguous enrolled knob tuple"."""
    bundle = _bundle(_FWD, tmp_path)
    _flex(bundle, tmp_path, _FRESH, "--suffix", "_run_a")
    _flex(bundle, tmp_path, _FRESH_B, "--suffix", "_run_b")
    capsys.readouterr()
    tuples = _enrolled(
        bundle, [f"{_FWD}_run_a_bf16.kdp.json", f"{_FWD}_run_b_bf16.kdp.json"]
    )
    assert len(tuples) == 4
    assert len(set(tuples)) == 4, "two kernels enroll one knob tuple"


def test_a_label_run_numbers_past_the_flex_packs_of_the_bundle(rocke, tmp_path, capsys):
    import make_conv_direct_label_kdp as label_tool

    bundle = _bundle(_FWD, tmp_path)
    _flex(bundle, tmp_path, _FRESH, "--suffix", "_run_a")
    # A label of the same capabilities and tile knobs (a tap1d-like label is not
    # needed: the flex packs hold them too, which is what is checked).
    flex = f"{_FWD}_run_a_bf16.kdp.json"
    before = _enrolled(bundle, [flex])
    assert len(set(before)) == 2
    label_tool.main(
        [
            "--bundle",
            str(bundle),
            "--direction",
            "fwd",
            "--rr-udd",
            str(bundle / f"{_FWD}_label_rr.udd.json"),
            "--labels",
            str(_FIXTURES / "fwd_label.txt"),
        ]
    )
    capsys.readouterr()
    packs = [flex, f"{_FWD}_label_bf16.kdp.json", f"{_FWD}_label_fp16.kdp.json"]
    every = _enrolled(bundle, packs)
    assert len(set(every)) == len(every)


def test_flex_drops_a_kernel_another_pack_ships(rocke, tmp_path, capsys):
    """Regression: a label of the _nchw_flex list appended to the _nhwc_flex list was
    written to both packs under one descriptor id."""
    bundle = _bundle(_FWD, tmp_path)
    shipped = common.pack_path(bundle, f"{_FWD}_nhwc_flex_bf16.kdp.json")
    before = shipped.read_bytes()
    nchw = next(
        x
        for x in _labels("fwd_nchw_flex.txt")
        if "-bf16-" in x and "-split_c=1-" in x and "-wt=" not in x
    )
    report = tmp_path / "report.json"
    _flex(
        bundle,
        tmp_path,
        _labels("fwd_nhwc_flex.txt") + [nchw],
        "--suffix",
        "_nhwc_flex",
        "--udd",
        f"split_c={bundle / (_FWD + '_split_c.udd.json')}",
        "--report",
        str(report),
    )
    capsys.readouterr()
    assert "shipped already in" in json.loads(report.read_text())["dropped"][nchw]
    assert shipped.read_bytes() == before
    ids = [d["id"] for p in bundle.rglob("*.kdp.json") for d in _descs(p)]
    flex_ids = [i for i in ids if ids.count(i) > 1 and "flex" in str(i)]
    assert not flex_ids


def test_flex_drops_a_split_c_kernel_the_dgrad_engine_cannot_dispatch(
    rocke, tmp_path, capsys
):
    """A forward flex label with split-C run as a dgrad has no handler after the
    transpose (rtc_split_c): dropped, not written."""
    bundle = _bundle(_DGRAD, tmp_path)
    label = next(
        x
        for x in _labels("fwd_nchw_flex.txt")
        if x.startswith("fwd-") and "-split_c=1-" not in x and "-wt=" not in x
    )
    report = tmp_path / "report.json"
    import make_conv_flex_kdp as tool

    tool.main(
        [
            "--bundle",
            str(bundle),
            "--direction",
            "dgrad",
            "--labels",
            _write(tmp_path, "l.txt", [label]),
            "--out-dir",
            str(tmp_path / "out"),
            "--report",
            str(report),
        ]
    )
    capsys.readouterr()
    assert "no handler" in json.loads(report.read_text())["dropped"][label]
    assert not list((tmp_path / "out").glob("*.kdp.json"))


# ---------------------------------------------------------------------------
# Refusals and bad input
# ---------------------------------------------------------------------------


def test_the_rankers_vocabulary_refuses_an_unknown_value(
    rocke, tmp_path, capsys, monkeypatch
):
    import make_conv_direct_label_kdp as label_tool
    import make_conv_flex_kdp as flex_tool

    bundle = _bundle(_FWD, tmp_path)
    load = common.load_bundle

    def narrowed(path):
        out = load(path)
        out["vocab"] = {"layout": [{"somewhere_else"}]}
        return out

    monkeypatch.setattr(common, "load_bundle", narrowed)
    with pytest.raises(SystemExit, match="unknown to the engine's ranker"):
        flex_tool.main(
            [
                "--bundle",
                str(bundle),
                "--direction",
                "fwd",
                "--labels",
                _write(tmp_path, "l.txt", _FRESH),
                "--suffix",
                "_zz",
                "--out-dir",
                str(tmp_path / "out"),
            ]
        )
    with pytest.raises(SystemExit, match="unknown to the engine's ranker"):
        label_tool.main(
            [
                "--bundle",
                str(bundle),
                "--direction",
                "fwd",
                "--labels",
                str(_FIXTURES / "fwd_label.txt"),
                "--out-dir",
                str(tmp_path / "out"),
            ]
        )
    assert not (tmp_path / "out").exists()


def test_rr_labels_need_the_rr_udd(rocke, tmp_path, capsys):
    import make_conv_direct_label_kdp as tool

    bundle = _bundle(_FWD, tmp_path)
    assert any("_rr_" in x for x in _labels("fwd_label.txt"))
    with pytest.raises(SystemExit):
        tool.main(
            [
                "--bundle",
                str(bundle),
                "--direction",
                "fwd",
                "--labels",
                str(_FIXTURES / "fwd_label.txt"),
                "--out-dir",
                str(tmp_path / "out"),
            ]
        )
    assert "rr labels need --rr-udd" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_flex_split_c_labels_need_their_udd(rocke, tmp_path, capsys):
    bundle = _bundle(_FWD, tmp_path)
    split = [x for x in _labels("fwd_nchw_flex.txt") if "-split_c=1-" not in x]
    assert split
    with pytest.raises(SystemExit):
        _flex(bundle, tmp_path, split[:1], "--out-dir", str(tmp_path / "out"))
    assert "need --udd split_c" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("item", ["bogus=x.json", "split_c", "rtc_split_c=x.json"])
def test_flex_refuses_a_bad_udd_argument(rocke, tmp_path, capsys, item):
    bundle = _bundle(_FWD, tmp_path)
    with pytest.raises(SystemExit):
        _flex(bundle, tmp_path, _FRESH, "--udd", item, "--out-dir", str(tmp_path / "o"))
    assert "--udd" in capsys.readouterr().err


def test_implicit_reports_a_bad_split_k_degree(rocke, tmp_path, capsys):
    bundle = _bundle(_FWD, tmp_path)
    label = _labels("fwd_ig_fp16.txt")[0]
    with pytest.raises(SystemExit):
        _implicit(bundle, tmp_path, "fwd", [f"{label} @split_k=abc"])
    err = capsys.readouterr().err
    assert "@split_k=abc" in err and "Traceback" not in err


def test_implicit_takes_its_names_and_header_from_the_bundle(rocke, tmp_path, capsys):
    """Not from a hard-coded gfx950_conv_{d}_aot: a bundle without the implicit KDP its
    name says is refused with a message, and written names carry bundle.name."""
    bundle = _bundle(_FWD, tmp_path)
    label = _labels("fwd_ig_fp16.txt")[0]
    assert "@" not in label
    _implicit(bundle, tmp_path, "fwd", [label])
    capsys.readouterr()
    packs = list((tmp_path / "out").glob("*_ig_fp16.kdp.json"))
    assert len(packs) == 1
    assert all(d["name"].startswith(f"{_FWD}_fp16_ig_") for d in _descs(packs[0]))
    # the header pack is looked up under the bundle's name
    other = tmp_path / "gfx950_conv_other_aot"
    shutil.copytree(bundle, other)
    with pytest.raises(SystemExit, match="gfx950_conv_other_aot_fp16_compv3_plain"):
        _implicit(other, tmp_path, "fwd", [label])


# ---------------------------------------------------------------------------
# Reruns: instances that disappear, instances that are appended, fx tagging
# ---------------------------------------------------------------------------


def test_a_dropped_instance_is_reported_and_strict_refuses_it(rocke, tmp_path, capsys):
    import make_conv_direct_label_kdp as tool

    bundle = _bundle(_FWD, tmp_path)
    rr = str(bundle / f"{_FWD}_label_rr.udd.json")
    labels = _labels("fwd_label.txt")
    pack = common.pack_path(bundle, f"{_FWD}_label_fp16.kdp.json")
    before = pack.read_bytes()
    gone = _descs(pack)[0]["metadata"]["instance_id"]
    kept = [x for x in labels if x != gone]
    argv = ["--bundle", str(bundle), "--direction", "fwd", "--rr-udd", rr]
    argv += ["--labels", _write(tmp_path, "l.txt", kept)]
    with pytest.raises(SystemExit, match="disappear"):
        tool.main(argv + ["--strict"])
    assert pack.read_bytes() == before, "--strict wrote before refusing"
    capsys.readouterr()
    tool.main(argv)
    assert gone in capsys.readouterr().err


def _run_args(run, bundle, labels_files):
    argv = ["--bundle", str(bundle)]
    argv += [a.replace("{bundle}", str(bundle)) for a in run["args"]]
    for path in labels_files:
        argv += ["--labels", str(path)]
    for name in run.get("prep_flip_labels", []):
        argv += ["--prep-flip-labels", str(_FIXTURES / name)]
    return argv


_MAINS = {
    "make_conv_flex_kdp.py": "make_conv_flex_kdp",
    "make_conv_direct_label_kdp.py": "make_conv_direct_label_kdp",
    "make_conv_implicit_label_kdp.py": "make_conv_implicit_label_kdp",
    "make_conv_direct_kdp.py": "make_conv_direct_kdp",
}
_RUNS = json.loads((_FIXTURES / "runs.json").read_text())["runs"]
#: One recorded run per tool: (bundle, label list); the fx run is a dgrad one (the forward
#: fx packs tag no instance).
_APPEND_RUNS = {
    "make_conv_flex_kdp.py": (_FWD, "fwd_nchw_flex.txt"),
    "make_conv_direct_label_kdp.py": (_FWD, "fwd_label.txt"),
    "make_conv_implicit_label_kdp.py": (_FWD, "fwd_ig_fp16.txt"),
    "make_conv_direct_kdp.py": (_DGRAD, "dgrad_fx.txt"),
}


def _swap_dtype(label):
    if "-fp16-" in label:
        return label.replace("-fp16-", "-bf16-", 1)
    return label.replace("-bf16-", "-fp16-", 1)


@pytest.mark.parametrize("tool_name", sorted(_APPEND_RUNS))
def test_every_tool_keeps_ordinals_and_appends_a_readded_instance(
    rocke, tmp_path, capsys, tool_name
):
    """Drop a tagged instance (and its fp16/bf16 twin) from the list, rerun, add it
    back, rerun: every other instance of its pack keeps ordinal and place, and the
    readded one comes last, and enrolling a tuple no other instance of the pack does."""
    import importlib

    from kernels.conv.kernel_identity import KernelIdentity

    bundle_name, list_name = _APPEND_RUNS[tool_name]
    main = importlib.import_module(_MAINS[tool_name]).main
    run = next(
        r
        for r in _RUNS
        if r["tool"] == tool_name
        and r["bundle"] == bundle_name
        and r["labels"] == [list_name]
    )
    bundle = _bundle(bundle_name, tmp_path)
    source = _FIXTURES / list_name
    lines = source.read_text().splitlines()
    label_of = lambda line: line.split("#", 1)[0].split()[:1]  # noqa: E731
    # an instance id (a label, or the hash of one) -> the list line naming it
    line_of = {}
    for line in lines:
        if label_of(line):
            label = label_of(line)[0]
            line_of[label] = label
            line_of[KernelIdentity.from_label(label).stable_hash()] = label
    pack = moved = None
    for name in run["packs"]:
        for d in _descs(common.pack_path(bundle, name)):
            if d["metadata"].get("block_q") and d["metadata"]["instance_id"] in line_of:
                pack, moved = (
                    common.pack_path(bundle, name),
                    d["metadata"]["instance_id"],
                )
                break
        if moved:
            break
    assert moved, f"no tagged instance of {run['packs']} is named by {list_name}"
    shipped = _descs(pack)
    drop = {line_of[moved], _swap_dtype(line_of[moved])}
    reduced = tmp_path / "reduced.txt"
    reduced.write_text(
        "\n".join(x for x in lines if not label_of(x) or label_of(x)[0] not in drop)
        + "\n"
    )
    assert main(_run_args(run, bundle, [reduced])) in (0, None)
    without = _descs(pack)
    assert moved not in [d["metadata"]["instance_id"] for d in without]
    assert main(_run_args(run, bundle, [source])) in (0, None)
    capsys.readouterr()
    back = _descs(pack)
    assert back[:-1] == without
    assert back[-1]["metadata"]["instance_id"] == moved
    assert len(back) == len(shipped)
    # whatever ordinal it takes (none when nothing else enrolls its tuple any more),
    # it enrolls a tuple of its own
    assert not [d for d in without if _same_tuple(bundle, d, back[-1])]


def _same_tuple(bundle, a, b):
    ued = json.loads((bundle / f"{bundle.name}.ued.json").read_text())["knobs"]
    names = [*ued, *common.CAPS]
    return all(a["metadata"].get(n) == b["metadata"].get(n) for n in names)


@pytest.mark.parametrize("tag", ["Ig", "a_b", "x.y", "sk", ""])
def test_implicit_refuses_a_bad_tag_before_writing(rocke, tmp_path, capsys, tag):
    bundle = _bundle(_DGRAD, tmp_path)
    label = _labels("dgrad_ig_fp16.txt")[0]
    with pytest.raises(SystemExit):
        _implicit(bundle, tmp_path, "dgrad", [label], "--tag", tag)
    assert "--tag" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_implicit_refuses_an_ordinal_base_for_wgrad(rocke, tmp_path, capsys):
    bundle = _bundle(_DGRAD, tmp_path)
    label = _labels("dgrad_ig_fp16.txt")[0]
    with pytest.raises(SystemExit):
        _implicit(bundle, tmp_path, "wgrad", [label], "--ordinal-base", "5")
    assert "--ordinal-base" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()
