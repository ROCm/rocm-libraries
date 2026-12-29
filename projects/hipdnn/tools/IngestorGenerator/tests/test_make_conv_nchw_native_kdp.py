# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Tests for tools/make_conv_nchw_native_kdp.py.

The tool writes the native-NCHW KDP catalogs of a gfx950 conv AOT bundle. The
catalogs themselves are DVC outputs (not in git), so every test regenerates them
from the small label lists under ``fixtures/nchw_native`` into a temporary copy of
the bundle's committed descriptors (KMD, UED, UDDs, UMD), as the tool does for the
real bundles. The last tests cover the arch checks and regenerate the shipped
gfx942 native NCHW packs from their own labels."""

import json
import re
import shutil
import sys
import uuid
from pathlib import Path

import pytest

pytest.importorskip("numpy", reason="the rocKE builders need numpy")

_TOOLS = Path(__file__).resolve().parent.parent / "tools"
sys.path.insert(0, str(_TOOLS))

import conv_aot_common  # noqa: E402
import launch_surface  # noqa: E402
import make_conv_nchw_native_kdp as tool  # noqa: E402
from tests.helpers import native_nchw_packs  # noqa: E402

_REPO = launch_surface.find_repo_root(_TOOLS)
_ROCKE = _REPO / "dnn-providers" / "hip-kernel-provider" / "rocke"
_DESCRIPTORS = (
    _REPO
    / "dnn-providers/hip-kernel-provider/src/engines/kernel_ingestor_engine"
    / "descriptors/rocKE"
)
_FIXTURES = Path(__file__).resolve().parent / "fixtures" / "nchw_native"
_FWD = "gfx950_conv_fwd_aot"
_DGRAD = "gfx950_conv_dgrad_aot"
_SPLIT_UDD = {
    _FWD: f"{_FWD}_split_c.udd.json",
    _DGRAD: f"{_DGRAD}_nchw_split_c.udd.json",
}
_DIRECTION = {_FWD: "fwd", _DGRAD: "dgrad"}

#: Two fwd labels that differ only in ``load_spread`` (not a KMD field), so they share
#: every UED knob; ``_PLAIN_B`` is a third one.
_PLAIN_A = (
    "fwd-direct_nchw_fwd-fp16-2d-f3x3-p1x1-s1x1-d1x1-c0k0-atom=16x16x32-ck=32-lds_pad=16-"
    "load_spread=4-stage_group=4-tile_i=4-tile_j=16-tile_k=32-waves_m=1-waves_n=4-"
    "waves_per_eu=0-whole_halo=true-wave64-gfx950-llvm20"
)
_PLAIN_B = _PLAIN_A.replace("load_spread=4", "load_spread=8")
_SPLIT = (
    "fwd-direct_nchw_fwd-fp16-2d-f3x3-p1x1-s1x1-d1x1-c0k0-atom=16x16x32-ck=32-lds_pad=16-"
    "split_c=2-stage_group=8-tile_i=8-tile_j=16-tile_k=32-waves_m=2-waves_n=2-"
    "waves_per_eu=2-whole_halo=true-wave64-gfx950-llvm20"
)
_DGRAD_FPROP_SPLIT = (
    "dgrad-direct_nchw_dgrad_fprop-fp16-2d-f3x3-p1x1-s1x1-d1x1-c0k0-atom=16x16x32-ck=32-"
    "commit_skew=5-lds_pad=16-split_c=8-stage_group=4-tile_i=8-tile_j=16-tile_k=32-"
    "waves_m=1-waves_n=4-waves_per_eu=2-whole_halo=true-wave64-gfx950-llvm20"
)
_DGRAD_STAGE_1 = (
    "dgrad-direct_nchw_dgrad-fp16-2d-f3x3-p1x1-s1x1-d1x1-c0k0-lds_pad=0-stage_group=1-"
    "wave64-gfx950-llvm20"
)
_DGRAD_STAGE_2 = _DGRAD_STAGE_1.replace("stage_group=1", "stage_group=2")


def mirror(label):
    return label.replace("-fp16-", "-bf16-")


@pytest.fixture
def make_bundle(tmp_path):
    """Copy of an engine's committed descriptors (no catalogs) in a fresh directory."""

    def _make(name=_FWD, root=None):
        bundle = (root or tmp_path) / name
        bundle.mkdir(parents=True)
        for path in (_DESCRIPTORS / name).glob("*.json"):
            shutil.copy(path, bundle / path.name)
        return bundle

    return _make


@pytest.fixture
def bundle(make_bundle):
    return make_bundle()


def write_labels(tmp_path, labels, name="labels.txt"):
    path = tmp_path / name
    path.write_text("\n".join(labels) + "\n")
    return path


def run(bundle, labels, *extra, direction=None, split=True):
    """Run the tool on ``labels`` (a label file, or a list of labels written to one); its exit status."""
    direction = direction or _DIRECTION[bundle.name]
    argv = [
        "--rocke-root",
        str(_ROCKE),
        "--bundle",
        str(bundle),
        "--direction",
        direction,
    ]
    if isinstance(labels, (list, tuple)):
        labels = write_labels(bundle.parent, labels)
    argv += ["--labels", str(labels)]
    if split:
        argv += ["--split-c-udd", str(bundle / _SPLIT_UDD[bundle.name])]
    return tool.main(argv + list(extra))


def catalogs(bundle):
    return {p.name: p.read_bytes() for p in sorted((bundle / "artifacts").iterdir())}


def kdp(bundle, suffix):
    path = bundle / "artifacts" / f"{bundle.name}{suffix}.kdp.json"
    return json.loads(path.read_text())


def instances(bundle, suffix):
    return {
        d["metadata"]["instance_id"]: d
        for d in kdp(bundle, suffix)["kernelDescriptors"]
    }


def all_instance_ids(bundle, dtype):
    out = {}
    for tag in ("", "_split_c"):
        path = bundle / "artifacts" / f"{bundle.name}_nchw_native{tag}_{dtype}.kdp.json"
        if path.exists():
            out.update(instances(bundle, f"_nchw_native{tag}_{dtype}"))
    return out


def label_file_labels(path):
    return tool.read_labels([path])


def test_fixture_label_lists_are_packageable(capsys, make_bundle, tmp_path):
    """Each committed label list packages as a whole: nothing dropped, no mirror needed
    for the fp16 half, and every native family the lists claim to cover is present."""
    families = {}
    for name in (_FWD, _DGRAD):
        bundle = make_bundle(name, tmp_path / name)
        labels = label_file_labels(_FIXTURES / f"{_DIRECTION[name]}_labels.txt")
        assert run(bundle, _FIXTURES / f"{_DIRECTION[name]}_labels.txt") == 0
        data = json.loads(capsys.readouterr().out)
        assert data["dropped"] == {}
        assert data["requested"] == len(labels)
        families[name] = {key.split("/")[0] for key in data["families"]}
        assert data["split_c"] == 1
    assert families[_FWD] == {
        "direct_nchw_fwd",
        "direct_nchw_dw_fwd",
        "direct_nchw_patch_fwd",
    }
    assert families[_DGRAD] == {
        "direct_nchw_dgrad",
        "direct_nchw_dgrad_fprop",
        "direct_nchw_dw_dgrad",
        "direct_nchw_patch_dgrad",
    }
    assert "w_kcyx=true" in (_FIXTURES / "fwd_labels.txt").read_text()
    assert "w_kcyx=true" in (_FIXTURES / "dgrad_labels.txt").read_text()


@pytest.mark.parametrize("name", [_FWD, _DGRAD])
def test_catalog_layout_and_entries(make_bundle, tmp_path, name, capsys):
    bundle = make_bundle(name, tmp_path / "x")
    labels = label_file_labels(_FIXTURES / f"{_DIRECTION[name]}_labels.txt")
    run(bundle, _FIXTURES / f"{_DIRECTION[name]}_labels.txt", "--mirror")
    capsys.readouterr()
    assert sorted(catalogs(bundle)) == sorted(
        f"{name}_nchw_native{tag}_{dt}.kdp.json"
        for tag in ("", "_split_c")
        for dt in ("fp16", "bf16")
    )
    ued = json.loads((bundle / f"{name}.ued.json").read_text())
    udd = json.loads((bundle / f"{name}.udd.json").read_text())
    split_udd = json.loads((bundle / _SPLIT_UDD[name]).read_text())
    umd = json.loads((bundle / "kernel_dtype_matches_graph.umd.json").read_text())
    expected_ids = set(labels) | {mirror(label) for label in labels}
    seen = set()
    tuples = set()
    for dtype in ("fp16", "bf16"):
        for tag, dispatch in (("", udd["id"]), ("_split_c", split_udd["id"])):
            catalog = kdp(bundle, f"_nchw_native{tag}_{dtype}")
            assert catalog["dispatch"] == dispatch
            assert catalog["engine"] == ued["id"]
            assert catalog["matchers"] == [umd["id"]]
            assert catalog["arch"] == ["gfx950"]
            for desc in catalog["kernelDescriptors"]:
                md = desc["metadata"]
                label = md["instance_id"]
                assert label not in seen
                seen.add(label)
                assert md["dtype"] == dtype and f"-{dtype}-" in label
                assert md["layout"] == "NCHW" and md["kernel_family"] == 2
                assert desc["id"] == str(
                    uuid.uuid5(conv_aot_common.INSTANCE_UUID_NAMESPACE, label)
                )
                assert desc["priority"] == 0
                if tag:
                    assert desc["version"] == "1.1"
                    assert sorted(desc["sources"]) == ["conv", "reduce"]
                    assert (
                        desc["sources"]["reduce"]["builder"]
                        == tool.SPLIT_REDUCE_BUILDER
                    )
                else:
                    assert desc["version"] == "1.0"
                    assert desc["kernel_source"]["builder"] == tool.NATIVE_BUILDER
                assert desc["metadata"]["instance_id"] == label
                tuples.add((dtype,) + tuple(md[k] for k in ued["knobs"]))
    assert seen == expected_ids
    # Split-C catalogs hold exactly the labels with split_c > 1.
    split_labels = {
        i
        for dt in ("fp16", "bf16")
        for i in instances(bundle, f"_nchw_native_split_c_{dt}")
    }
    assert (
        split_labels == {label for label in expected_ids if "split_c=" in label}
        and len(split_labels) == 2
    )
    assert len(tuples) == len(expected_ids)  # no two share every knob in a dtype


@pytest.mark.parametrize("name", [_FWD, _DGRAD])
def test_regeneration_round_trip(make_bundle, tmp_path, name, capsys):
    """Regenerating from a catalog's own labels (with and without --ordinals-from)
    gives the same catalogs byte for byte, and so does a second run of the same
    input."""
    first = make_bundle(name, tmp_path / "first")
    source = _FIXTURES / f"{_DIRECTION[name]}_labels.txt"
    run(first, source, "--mirror")
    expected = catalogs(first)
    assert (
        run(make_bundle(name, tmp_path / "again"), source, "--mirror") == 0
    )  # deterministic
    capsys.readouterr()
    again = tmp_path / "again" / name
    assert catalogs(again) == expected
    own = []
    for kdp_name in expected:
        catalog = json.loads(expected[kdp_name])
        own += [d["metadata"]["instance_id"] for d in catalog["kernelDescriptors"]]
    labels = write_labels(tmp_path, own)
    for ordinals in (False, True):
        out = make_bundle(name, tmp_path / f"out{ordinals}")
        extra = [
            arg
            for kdp_name in expected
            if ordinals
            for arg in ("--ordinals-from", str(first / "artifacts" / kdp_name))
        ]
        run(out, labels, *extra)
        assert catalogs(out) == expected, f"ordinals_from={ordinals}"
    capsys.readouterr()


def test_mirror_adds_the_other_dtype_twin_exactly(bundle, capsys):
    labels = [_PLAIN_A, mirror(_PLAIN_B), _SPLIT]
    assert run(bundle, labels, "--mirror") == 0
    data = json.loads(capsys.readouterr().out)
    assert data["requested"] == 3 and data["candidates"] == 6 and data["kept"] == 6
    fp16, bf16 = all_instance_ids(bundle, "fp16"), all_instance_ids(bundle, "bf16")
    assert set(fp16) == {_PLAIN_A, _PLAIN_B, _SPLIT}
    assert set(bf16) == {mirror(label) for label in (_PLAIN_A, _PLAIN_B, _SPLIT)}
    # Without --mirror only what was asked for is written.
    plain = bundle.parent / "plain" / bundle.name
    plain.parent.mkdir()
    shutil.copytree(bundle, plain, ignore=shutil.ignore_patterns("artifacts"))
    run(plain, [_PLAIN_A, mirror(_PLAIN_B)])
    assert set(all_instance_ids(plain, "fp16")) == {_PLAIN_A}
    assert set(all_instance_ids(plain, "bf16")) == {mirror(_PLAIN_B)}


def test_mirror_skips_malformed_labels(bundle, capsys):
    labels = [_PLAIN_A, "not-a-label", "fwd-direct_nchw_fwd-garbage"]
    assert run(bundle, labels, "--mirror", split=False) == 0
    data = json.loads(capsys.readouterr().out)
    assert set(data["dropped"]) == {"not-a-label", "fwd-direct_nchw_fwd-garbage"}
    assert data["kept"] == 2  # the good label and its twin
    assert set(all_instance_ids(bundle, "fp16")) == {_PLAIN_A}
    assert set(all_instance_ids(bundle, "bf16")) == {mirror(_PLAIN_A)}


def test_mirror_drops_an_invalid_twin_with_its_reason(bundle, capsys):
    bad = _PLAIN_A.replace("tile_i=4", "tile_i=5")
    run(bundle, [_PLAIN_A, bad], "--mirror", split=False)
    data = json.loads(capsys.readouterr().out)
    assert set(data["dropped"]) == {bad, mirror(bad)}
    assert all(why for why in data["dropped"].values())


def test_a_label_of_the_other_direction_is_dropped(bundle, capsys):
    run(bundle, [_PLAIN_A, _DGRAD_STAGE_1], split=False)
    data = json.loads(capsys.readouterr().out)
    assert "is not direct_fwd" in data["dropped"][_DGRAD_STAGE_1]
    assert set(all_instance_ids(bundle, "fp16")) == {_PLAIN_A}


def test_ordinals_from_keeps_ordinals_and_new_ones_do_not_collide(
    make_bundle, tmp_path, capsys
):
    only_b = make_bundle(_FWD, tmp_path / "one")
    run(only_b, [_PLAIN_B], split=False)
    # Alone in the engine: the KMD default stays.
    assert instances(only_b, "_nchw_native_fp16")[_PLAIN_B]["metadata"]["block_q"] == 0
    kept = tmp_path / "kept.kdp.json"
    shutil.copy(only_b / "artifacts" / f"{_FWD}_nchw_native_fp16.kdp.json", kept)

    both = make_bundle(_FWD, tmp_path / "two")
    run(both, [_PLAIN_A, _PLAIN_B], "--ordinals-from", str(kept), split=False)
    ords = {
        i: d["metadata"]["block_q"]
        for i, d in instances(both, "_nchw_native_fp16").items()
    }
    assert ords[_PLAIN_B] == 0  # kept
    assert ords[_PLAIN_A] == 1  # past every ordinal in use

    # Without --ordinals-from the order of the labels decides.
    fresh = make_bundle(_FWD, tmp_path / "three")
    run(fresh, [_PLAIN_A, _PLAIN_B], split=False)
    ords = {
        i: d["metadata"]["block_q"]
        for i, d in instances(fresh, "_nchw_native_fp16").items()
    }
    assert ords == {_PLAIN_A: 1, _PLAIN_B: 2}
    capsys.readouterr()


def test_new_ordinals_skip_those_of_the_bundles_other_catalogs(bundle, capsys):
    run(bundle, [_PLAIN_A, _PLAIN_B], split=False)  # ordinals 1 and 2
    third = _PLAIN_A.replace("load_spread=4", "load_spread=2")
    run(bundle, [third], "--tag", "extra", split=False)
    ords = {
        i: d["metadata"]["block_q"]
        for i, d in instances(bundle, "_nchw_native_extra_fp16").items()
    }
    assert ords == {third: 3}
    # The untagged catalog stays in place beside the tagged one.
    assert set(instances(bundle, "_nchw_native_fp16")) == {_PLAIN_A, _PLAIN_B}
    # ... and the untagged one is not touched by a rerun of the tagged one.
    before = catalogs(bundle)
    run(bundle, [third], "--tag", "extra", split=False)
    assert catalogs(bundle) == before
    capsys.readouterr()


def test_knob_collisions_are_separated_per_dtype(make_bundle, tmp_path, capsys):
    bundle = make_bundle(_DGRAD, tmp_path / "d")
    other = tmp_path / "other"
    run(bundle, [_DGRAD_STAGE_1, _DGRAD_STAGE_2], "--mirror", split=False)
    ued = json.loads((bundle / f"{_DGRAD}.ued.json").read_text())
    for dtype in ("fp16", "bf16"):
        entries = all_instance_ids(bundle, dtype)
        assert len(entries) == 2
        keys = {tuple(d["metadata"][k] for k in ued["knobs"]) for d in entries.values()}
        assert len(keys) == 2
        assert {d["metadata"]["block_q"] for d in entries.values()} == {1, 2}
    # Instances that share no knob keep the KMD default.
    alone = make_bundle(_DGRAD, other)
    run(alone, [_DGRAD_STAGE_1], split=False)
    assert all_instance_ids(alone, "fp16")[_DGRAD_STAGE_1]["metadata"]["block_q"] == 0
    capsys.readouterr()


def _foreign_copy(bundle, name="foreign_nhwc.kdp.json"):
    """The untagged native catalog moved into a KDP of another family (a name outside
    the native catalogs, instance ids of its own): the same knob tuples, dispatched by
    the same engine."""
    source = bundle / "artifacts" / f"{bundle.name}_nchw_native_fp16.kdp.json"
    foreign = bundle / "artifacts" / name
    kdp = json.loads(source.read_text())
    for desc in kdp["kernelDescriptors"]:
        desc["metadata"]["instance_id"] = "foreign-" + desc["metadata"]["instance_id"]
    foreign.write_text(json.dumps(kdp))
    source.unlink()
    return foreign


def test_ordinals_avoid_the_knob_tuples_of_every_kdp_of_the_bundle(bundle, capsys):
    run(bundle, [_PLAIN_A], split=False)
    assert instances(bundle, "_nchw_native_fp16")[_PLAIN_A]["metadata"]["block_q"] == 0
    # A KDP that is not a native catalog (here: a copy under another name) holds the
    # tuple at ordinal 0: the new catalog's instance, alone in its own tag, must move.
    _foreign_copy(bundle)
    run(bundle, [_PLAIN_A], "--tag", "extra", split=False)
    moved = instances(bundle, "_nchw_native_extra_fp16")[_PLAIN_A]["metadata"]
    assert moved["block_q"] == 1
    capsys.readouterr()


def test_a_knob_tuple_shared_with_another_kdp_is_refused(bundle, capsys):
    run(bundle, [_PLAIN_A], split=False)
    pin = bundle.parent / "pin.kdp.json"
    shutil.copy(bundle / "artifacts" / f"{bundle.name}_nchw_native_fp16.kdp.json", pin)
    foreign = _foreign_copy(bundle)
    # --ordinals-from pins the instance to the ordinal the foreign KDP already uses.
    with pytest.raises(SystemExit) as refused:
        run(
            bundle,
            [_PLAIN_A],
            "--tag",
            "extra",
            "--ordinals-from",
            str(pin),
            split=False,
        )
    assert "collide with other KDPs" in str(refused.value)
    assert foreign.name in str(refused.value)
    assert not (
        bundle / "artifacts" / f"{bundle.name}_nchw_native_extra_fp16.kdp.json"
    ).exists()
    capsys.readouterr()


def test_split_c_dgrad_through_the_forward_goes_to_the_split_catalog(
    make_bundle, tmp_path, capsys
):
    bundle = make_bundle(_DGRAD, tmp_path / "d")
    run(bundle, [_DGRAD_FPROP_SPLIT, _DGRAD_STAGE_1])
    split = instances(bundle, "_nchw_native_split_c_fp16")
    assert set(split) == {_DGRAD_FPROP_SPLIT}
    assert sorted(split[_DGRAD_FPROP_SPLIT]["sources"]) == ["conv", "reduce"]
    assert set(instances(bundle, "_nchw_native_fp16")) == {_DGRAD_STAGE_1}
    capsys.readouterr()


def test_split_c_instances_need_a_split_c_udd(bundle):
    with pytest.raises(SystemExit) as info:
        run(bundle, [_SPLIT], split=False)
    assert info.value.code == 2


def test_all_rejected_input_exits_nonzero_and_leaves_the_catalogs(
    bundle, tmp_path, capsys
):
    run(bundle, [_PLAIN_A, _SPLIT], "--mirror")
    capsys.readouterr()
    before = catalogs(bundle)
    assert before
    garbage = write_labels(
        tmp_path,
        ["not-a-label", _DGRAD_STAGE_1, _PLAIN_A.replace("tile_i=4", "tile_i=5")],
    )
    for extra in ([], ["--mirror"]):
        with pytest.raises(SystemExit) as info:
            run(bundle, garbage, *extra)
        assert info.value.code != 0
        err = capsys.readouterr().err
        assert "no requested label is a packageable native instance" in err
        assert "dropped not-a-label" in err
        assert (
            f"dropped {_DGRAD_STAGE_1}: direction direct_dgrad is not direct_fwd" in err
        )
        assert "tile_i=5" in err
        assert catalogs(bundle) == before


@pytest.fixture
def recipe(monkeypatch):
    """A one-launch multi-launch recipe ``rcp`` for the forward main kernel."""
    conv_aot_common.bind_rocke(_ROCKE)
    from builders.common import convolution_nchw_native as native

    monkeypatch.setitem(native.RECIPES, "rcp", "direct_nchw_fwd")
    monkeypatch.setitem(tool.RECIPE_LAUNCHES, "rcp", [("conv", "")])
    return "rcp"


def test_a_missing_recipe_udd_fails_before_any_catalog_is_rewritten(
    bundle, tmp_path, recipe, capsys
):
    run(bundle, [_PLAIN_A], "--mirror", split=False)
    capsys.readouterr()
    before = catalogs(bundle)
    labels = [_PLAIN_B, f"{recipe}:{_PLAIN_A}"]
    with pytest.raises(SystemExit) as info:
        run(bundle, labels, split=False)
    assert info.value.code == 2
    assert "--recipe-udd rcp=<udd>" in capsys.readouterr().err
    assert catalogs(bundle) == before
    # With the UDD the recipe pack is written next to the plain one.
    udd = tmp_path / "rcp.udd.json"
    udd.write_text(json.dumps({"id": "rcp-dispatch"}))
    run(bundle, labels, "--recipe-udd", f"rcp={udd}", split=False)
    pack = kdp(bundle, "_nchw_native_rcp_fp16")
    assert pack["dispatch"] == "rcp-dispatch"
    assert [d["metadata"]["instance_id"] for d in pack["kernelDescriptors"]] == [
        f"rcp:{_PLAIN_A}"
    ]
    assert set(instances(bundle, "_nchw_native_fp16")) == {_PLAIN_B}
    capsys.readouterr()


def test_a_rerun_rewrites_its_recipe_packs_in_place(bundle, tmp_path, recipe, capsys):
    """A recipe pack is one of the run's own catalogs: a second run of the same labels
    rewrites it byte for byte (its instances are not "already in another KDP"), keeps
    its ordinals, and a run without the recipe's labels deletes it."""
    udd = tmp_path / "rcp.udd.json"
    udd.write_text(json.dumps({"id": "rcp-dispatch"}))
    labels = [_PLAIN_A, _PLAIN_B, f"{recipe}:{_PLAIN_A}"]
    run(bundle, labels, "--recipe-udd", f"rcp={udd}", split=False)
    before = catalogs(bundle)
    assert f"{bundle.name}_nchw_native_rcp_fp16.kdp.json" in before
    assert run(bundle, labels, "--recipe-udd", f"rcp={udd}", split=False) == 0
    assert catalogs(bundle) == before
    run(bundle, [_PLAIN_A, _PLAIN_B], split=False)
    assert f"{bundle.name}_nchw_native_rcp_fp16.kdp.json" not in catalogs(bundle)
    capsys.readouterr()


def test_a_tag_naming_a_recipe_pack_is_refused(bundle, recipe, capsys):
    """``--tag rcp`` would write the untagged rcp pack's file name."""
    with pytest.raises(SystemExit) as info:
        run(bundle, [_PLAIN_A], "--tag", recipe, split=False)
    assert info.value.code == 2
    assert "multi-launch recipe pack" in capsys.readouterr().err


@pytest.mark.parametrize(
    "name, fixture",
    [
        ("gfx950_conv_wgrad_aot", "wgrad_labels.txt"),
        ("gfx942_conv_wgrad_aot", "gfx942_wgrad_labels.txt"),
    ],
)
def test_the_wgrad_fixture_reruns_in_place(
    make_bundle, tmp_path, name, fixture, capsys
):
    """The shipped wgrad invocation (every recipe pack) re-run on its own output gives
    the same catalogs byte for byte."""
    bundle = make_bundle(name, tmp_path / "w")
    args = ["--wgrad-two-stage", "--ordinal-field", "q_tiles", "--mirror"]
    args += ["--single-udd", str(bundle / f"{name}_nchw_single.udd.json")]
    for pack, udd in (
        ("fold", "fold"),
        ("ts", "ts"),
        ("pwts", "pw_ts"),
        ("pwfts", "pw_ts"),
        ("stemts", "stem_ts"),
    ):
        args += ["--recipe-udd", f"{pack}={bundle / f'{name}_nchw_{udd}.udd.json'}"]
    labels = _FIXTURES / fixture
    assert run(bundle, labels, *args, direction="wgrad", split=False) == 0
    before = catalogs(bundle)
    assert {f"{name}_nchw_native_{p}_fp16.kdp.json" for p in ("ts", "stemts")} <= set(
        before
    )
    assert run(bundle, labels, *args, direction="wgrad", split=False) == 0
    assert catalogs(bundle) == before
    capsys.readouterr()


_WGRAD_DENSE = (
    "wgrad-direct_nchw_wgrad-fp16-2d-f3x3-p1x1-s2x2-d1x1-c0k0-tile_c=32-tile_h=8-"
    "tile_m=32-tile_w=16-waves_c=1-waves_m=1-waves_t=3-wave64-gfx950-llvm24"
)
_WGRAD_STORE = _WGRAD_DENSE.replace("c0k0-", "c0k0-atomic=false-epilogue=lds-")


def test_a_non_atomic_wgrad_label_takes_split_one_only(make_bundle, tmp_path, capsys):
    """The default splits (and --wgrad-two-stage) apply to the atomic labels only: a
    plain-store label is one split-1 single-launch entry (the engine refuses any other
    degree, and its two-stage twin is no valid label)."""
    name = "gfx950_conv_wgrad_aot"
    bundle = make_bundle(name, tmp_path / "w")
    args = ["--ordinal-field", "q_tiles", "--single-udd"]
    args += [str(bundle / f"{name}_nchw_single.udd.json")]
    args += ["--recipe-udd", f"ts={bundle / f'{name}_nchw_ts.udd.json'}"]
    labels = [_WGRAD_DENSE, _WGRAD_STORE]
    assert run(bundle, labels, *args, direction="wgrad", split=False) == 0
    splits = {
        (d["metadata"]["instance_id"], d["metadata"]["split_k"])
        for d in kdp(bundle, "_nchw_native_fp16")["kernelDescriptors"]
    }
    assert splits == {(_WGRAD_DENSE, s) for s in (8, 32, 128)} | {(_WGRAD_STORE, 1)}
    assert (
        run(bundle, labels, "--wgrad-two-stage", *args, direction="wgrad", split=False)
        == 0
    )
    assert {
        (d["metadata"]["instance_id"], d["metadata"]["split_k"])
        for d in kdp(bundle, "_nchw_native_fp16")["kernelDescriptors"]
    } == {(_WGRAD_STORE, 1)}
    capsys.readouterr()


def test_an_invalid_two_stage_twin_is_refused(
    make_bundle, tmp_path, monkeypatch, capsys
):
    """A twin rocKE would refuse stops the run before any catalog is written."""
    name = "gfx950_conv_wgrad_aot"
    bundle = make_bundle(name, tmp_path / "w")
    conv_aot_common.bind_rocke(_ROCKE)
    from builders.common import convolution_nchw_native as native

    real = native.nchw_native_label_reason
    monkeypatch.setattr(
        native,
        "nchw_native_label_reason",
        lambda label, *a: "is refused" if "two_stage" in label else real(label, *a),
    )
    args = ["--wgrad-two-stage", "--ordinal-field", "q_tiles", "--single-udd"]
    args += [str(bundle / f"{name}_nchw_single.udd.json")]
    args += ["--recipe-udd", f"ts={bundle / f'{name}_nchw_ts.udd.json'}"]
    with pytest.raises(SystemExit) as info:
        run(bundle, [_WGRAD_DENSE], *args, direction="wgrad", split=False)
    assert "its two-stage twin is refused" in str(info.value.code)
    assert not (bundle / "artifacts").exists() or not catalogs(bundle)
    capsys.readouterr()


def test_a_bad_ordinal_field_is_refused_before_any_rewrite(bundle, capsys):
    run(bundle, [_PLAIN_A], split=False)
    capsys.readouterr()
    before = catalogs(bundle)
    for field in ("instance_id", "no_such_field"):
        with pytest.raises(SystemExit) as info:
            run(bundle, [_PLAIN_B], "--ordinal-field", field, split=False)
        assert info.value.code == 2
        assert catalogs(bundle) == before
    capsys.readouterr()


@pytest.fixture(scope="module", autouse=True)
def _restore_sys_path():
    """The tool binds rocKE onto sys.path; leave none of it behind for the
    modules that assert what a provider root adds (test_make_conv_aot_config.py)."""
    before = list(sys.path)
    yield
    sys.path[:] = before


def _native_builder():
    tool._common.bind_rocke(tool.DEFAULT_ROCKE_ROOT)
    from builders.common import convolution_nchw_native as native

    return native


def test_the_arch_is_the_bundle_prefix():
    bundle = _DESCRIPTORS / "gfx942_conv_fwd_aot"
    assert tool.target_arch(bundle) == "gfx942"
    assert tool.target_arch(bundle, "gfx942") == "gfx942"
    assert tool.target_arch(_DESCRIPTORS / "gfx950_conv_dgrad_aot") == "gfx950"
    with pytest.raises(ValueError, match="does not match"):
        tool.target_arch(bundle, "gfx950")


def test_the_arch_is_the_bundle_path_not_a_symlink_target(tmp_path, monkeypatch):
    """A bundle reached through a symlink is named by the link, as load_bundle
    names its files, given as an absolute or a relative path."""
    target = tmp_path / "gfx950_conv_fwd_aot"
    target.mkdir()
    link = tmp_path / "gfx942_conv_fwd_aot"
    link.symlink_to(target, target_is_directory=True)
    assert tool.target_arch(link) == "gfx942"
    monkeypatch.chdir(tmp_path)
    assert tool.target_arch(Path("gfx942_conv_fwd_aot")) == "gfx942"


def test_the_cpp_decoders_serve_the_packaged_archs():
    """conv_nchw_native::ARCHES (ConvNchwNativeGeometry.hpp) names the archs of
    the rocKE builder's ARCHES in the same order. rocKE's own copy of this check
    skips where it runs installed, without the provider sources; here they sit
    beside the tool, so a drift fails in the hipDNN superbuilds."""
    native = _native_builder()
    packs = (
        _REPO
        / "dnn-providers/hip-kernel-provider/src/engines/kernel_ingestor_engine/packs"
    )
    targets = dict(
        re.findall(
            r'inline constexpr Target (\w+)\{"(\w+)"',
            (packs / "ConvAotGeometryCommon.hpp").read_text(),
        )
    )
    match = re.search(
        r"std::array<std::string_view,\s*\d+>\s*ARCHES\{([^}]*)\}",
        (packs / "ConvNchwNativeGeometry.hpp").read_text(),
    )
    assert match, "no ARCHES array in ConvNchwNativeGeometry.hpp"
    names = re.findall(r"conv_aot::(\w+)\.arch", match.group(1))
    assert names, match.group(1)
    assert tuple(targets[name] for name in names) == native.ARCHES


def test_an_unsupported_bundle_arch_is_refused():
    """The bundle-derived arch must be one native-NCHW instances are packaged
    for; --arch can only assert it, so it cannot make such a bundle pass."""
    native = _native_builder()
    assert (
        tool.target_arch(_DESCRIPTORS / "gfx942_conv_fwd_aot", None, native.ARCHES)
        == "gfx942"
    )
    bundle = _DESCRIPTORS / "gfx1250_conv_fwd_aot"
    for requested in (None, "gfx1250", "gfx950"):
        with pytest.raises(
            ValueError, match="packaged for gfx950, gfx942, not gfx1250"
        ):
            tool.target_arch(bundle, requested, native.ARCHES)


def test_main_refuses_an_unsupported_bundle_arch(tmp_path):
    bundle = tmp_path / "gfx1250_conv_fwd_aot"
    bundle.mkdir()
    labels = tmp_path / "labels.txt"
    labels.write_text("")
    argv = ["--bundle", str(bundle), "--direction", "fwd", "--labels", str(labels)]
    with pytest.raises(SystemExit) as raised:
        tool.main(argv)
    assert raised.value.code == 2
    assert list(bundle.iterdir()) == []


def test_a_foreign_arch_is_refused_before_anything_is_written(tmp_path):
    bundle = tmp_path / "gfx942_conv_fwd_aot"
    shutil.copytree(_DESCRIPTORS / bundle.name, bundle)
    before = {p.name: p.read_bytes() for p in bundle.iterdir() if p.is_file()}
    labels = tmp_path / "labels.txt"
    labels.write_text("")
    argv = ["--bundle", str(bundle), "--direction", "fwd", "--labels", str(labels)]
    with pytest.raises(SystemExit) as raised:
        tool.main(argv + ["--arch", "gfx950"])
    assert raised.value.code == 2
    assert {p.name: p.read_bytes() for p in bundle.iterdir() if p.is_file()} == before


@pytest.mark.parametrize(
    "slug, direction, split_udd",
    [
        ("gfx942_conv_fwd_aot", "fwd", "gfx942_conv_fwd_aot_split_c.udd.json"),
        (
            "gfx942_conv_dgrad_aot",
            "dgrad",
            "gfx942_conv_dgrad_aot_nchw_split_c.udd.json",
        ),
        ("gfx942_conv_wgrad_aot", "wgrad", None),
    ],
)
def test_the_gfx942_packs_regenerate_from_their_labels(
    tmp_path, slug, direction, split_udd
):
    """The committed packs are what the tool writes for their own labels: gfx942
    labels, stamped and probed for gfx942 (wgrad: at their catalogued splits, through
    the shipped wgrad invocation)."""
    shipped = _DESCRIPTORS / slug
    packs = native_nchw_packs(shipped)
    assert packs
    entries = [
        kernel["metadata"]
        for pack in packs
        for kernel in json.loads(pack.read_text())["kernelDescriptors"]
    ]
    labels = sorted({metadata["instance_id"] for metadata in entries})
    assert labels
    # The committed descriptors only, as the bundle fixture copies them: without the
    # DVC outputs and their pointers, which the tool would require to be pulled.
    bundle = tmp_path / slug
    bundle.mkdir()
    for path in shipped.glob("*.json"):
        shutil.copy(path, bundle / path.name)
    (tmp_path / "labels.txt").write_text("\n".join(labels) + "\n")
    argv = [
        "--bundle",
        str(bundle),
        "--direction",
        direction,
        "--labels",
        str(tmp_path / "labels.txt"),
    ]
    if direction == "wgrad":
        # Each label's catalogued splits (a split of a single-stage label becomes its
        # two-stage twin's: --wgrad-two-stage), keyed by the label without its recipe.
        splits = {}
        for metadata in entries:
            if "split_k" in metadata and metadata["split_k"]:
                label = metadata["instance_id"].split(":")[-1]
                splits.setdefault(label, set()).add(metadata["split_k"])
        (tmp_path / "meta.tsv").write_text(
            "label\tsplits_seen\n"
            + "".join(
                f"{label}\t{ {f'split={s}': 1 for s in sorted(seen)} }\n"
                for label, seen in sorted(splits.items())
            )
        )
        argv += ["--splits", str(tmp_path / "meta.tsv"), "--wgrad-two-stage"]
        argv += ["--ordinal-field", "q_tiles"]
        argv += ["--single-udd", str(shipped / f"{slug}_nchw_single.udd.json")]
        for pack, udd in (
            ("fold", "fold"),
            ("ts", "ts"),
            ("pwts", "pw_ts"),
            ("pwfts", "pw_ts"),
            ("stemts", "stem_ts"),
        ):
            argv += [
                "--recipe-udd",
                f"{pack}={shipped / f'{slug}_nchw_{udd}.udd.json'}",
            ]
    else:
        argv += ["--split-c-udd", str(shipped / split_udd)]
    assert tool.main(argv) == 0
    # The tool writes the catalogs into the bundle's DVC folder (artifacts/).
    written = bundle / "artifacts"
    for pack in packs:
        assert (written / pack.name).read_bytes() == pack.read_bytes(), pack.name
    assert sorted(written.glob(f"{slug}_nchw_native*.kdp.json")) == [
        written / pack.name for pack in packs
    ]


def test_the_builder_packages_a_label_for_its_own_arch_only():
    """A gfx942 native label packages for gfx942; gfx950 refuses it (its label
    names another arch) and an arch without native instances refuses it."""
    native = _native_builder()
    (pack,) = [
        path
        for path in native_nchw_packs(_DESCRIPTORS / "gfx942_conv_fwd_aot")
        if path.name == "gfx942_conv_fwd_aot_nchw_native_fp16.kdp.json"
    ]
    label = json.loads(pack.read_text())["kernelDescriptors"][0]["metadata"][
        "instance_id"
    ]
    spec = native.Gfx950ConvNchwNativeAotSpec(instance_id=label)
    assert native.supports_gfx950_conv_nchw_native_aot(spec, arch="gfx942") == (
        True,
        "ok",
    )
    ok, why = native.supports_gfx950_conv_nchw_native_aot(spec, arch="gfx950")
    assert not ok and "is not 'gfx950'" in why
    ok, why = native.supports_gfx950_conv_nchw_native_aot(spec, arch="gfx1250")
    assert not ok and "packaged for" in why


def test_a_plain_rerun_keeps_the_ordinals_of_the_rewritten_catalogs(bundle, capsys):
    run(bundle, [_PLAIN_A, _PLAIN_B], split=False)  # ordinals 1 and 2
    third = _PLAIN_A.replace("load_spread=4", "load_spread=2")
    run(bundle, [third], "--tag", "extra", split=False)  # ordinal 3
    before = catalogs(bundle)
    # The untagged rerun reads its own catalogs back: the same bytes.
    run(bundle, [_PLAIN_A, _PLAIN_B], split=False)
    assert catalogs(bundle) == before
    # --renumber numbers afresh, past the tagged catalog's ordinal.
    run(bundle, [_PLAIN_A, _PLAIN_B], "--renumber", split=False)
    ords = {
        i: d["metadata"]["block_q"]
        for i, d in instances(bundle, "_nchw_native_fp16").items()
    }
    assert ords == {_PLAIN_A: 4, _PLAIN_B: 5}
    capsys.readouterr()


def test_a_bad_single_udd_fails_before_any_rewrite(bundle, tmp_path, capsys):
    run(bundle, [_PLAIN_A], split=False)
    capsys.readouterr()
    before = catalogs(bundle)
    with pytest.raises(FileNotFoundError):
        run(
            bundle,
            [_PLAIN_B],
            "--single-udd",
            str(tmp_path / "missing.udd.json"),
            split=False,
        )
    assert catalogs(bundle) == before
    # A good one names the single-launch pack's dispatch.
    udd = tmp_path / "single.udd.json"
    udd.write_text(json.dumps({"id": "single-dispatch"}))
    run(bundle, [_PLAIN_B], "--single-udd", str(udd), split=False)
    assert kdp(bundle, "_nchw_native_fp16")["dispatch"] == "single-dispatch"
    capsys.readouterr()


@pytest.mark.parametrize("tag", ["split_c", "../x", "a/b", "Upper", "a-b"])
def test_a_tag_outside_lower_case_letters_and_digits_is_refused(bundle, tag, capsys):
    run(bundle, [_PLAIN_A], split=False)
    capsys.readouterr()
    before = catalogs(bundle)
    with pytest.raises(SystemExit) as info:
        run(bundle, [_PLAIN_B], "--tag", tag, split=False)
    assert info.value.code == 2
    assert "--tag" in capsys.readouterr().err
    assert catalogs(bundle) == before


def test_an_ordinal_field_the_instance_sets_is_refused(bundle, capsys):
    for field in ("split_c", "tile_h", "layout"):
        with pytest.raises(SystemExit) as info:
            run(bundle, [_PLAIN_A], "--ordinal-field", field, split=False)
        assert info.value.code == 2
    capsys.readouterr()


def test_an_instance_already_in_another_kdp_is_refused(bundle, capsys):
    run(bundle, [_PLAIN_A], split=False)
    capsys.readouterr()
    source = bundle / "artifacts" / f"{bundle.name}_nchw_native_fp16.kdp.json"
    shutil.copy(source, bundle / "artifacts" / "copy.kdp.json")
    with pytest.raises(SystemExit) as refused:
        run(bundle, [_PLAIN_A], "--tag", "extra", split=False)
    assert "instances already in other KDPs" in str(refused.value)
    assert "copy.kdp.json" in str(refused.value)


@pytest.mark.parametrize("pulled", [None, 1])
def test_an_unpulled_dvc_output_is_refused(bundle, pulled, capsys):
    (bundle / "artifacts.dvc").write_text(
        "outs:\n- md5: 0.dir\n  size: 1\n  nfiles: 2\n  hash: md5\n  path: artifacts\n"
    )
    if pulled is not None:
        (bundle / "artifacts").mkdir()
        (bundle / "artifacts" / "one.kdp.json").write_text("{}")
    with pytest.raises(SystemExit) as refused:
        run(bundle, [_PLAIN_A], split=False)
    assert "is not pulled" in str(refused.value)
    assert "records 2 files" in str(refused.value)
    assert not (
        bundle / "artifacts" / f"{bundle.name}_nchw_native_fp16.kdp.json"
    ).exists()
    capsys.readouterr()


def test_a_value_unknown_to_the_ranker_is_refused(bundle, capsys):
    model = bundle / "heuristics" / "m" / "heuristic.uhd.json"
    model.parent.mkdir(parents=True)
    model.write_text(json.dumps({"categorical_encoding": {"$kernel.layout": ["NHWC"]}}))
    with pytest.raises(SystemExit) as refused:
        run(bundle, [_PLAIN_A], split=False)
    assert "layout='NCHW' is unknown to the engine's ranker" in str(refused.value)
    capsys.readouterr()


def test_the_report_counts_the_entries(bundle, tmp_path, capsys):
    report = tmp_path / "report.json"
    run(bundle, [_PLAIN_A, _PLAIN_B, _SPLIT], "--report", str(report))
    data = json.loads(report.read_text())
    assert data["entries"] == 3
    assert data["single"] == 2 and data["split_c"] == 1
    assert data["ordinals"] == 2  # A and B share every knob but the ordinal
    capsys.readouterr()


_DPW = (
    "dpw:fwd-direct_nchw_fwd-fp16-2d-f1x1-p0x0-s1x1-d1x1-c0k0-atom=32x32x16-"
    "ck=32-lds_pad=8-stage_group=4-tile_i=1-tile_j=128-tile_k=256-waves_m=4-"
    "waves_n=1-wave64-gfx950-llvm24"
)


def test_a_dpw_label_is_refused_by_the_forward_engine(make_bundle, capsys):
    """dpw: is the dgrad engine's recipe, though its label is a forward one."""
    bundle = make_bundle()
    with pytest.raises(SystemExit):
        run(bundle, [_DPW], direction="fwd", split=False)
    err = capsys.readouterr().err
    assert "engines, not" in err
