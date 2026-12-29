# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The gfx950 conv label packs are what their tools write from the committed lists.

``fixtures/conv_label_packs/runs.json`` records, per tool run, the tool, the bundle, the
arguments, the label lists beside it and the packs the run writes:
``make_conv_flex_kdp.py`` (``*_nchw_flex*`` / ``*_nhwc_flex*``),
``make_conv_direct_label_kdp.py`` (``*_label*``), ``make_conv_implicit_label_kdp.py``
(``*_ig*``) and ``make_conv_direct_kdp.py`` (``*_fx*``). Each run is replayed on a
temporary copy of its bundle, and every pack it writes must equal the shipped pack byte
for byte (the bundle's ``artifacts/``, DVC content); it may write no other pack.

A rerun keeps the ordinals and the order of the instances the packs already hold, so
the copy's own packs drive that; the test also checks that a rerun from no pack at all
(``--renumber``) gives the same instances. Skipped when numpy (the rocKE builders) is
missing, or when the bundle's DVC outputs are not pulled (the tools refuse such a
bundle: ``dvc pull -r ingestor``)."""

import json
import shutil
import sys
from pathlib import Path

import pytest

pytest.importorskip("numpy", reason="the rocKE builders need numpy")

_TOOLS = Path(__file__).resolve().parent.parent / "tools"
sys.path.insert(0, str(_TOOLS))

import conv_label_kdp_common as common  # noqa: E402
import launch_surface  # noqa: E402
import make_conv_direct_kdp  # noqa: E402
import make_conv_direct_label_kdp  # noqa: E402
import make_conv_flex_kdp  # noqa: E402
import make_conv_implicit_label_kdp  # noqa: E402

_REPO = launch_surface.find_repo_root(_TOOLS)
_DESCRIPTORS = (
    _REPO
    / "dnn-providers/hip-kernel-provider/src/engines/kernel_ingestor_engine"
    / "descriptors/rocKE"
)
_FIXTURES = Path(__file__).resolve().parent / "fixtures" / "conv_label_packs"
_TOOL_MAINS = {
    "make_conv_flex_kdp.py": make_conv_flex_kdp.main,
    "make_conv_direct_label_kdp.py": make_conv_direct_label_kdp.main,
    "make_conv_implicit_label_kdp.py": make_conv_implicit_label_kdp.main,
    "make_conv_direct_kdp.py": make_conv_direct_kdp.main,
}
_RUNS = json.loads((_FIXTURES / "runs.json").read_text())["runs"]


def _run_id(run):
    return f"{run['bundle']}:{run['labels'][0].removesuffix('.txt')}"


def shipped_pack(bundle: str, file_name: str) -> Path:
    path = _DESCRIPTORS / bundle / common.ARTIFACTS / file_name
    assert path.exists(), f"{bundle} ships no {file_name}"
    return path


def _pulled_copy(bundle: str, tmp_path: Path) -> Path:
    source = _DESCRIPTORS / bundle
    try:
        common.check_dvc_outputs(source)
    except SystemExit as exc:
        pytest.skip(str(exc))
    target = tmp_path / bundle
    shutil.copytree(source, target)
    return target


def _argv(run, bundle_dir: Path, extra=()):
    argv = ["--bundle", str(bundle_dir)]
    for arg in run["args"]:
        argv.append(arg.replace("{bundle}", str(bundle_dir)))
    for labels in run["labels"]:
        argv += ["--labels", str(_FIXTURES / labels)]
    for labels in run.get("prep_flip_labels", []):
        argv += ["--prep-flip-labels", str(_FIXTURES / labels)]
    return argv + list(extra)


def _packs(folder: Path) -> dict:
    return {
        p.relative_to(folder): p.read_bytes()
        for p in sorted(folder.rglob("*.kdp.json"))
    }


@pytest.mark.parametrize("run", _RUNS, ids=_run_id)
def test_the_tool_rewrites_its_shipped_packs_byte_identically(run, tmp_path, capsys):
    bundle_dir = _pulled_copy(run["bundle"], tmp_path)
    before = _packs(bundle_dir)
    assert _TOOL_MAINS[run["tool"]](_argv(run, bundle_dir)) in (0, None)
    capsys.readouterr()
    after = _packs(bundle_dir)
    assert sorted(after) == sorted(before), "the run added or removed a pack"
    changed = sorted(str(p) for p in after if after[p] != before[p])
    assert not changed, f"the run changed shipped packs: {changed}"
    for name in run["packs"]:
        written = common.pack_path(bundle_dir, name)
        assert written.read_bytes() == shipped_pack(run["bundle"], name).read_bytes()


@pytest.mark.parametrize("run", _RUNS, ids=_run_id)
def test_the_lists_alone_give_the_shipped_instances(run, tmp_path, capsys):
    """Without the packs' ordinals and order (--renumber, into an empty directory), the
    lists still give exactly the shipped instances, pack by pack."""
    bundle_dir = _pulled_copy(run["bundle"], tmp_path)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    extra = ["--out-dir", str(out_dir), "--renumber"]
    assert _TOOL_MAINS[run["tool"]](_argv(run, bundle_dir, extra)) in (0, None)
    capsys.readouterr()
    assert sorted(p.name for p in out_dir.glob("*.kdp.json")) == sorted(run["packs"])
    for name in run["packs"]:
        fresh = json.loads((out_dir / name).read_text())["kernelDescriptors"]
        shipped = json.loads(shipped_pack(run["bundle"], name).read_text())[
            "kernelDescriptors"
        ]
        assert sorted(d["id"] for d in fresh) == sorted(d["id"] for d in shipped)
        # and the fresh numbering leaves no two instances of a pack on one enrolled tuple
        # (dtype, every UED knob, the baked capabilities)
        ued = json.loads((bundle_dir / f"{run['bundle']}.ued.json").read_text())[
            "knobs"
        ]
        names = ("dtype", *ued, *common.CAPS)
        tuples = [tuple(d["metadata"].get(n) for n in names) for d in fresh]
        assert len(set(tuples)) == len(
            tuples
        ), f"{name}: two instances enroll one tuple"


def test_every_shipped_label_pack_has_a_run():
    """Every flex / label / implicit / fx pack of the gfx950 conv bundles is written by
    a recorded run (a pack nobody can regenerate fails here)."""
    covered = {(run["bundle"], name) for run in _RUNS for name in run["packs"]}
    marks = ("_fx_", "_ig_", "_label_", "_nchw_flex_", "_nhwc_flex_")
    for bundle in ("gfx950_conv_fwd_aot", "gfx950_conv_dgrad_aot"):
        names = {
            p.name
            for folder in (_DESCRIPTORS / bundle, _DESCRIPTORS / bundle / "artifacts")
            for p in folder.glob("*.kdp.json")
            if any(m in p.name for m in marks)
        }
        assert names, bundle
        assert names <= {n for b, n in covered if b == bundle}, names - {
            n for b, n in covered if b == bundle
        }
