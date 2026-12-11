# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Tests for tools/enumerate_bn_aot_instances.py (no compile, no GPU)."""

import json
import os
import sys
from pathlib import Path

import pytest

pytest.importorskip("numpy", reason="the rocKE builders need numpy")

_TOOLS = Path(__file__).resolve().parent.parent / "tools"
sys.path.insert(0, str(_TOOLS))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import enumerate_bn_aot_instances as tool  # noqa: E402
import make_bn_aot_config as _cfg  # noqa: E402
import launch_surface  # noqa: E402

_REPO = launch_surface.find_repo_root(_TOOLS)
_ROCKE = _REPO / "dnn-providers" / "hip-kernel-provider" / "rocke"
_CONFIGS = Path(__file__).resolve().parent.parent / "configs"
_COUNTS = {"infer": 61, "fwd_train": 372, "bwd": 489}


@pytest.fixture(scope="module", autouse=True)
def _rocke_on_path():
    """Bind rocKE for this module only (and the flavor its lists are named for)."""
    before = list(sys.path)
    old = os.environ.get("ROCKE_LLVM_FLAVOR")
    tool._bind_rocke(_ROCKE)
    os.environ["ROCKE_LLVM_FLAVOR"] = "llvm22"
    yield
    sys.path[:] = before
    if old is None:
        os.environ.pop("ROCKE_LLVM_FLAVOR", None)
    else:
        os.environ["ROCKE_LLVM_FLAVOR"] = old


@pytest.fixture(scope="module", params=tool.OPS)
def op(request):
    return request.param


@pytest.fixture(scope="module")
def catalog(op):
    return tool.read_rocke_catalog(op, "gfx950")


@pytest.fixture(scope="module")
def specs(op, catalog):
    specs, problems = tool.split_records("gfx950", op, catalog)
    assert not problems
    return specs


def test_the_catalog_is_rockes_registered_list(op, catalog):
    assert len(catalog) == _COUNTS[op]
    keys = [(r["dtype"], r["label"]) for r in catalog]
    assert keys == sorted(keys)


def test_every_primary_lists_its_helpers(specs):
    assert tool.missing_helpers(specs) == []


@pytest.mark.allow_skip(reason="the inference engine launches no helper kernels")
def test_a_missing_helper_is_named(op, specs):
    helpers = [s for s in specs if s.helper]
    if not helpers:
        pytest.skip("no helper kernels in this engine")
    kept = [s for s in specs if s.instance_id != helpers[0].instance_id]
    assert helpers[0].label in tool.missing_helpers(kept)


def test_an_unsupported_record_is_reported(op, catalog):
    bad = dict(catalog[0], block_size=catalog[0].get("block_size", 0) + 1)
    _, problems = tool.split_records("gfx950", op, [bad])
    assert len(problems) == 1 and problems[0][0] == bad["label"]
    _, problems = tool.split_records("gfx950", op, [dict(catalog[0], label="other")])
    assert len(problems) == 1 and "record names" in problems[0][1]


def test_the_committed_lists_are_what_the_tool_writes(op, specs, tmp_path):
    header = tool.catalog_header("gfx950", op)
    for dtype in tool.DTYPES:
        path = _CONFIGS / tool.INSTANCE_LIST.format(arch="gfx950", op=op, dtype=dtype)
        doc = tool.instance_document("gfx950", op, dtype, specs, header)
        out = tmp_path / path.name
        tool.write_instances(out, doc)
        assert path.read_text(encoding="utf-8") == out.read_text(
            encoding="utf-8"
        ), path.name
        committed = json.loads(path.read_text())
        assert (
            committed["engine"]
            == {
                "infer": "hipkernel:Gfx950BatchnormInferAot",
                "fwd_train": "hipkernel:Gfx950BatchnormFwdTrainAot",
                "bwd": "hipkernel:Gfx950BatchnormBwdAot",
            }[op]
        )
        assert (committed["arch"], committed["op"], committed["dtype"]) == (
            "gfx950",
            op,
            dtype,
        )
        assert committed["abi_version"] == header["abi_version"]
        assert committed["llvm_flavor"] == header["llvm_flavor"] == "llvm22"


def test_the_lists_split_the_catalog_by_dtype(op, specs):
    total = 0
    for dtype in tool.DTYPES:
        path = _CONFIGS / tool.INSTANCE_LIST.format(arch="gfx950", op=op, dtype=dtype)
        records = json.loads(path.read_text())["instances"]
        assert all(r["dtype"] == dtype for r in records)
        # primaries first, then helpers, each by label and geometry rank
        keys = [
            (r.get("helper", 0), r["label"], r.get("geom_rank", 0)) for r in records
        ]
        assert keys == sorted(keys)
        total += len(records)
    # The shipped catalog offers a kernel once per geometry rank.
    assert total == len(_cfg._adapter().batchnorm_aot_catalog(specs))


def test_the_split_nhwc_and_read_once_kernels_are_listed_at_every_geometry_rank(
    op, specs
):
    adapter = _cfg._adapter()
    listed = {}
    for dtype in tool.DTYPES:
        path = _CONFIGS / tool.INSTANCE_LIST.format(arch="gfx950", op=op, dtype=dtype)
        for record in json.loads(path.read_text())["instances"]:
            listed.setdefault(record["label"], []).append(record.get("geom_rank", 0))
    ranked = 0
    for spec in specs:
        want = list(range(adapter.geom_rank_count(spec)))
        assert sorted(listed[spec.label]) == want, spec.label
        ranked += len(want) > 1
    # The engines have plan families (split, NHWC, read-once) to rank, except inference
    # (NHWC only).
    assert ranked > 0
    assert all(
        s.geom_rank == 0
        for s in specs
        if s.helper or s.kernel_family not in ("split", "nhwc", "ro")
    )


def test_check_mode_passes_on_the_committed_lists(capsys):
    assert tool.main(["--rocke-root", str(_ROCKE), "--check"]) == 0


def test_check_mode_reports_a_stale_list(tmp_path, capsys):
    out = tmp_path / "configs"
    out.mkdir()
    assert (
        tool.main(
            ["--rocke-root", str(_ROCKE), "--op", "infer", "--output-dir", str(out)]
        )
        == 0
    )
    stale = out / tool.INSTANCE_LIST.format(arch="gfx950", op="infer", dtype="bf16")
    stale.write_text(stale.read_text().replace("block_size", "blocksize", 1))
    rc = tool.main(
        [
            "--rocke-root",
            str(_ROCKE),
            "--op",
            "infer",
            "--output-dir",
            str(out),
            "--check",
        ]
    )
    assert rc == 1 and "out of date" in capsys.readouterr().err


def test_check_mode_compares_every_operation(tmp_path, capsys):
    out = tmp_path / "configs"
    out.mkdir()
    ops = ["--op", "infer", "--op", "fwd_train"]
    assert tool.main(["--rocke-root", str(_ROCKE), *ops, "--output-dir", str(out)]) == 0
    stale = []
    for op in ("infer", "fwd_train"):
        path = out / tool.INSTANCE_LIST.format(arch="gfx950", op=op, dtype="fp16")
        path.write_text(path.read_text().replace("block_size", "blocksize", 1))
        stale.append(path.name)
    rc = tool.main(
        ["--rocke-root", str(_ROCKE), *ops, "--output-dir", str(out), "--check"]
    )
    err = capsys.readouterr().err
    assert rc == 1
    assert all(name in err for name in stale), err
    assert "unsupported" not in err


def test_check_mode_keeps_a_stale_list_when_a_later_op_has_excludes(
    tmp_path, monkeypatch, capsys
):
    # The later operation's lists are written with the same excludes, so only the earlier
    # operation's list is stale.
    bwd_label = next(r["label"] for r in tool.read_rocke_catalog("bwd", "gfx950"))
    monkeypatch.setattr(
        tool, "read_excludes", lambda p: {bwd_label: "test"} if "bwd" in str(p) else {}
    )
    out = tmp_path / "configs"
    out.mkdir()
    ops = ["--op", "infer", "--op", "bwd"]
    assert tool.main(["--rocke-root", str(_ROCKE), *ops, "--output-dir", str(out)]) == 0
    path = out / tool.INSTANCE_LIST.format(arch="gfx950", op="infer", dtype="fp16")
    path.write_text(path.read_text().replace("block_size", "blocksize", 1))
    rc = tool.main(
        ["--rocke-root", str(_ROCKE), *ops, "--output-dir", str(out), "--check"]
    )
    err = capsys.readouterr().err
    assert rc == 1, err
    assert path.name in err


def test_a_failing_operation_leaves_every_list_unwritten(tmp_path, monkeypatch, capsys):
    out = tmp_path / "configs"
    out.mkdir()
    real = tool.split_records

    def split(arch, op, records):
        specs, problems = real(arch, op, records)
        if op == "fwd_train":
            problems = [*problems, ("injected", "a record the adapter refuses")]
        return specs, problems

    monkeypatch.setattr(tool, "split_records", split)
    rc = tool.main(
        [
            "--rocke-root",
            str(_ROCKE),
            "--op",
            "infer",
            "--op",
            "fwd_train",
            "--output-dir",
            str(out),
        ]
    )
    assert rc == 1 and "nothing written" in capsys.readouterr().err
    assert list(out.iterdir()) == []


def test_excludes_drop_an_instance_and_stale_ones_fail(tmp_path, catalog, capsys):
    op = "infer"
    primary = next(
        r for r in tool.read_rocke_catalog(op, "gfx950") if not r.get("helper")
    )
    excludes = tmp_path / "ex.json"
    excludes.write_text(
        json.dumps([{"label": primary["label"], "reason": "known bug"}])
    )
    out = tmp_path / "configs"
    rc = tool.main(
        [
            "--rocke-root",
            str(_ROCKE),
            "--op",
            op,
            "--excludes",
            str(excludes),
            "--output-dir",
            str(out),
        ]
    )
    assert rc == 0
    labels = {
        r["label"]
        for dtype in tool.DTYPES
        for r in json.loads(
            (
                out / tool.INSTANCE_LIST.format(arch="gfx950", op=op, dtype=dtype)
            ).read_text()
        )["instances"]
    }
    assert primary["label"] not in labels
    assert "excluded" in capsys.readouterr().err
    excludes.write_text(json.dumps([{"label": "no_such_kernel", "reason": "x"}]))
    rc = tool.main(
        [
            "--rocke-root",
            str(_ROCKE),
            "--op",
            op,
            "--excludes",
            str(excludes),
            "--output-dir",
            str(out),
        ]
    )
    assert rc == 1 and "not in the infer catalog" in capsys.readouterr().err


def test_the_wrong_llvm_flavor_is_refused(monkeypatch, capsys):
    monkeypatch.setenv("ROCKE_LLVM_FLAVOR", "llvm20")
    assert tool.check_flavor("gfx950", "infer") == 1
    assert "ROCKE_LLVM_FLAVOR=llvm22" in capsys.readouterr().err
    monkeypatch.setenv("ROCKE_LLVM_FLAVOR", "llvm22")
    assert tool.check_flavor("gfx950", "infer") == 0


def test_unknown_arch_is_refused():
    with pytest.raises(SystemExit):
        tool.main(["--rocke-root", str(_ROCKE), "--arch", "gfx1250"])
