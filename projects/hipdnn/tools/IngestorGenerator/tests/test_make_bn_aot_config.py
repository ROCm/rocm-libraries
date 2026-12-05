# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Tests for tools/make_bn_aot_config.py and the shipped batchnorm AOT bundles.

The bundle tests regenerate every engine's bundle from its committed lists and hold the
committed descriptors (``descriptors/rocKE/gfx950_batchnorm_<op>_aot/``) to it; the KDPs are DVC
outputs (``artifacts/``) and their checks are skipped when they are not pulled.
"""

import collections
import json
import os
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

from codegen.config_loader import load_config
from codegen.models import EngineSpec

pytest.importorskip("numpy", reason="the rocKE builders need numpy")

_TOOLS = Path(__file__).resolve().parent.parent / "tools"
sys.path.insert(0, str(_TOOLS))

import enumerate_bn_aot_instances as enumerate_tool  # noqa: E402
import launch_surface  # noqa: E402
import make_bn_aot_config as tool  # noqa: E402

_GENERATOR = Path(__file__).resolve().parent.parent
_REPO = launch_surface.find_repo_root(_TOOLS)
_ROCKE = _REPO / "dnn-providers" / "hip-kernel-provider" / "rocke"
_CONFIGS = _GENERATOR / "configs"
_PROVIDER = (
    _REPO / "dnn-providers/hip-kernel-provider/src/engines/kernel_ingestor_engine"
)
_COUNTS = {"infer": 101, "fwd_train": 335, "bwd": 597}


def slug(op):
    return f"gfx950_batchnorm_{op}_aot"


def shipped_dir(op):
    return _PROVIDER / "descriptors/rocKE" / slug(op)


def instance_lists(op):
    return [
        _CONFIGS
        / enumerate_tool.INSTANCE_LIST.format(arch="gfx950", op=op, dtype=dtype)
        for dtype in tool.DTYPES
    ]


@pytest.fixture(scope="module", autouse=True)
def _rocke_on_path():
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
def specs(op):
    out = []
    for path in instance_lists(op):
        for record in tool.read_instance_file(path)["instances"]:
            spec, reason = tool.instance_spec("gfx950", op, record)
            assert spec is not None, reason
            out.append(spec)
    return sorted(out, key=lambda s: (s.dtype, s.label))


def document(op, kind):
    return json.loads((shipped_dir(op) / f"{slug(op)}.{kind}.json").read_text())


def test_the_engines_are_the_adapters():
    assert tool.arches() == ("gfx950",)
    assert tool.ops() == tool.OPS == ("infer", "fwd_train", "bwd")
    assert [tool.product_engine("gfx950", o) for o in tool.OPS] == [
        "hipkernel:Gfx950BatchnormInferAot",
        "hipkernel:Gfx950BatchnormFwdTrainAot",
        "hipkernel:Gfx950BatchnormBwdAot",
    ]
    for o in tool.OPS:
        assert tool.adapter_builder("gfx950", o) == f"build_gfx950_batchnorm_{o}_aot"
        assert tool.spec_class("gfx950", o).OP == o
    with pytest.raises(ValueError):
        tool.product_engine("gfx1250", "infer")
    with pytest.raises(ValueError):
        tool.adapter_builder("gfx950", "train")


def test_the_catalog_is_the_lists(op, specs):
    assert len(specs) == _COUNTS[op]
    assert len({s.instance_id for s in specs}) == len(specs)
    for s in specs:
        assert s.ARCH == "gfx950" and s.OP == op


def test_knob_tuples_are_unique_per_pack(op, specs):
    """A catalog with two kernels of one knob tuple is ambiguous for the ranking model."""
    knobs = tool.engine_knobs()
    seen = collections.defaultdict(list)
    for s in specs:
        seen[(s.dtype, tuple(getattr(s, k) for k in knobs))].append(s.label)
    assert all(len(v) == 1 for v in seen.values()), [
        v for v in seen.values() if len(v) > 1
    ][:3]


def test_knobs_and_kmd(op):
    kmd = tool.kmd_fields()
    names = [f["name"] for f in kmd]
    assert names == list(tool.spec_order())
    assert set(tool.engine_knobs()) <= set(names)
    assert "instance_id" not in tool.engine_knobs()
    assert "dtype" not in tool.engine_knobs() and "wave_size" not in tool.engine_knobs()
    assert {f["name"] for f in kmd if f["type"] == "string"} == set(tool._STRING_FIELDS)


def test_config_has_one_pack_per_dtype_and_one_variant(op, specs):
    config = tool.build_config(specs)
    assert [p["name"] for p in config["packs"]] == sorted(tool.DTYPES)
    for pack in config["packs"]:
        (variant,) = pack["variants"]
        assert variant["name"] == f"gfx950_batchnorm_{op}_aot_{{dtype}}_{{instance_id}}"
        assert variant["metadata"] == list(tool.spec_order())
        assert pack["kernel_defaults"] == {
            "kind": "rocke",
            "source": tool.ADAPTER_SOURCE,
            "builder": f"build_gfx950_batchnorm_{op}_aot",
        }
    assert config["engine"]["name"] == tool.product_engine("gfx950", op)
    assert "native_symbols_from" not in config["engine"]
    assert config["workspace_policy"] == "derived"
    assert sum(len(p["variants"][0]["shapes"]) for p in config["packs"]) == len(specs)


def test_a_borrowing_engine_names_the_product_namespace(op, specs, tmp_path):
    product = tool.product_engine("gfx950", op)
    other = tool.build_config(specs[:3], f"{product}Seed")
    namespace = tool.product_native_namespace("gfx950", op)
    assert other["engine"]["native_symbols_from"] == namespace
    path = tmp_path / "bn.yaml"
    path.write_text(tool.dump_config(tool.build_config(specs[:3])))
    assert load_config(path).native_symbol_namespace == namespace
    assert namespace == EngineSpec(name=product).own_native_symbol_namespace
    assert tool.kernel_uuid(
        specs[0].instance_id, "hipkernel:X", "gfx950", op
    ) != tool.kernel_uuid(specs[0].instance_id, arch="gfx950", op=op)


def test_a_config_mixing_engines_is_refused(op, specs):
    from builders.common import batchnorm as adapter

    other = adapter.registered_batchnorm_aot_specs(
        "bwd" if op != "bwd" else "infer", "gfx950"
    )
    with pytest.raises(ValueError, match="one engine's catalog"):
        tool.build_config(list(specs[:1]) + list(other[:1]))


def test_generated_config_expands_to_one_kernel_per_instance(op, specs, tmp_path):
    path = tmp_path / "bn.yaml"
    path.write_text(tool.dump_config(tool.build_config(specs)))
    config = load_config(path)
    assert config.engine.name == tool.product_engine("gfx950", op)
    assert config.is_multi_pack and not config.has_operation_matchers
    assert sum(len(pack.kernels) for pack in config.packs) == len(specs)


def _generate(op, specs, out):
    config = out.parent / f"{op}.yaml"
    config.write_text(tool.dump_config(tool.build_config(specs)))
    result = subprocess.run(
        [
            sys.executable,
            str(_GENERATOR / "generate.py"),
            "--config",
            str(config),
            "--output-dir",
            str(out),
            "--new-ids",
            "--force",
        ],
        capture_output=True,
        text=True,
        env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return out / "descriptors/rocKE" / slug(op)


def test_the_generated_bundle_is_stabilized_to_instance_derived_ids(
    op, specs, tmp_path
):
    bundle = _generate(op, specs, tmp_path / "out")
    kdps = sorted(bundle.glob("*.kdp.json"))
    assert [k.name for k in kdps] == [
        f"{slug(op)}_{d}.kdp.json" for d in sorted(tool.DTYPES)
    ]
    for kdp in kdps:
        assert tool.stabilize_ids(kdp, arch="gfx950", op=op) > 0
    by_id = {s.instance_id: s for s in specs}
    seen = 0
    for kdp in kdps:
        doc = json.loads(kdp.read_text())
        shard = kdp.name[: -len(".kdp.json")][len(slug(op)) + 1 :]
        assert doc["name"] == f"hipkernel:{slug(op)}_{shard}"
        for kernel in doc["kernelDescriptors"]:
            spec = by_id[kernel["metadata"]["instance_id"]]
            expected = {name: getattr(spec, name) for name in tool.spec_order()}
            assert kernel["kernel_source"]["spec"] == expected
            assert kernel["metadata"] == expected
            assert (
                kernel["kernel_source"]["builder"] == f"build_gfx950_batchnorm_{op}_aot"
            )
            assert kernel["id"] == str(
                uuid.uuid5(tool.INSTANCE_UUID_NAMESPACE, spec.instance_id)
            )
            assert kernel["name"] == f"{slug(op)}_{spec.dtype}_{spec.instance_id}"
            assert shard == spec.dtype
            seen += 1
    assert seen == len(specs)


def test_the_committed_bundle_names_its_own_native_symbols(op):
    ued, udd, uhd, kmd = (document(op, k) for k in ("ued", "udd", "uhd", "kmd"))
    umd = json.loads(
        (shipped_dir(op) / "kernel_dtype_matches_graph.umd.json").read_text()
    )
    symbol = f"hipkernel.{slug(op)}"
    assert ued["name"] == tool.product_engine("gfx950", op)
    assert ued["graph_match"] == {"native": f"{symbol}.graph_match"}
    assert udd["dispatch_symbol"] == f"{symbol}.dispatch"
    assert uhd["native"] == {"symbol": f"{symbol}.score"}
    assert umd["match_symbol"] == f"{symbol}.kernel_match"
    assert ued["metadata"] == kmd["id"]
    assert ued["knobs"] == list(tool.engine_knobs())
    assert [f["name"] for f in kmd["fields"]] == [f["name"] for f in tool.kmd_fields()]


#: DVC folders each engine's bundle ships: the KDPs, and the trained ranker where one is bound.
DVC_FOLDERS = {
    "infer": ("artifacts",),
    "fwd_train": ("artifacts", "heuristics"),
    "bwd": ("artifacts",),
}


def test_the_committed_bundle_has_the_dvc_layout(op):
    folder = shipped_dir(op)
    dvc = DVC_FOLDERS[op]
    names = sorted(p.name for p in folder.iterdir() if p.name not in dvc)
    assert names == sorted(
        [f"{slug(op)}.{kind}.json" for kind in ("kmd", "udd", "ued", "uhd")]
        + ["kernel_dtype_matches_graph.umd.json", ".gitignore"]
        + [f"{name}.dvc" for name in dvc]
    )
    assert sorted((folder / ".gitignore").read_text().split()) == sorted(
        f"/{name}" for name in dvc
    )
    for name in dvc:
        pointer = (folder / f"{name}.dvc").read_text()
        assert f"path: {name}" in pointer and "remote: ingestor" in pointer
    assert "nfiles: 3" in (folder / "artifacts.dvc").read_text()


def test_the_committed_kdps_are_the_regenerated_ones(op, specs, tmp_path):
    artifacts = shipped_dir(op) / "artifacts"
    if not artifacts.is_dir():
        pytest.skip(f"DVC output not pulled, run `dvc pull` for {artifacts}.dvc")
    bundle = _generate(op, specs, tmp_path / "out")
    for kdp in bundle.glob("*.kdp.json"):
        tool.stabilize_ids(kdp, arch="gfx950", op=op)
    committed = {
        json.loads(p.read_text())["name"]: json.loads(p.read_text())
        for p in artifacts.glob("*.kdp.json")
    }
    assert len(committed) == 3
    for kdp in bundle.glob("*.kdp.json"):
        fresh = json.loads(kdp.read_text())
        old = committed[fresh["name"]]
        assert {
            k["id"]: (k["name"], k["kernel_source"], k["metadata"])
            for k in fresh["kernelDescriptors"]
        } == {
            k["id"]: (k["name"], k["kernel_source"], k["metadata"])
            for k in old["kernelDescriptors"]
        }
        assert old["engine"] == document(op, "ued")["id"]
        assert old["dispatch"] == document(op, "udd")["id"]
        matcher = json.loads(
            (shipped_dir(op) / "kernel_dtype_matches_graph.umd.json").read_text()
        )
        assert old["matchers"] == [matcher["id"]]


def test_unsupported_records_are_rejected_with_their_reason(op):
    path = instance_lists(op)[0]
    doc = tool.read_instance_file(path)
    bad = dict(doc["instances"][0], vec=3)
    spec, reason = tool.instance_spec("gfx950", op, bad)
    assert spec is None and reason
    spec, reason = tool.instance_spec("gfx950", op, {"label": "x"})
    assert spec is None and "KeyError" in reason


def test_main_writes_the_config_and_stabilizes(op, tmp_path, capsys):
    out = tmp_path / "bn.yaml"
    rc = tool.main(
        [
            "--rocke-root",
            str(_ROCKE),
            "--op",
            op,
            "--instances",
            *map(str, instance_lists(op)),
            "--output",
            str(out),
        ]
    )
    assert rc == 0 and out.read_text().startswith(
        "# Generated by tools/make_bn_aot_config.py"
    )
    assert f"{_COUNTS[op]} instance(s)" in capsys.readouterr().out
    wrong = instance_lists("bwd" if op != "bwd" else "infer")
    with pytest.raises(SystemExit):
        tool.main(
            [
                "--rocke-root",
                str(_ROCKE),
                "--op",
                op,
                "--instances",
                str(wrong[0]),
                "--output",
                str(out),
            ]
        )
