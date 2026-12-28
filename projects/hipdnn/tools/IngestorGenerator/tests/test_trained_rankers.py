# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Trained ``sort_kernel_catalog`` rankers: ``engine.trained_catalog_sha256`` and
``engine.trained_codegen`` beside the ``engine.heuristics`` binding, the catalog and codegen
fingerprints, and the gates that a shipped ranker was trained on the shipped catalog and code.

The descriptor loader ties a trained model to its engine's UED/KMD/UMD ids only, so a
catalog edit that keeps them (a kernel added, removed or renamed) leaves the model ranking a
catalog it never saw, with no refusal. ``engine.trained_catalog_sha256.<arch>`` records the
fingerprint of the catalog the models bound under ``engine.heuristics.sort_kernel_catalog.
<arch>`` were trained on, and `TestShippedRankers` fails when the shipped KDP no longer
matches it: retrain (or remove the binding) before shipping the edit.

That fingerprint hashes descriptor fields only: a change to the code a kernel's builder emits
under an unchanged spec does not move it. ``engine.trained_codegen.<arch>`` records the
fingerprint of the LLVM IR the catalog's kernels lowered to (`tools/codegen_fingerprint.py`,
at one LLVM flavor), and `TestShippedRankers` fails when the shipped kernels lower to other IR.
A compiler update that only rebuilds the code objects moves neither fingerprint.
"""

from __future__ import annotations

import copy
import importlib
import json
import sys
from pathlib import Path

import pytest
import yaml

from codegen.config_loader import ConfigError, load_config
from codegen.generator import build_ued, mint_ids

_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(_ROOT / "tools"))

import catalog_fingerprint as catalog_fingerprint_tool  # noqa: E402
from catalog_fingerprint import (  # noqa: E402
    catalog_fingerprint,
    catalog_fingerprints,
    kdp_files_fingerprint,
)
import codegen_fingerprint  # noqa: E402
from tests.helpers import is_native_nchw_pack  # noqa: E402

_REPO = _ROOT.parents[3]
_DESCRIPTORS = (
    _REPO
    / "dnn-providers/hip-kernel-provider/src/engines/kernel_ingestor_engine/descriptors"
)

_TFLOPS_ID = "11111111-2222-4333-8444-555555555555"
_TIME_ID = "66666666-7777-4888-9999-aaaaaaaaaaaa"
_SHA = "ab" * 32


def _write(tmp_path: Path, raw: dict) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return path


@pytest.fixture
def scale_add_raw(config_path) -> dict:
    return yaml.safe_load(config_path("scale_add.yaml").read_text())


def _with_rankers(raw: dict, ids, sha256) -> dict:
    """``engine.heuristics.sort_kernel_catalog`` = ``ids`` and
    ``engine.trained_catalog_sha256`` = ``sha256``; ``None`` leaves a key out."""
    out = copy.deepcopy(raw)
    if ids is not None:
        out["engine"]["heuristics"] = {"sort_kernel_catalog": ids}
    if sha256 is not None:
        out["engine"]["trained_catalog_sha256"] = sha256
    return out


# ---------------------------------------------------------------------------
# config -> UED
# ---------------------------------------------------------------------------


def test_the_ued_binds_trained_rankers_beside_the_native_default(
    scale_add_raw, tmp_path
):
    raw = _with_rankers(
        scale_add_raw, {"gfx950": [_TFLOPS_ID, _TIME_ID]}, {"gfx950": _SHA}
    )
    config = load_config(_write(tmp_path, raw))
    assert config.engine.trained_catalog_sha256 == {"gfx950": _SHA}
    ids = mint_ids(config)
    ued = build_ued(config, ids)
    assert ued["sort_kernel_catalog"] == {
        "default": ids["uhd"],
        "gfx950": [_TFLOPS_ID, _TIME_ID],
    }
    # The default stays first, as uhd_gen promote leaves it.
    assert list(ued["sort_kernel_catalog"])[0] == "default"


def test_no_trained_rankers_leaves_only_the_default(scale_add_config):
    ids = mint_ids(scale_add_config)
    assert build_ued(scale_add_config, ids)["sort_kernel_catalog"] == {
        "default": ids["uhd"]
    }


@pytest.mark.parametrize(
    ("ids", "sha256"),
    [
        (None, {"gfx950": _SHA}),
        ({"gfx950": [_TFLOPS_ID]}, {"gfx942": _SHA}),
        ({"gfx950": [_TFLOPS_ID]}, {"gfx950": _SHA, "gfx942": _SHA}),
        ({"gfx950": [_TFLOPS_ID], "gfx942": [_TIME_ID]}, {"gfx950": _SHA}),
        ({"gfx950": [_TFLOPS_ID]}, {"gfx950": "abc"}),
        ({"gfx950": [_TFLOPS_ID]}, {"gfx950": _SHA.upper()}),
        ({"gfx950": [_TFLOPS_ID]}, {"gfx950": 1}),
        ({"gfx950": [_TFLOPS_ID]}, [_SHA]),
    ],
    ids=[
        "without-a-binding",
        "other-arch",
        "extra-arch",
        "arch-without-sha",
        "short-sha",
        "uppercase-sha",
        "not-a-string",
        "not-a-mapping",
    ],
)
def test_malformed_trained_catalog_sha256_is_refused(
    scale_add_raw, tmp_path, ids, sha256
):
    with pytest.raises(ConfigError, match="trained_catalog_sha256"):
        load_config(_write(tmp_path, _with_rankers(scale_add_raw, ids, sha256)))


def test_a_binding_without_a_fingerprint_gates_nothing(scale_add_raw, tmp_path):
    raw = _with_rankers(scale_add_raw, {"gfx950": [_TFLOPS_ID]}, None)
    assert load_config(_write(tmp_path, raw)).engine.trained_catalog_sha256 == {}


_CODEGEN = {"llvm_flavor": "llvm24", "sha256": _SHA}


def _with_codegen(raw: dict, codegen) -> dict:
    out = copy.deepcopy(raw)
    out["engine"]["trained_codegen"] = codegen
    return out


def test_trained_codegen_is_read_per_bound_arch(scale_add_raw, tmp_path):
    raw = _with_rankers(scale_add_raw, {"gfx950": [_TFLOPS_ID]}, {"gfx950": _SHA})
    config = load_config(_write(tmp_path, _with_codegen(raw, {"gfx950": _CODEGEN})))
    assert config.engine.trained_codegen == {"gfx950": _CODEGEN}


def test_a_binding_without_a_codegen_fingerprint_gates_nothing(scale_add_raw, tmp_path):
    raw = _with_rankers(scale_add_raw, {"gfx950": [_TFLOPS_ID]}, {"gfx950": _SHA})
    assert load_config(_write(tmp_path, raw)).engine.trained_codegen == {}


@pytest.mark.parametrize(
    "codegen",
    [
        {"gfx942": _CODEGEN},
        {"gfx950": _CODEGEN, "gfx942": _CODEGEN},
        {"gfx950": {"sha256": _SHA}},
        {"gfx950": {**_CODEGEN, "extra": 1}},
        {"gfx950": {"llvm_flavor": "24", "sha256": _SHA}},
        {"gfx950": {"llvm_flavor": "llvm24", "sha256": "abc"}},
        {"gfx950": _SHA},
        [_CODEGEN],
    ],
    ids=[
        "other-arch",
        "extra-arch",
        "no-flavor",
        "extra-key",
        "bad-flavor",
        "short-sha",
        "not-a-mapping",
        "list",
    ],
)
def test_malformed_trained_codegen_is_refused(scale_add_raw, tmp_path, codegen):
    raw = _with_rankers(scale_add_raw, {"gfx950": [_TFLOPS_ID]}, {"gfx950": _SHA})
    with pytest.raises(ConfigError, match="trained_codegen"):
        load_config(_write(tmp_path, _with_codegen(raw, codegen)))


def test_trained_rankers_need_the_native_default(scale_add_raw, tmp_path):
    raw = _with_rankers(scale_add_raw, {"gfx950": [_TFLOPS_ID]}, {"gfx950": _SHA})
    raw["engine"]["heuristic"] = "none"
    with pytest.raises(ConfigError, match="heuristic"):
        load_config(_write(tmp_path, raw))


# ---------------------------------------------------------------------------
# catalog fingerprint
# ---------------------------------------------------------------------------


def _kdp(*kernels) -> dict:
    return {"id": "kdp-id", "kernelDescriptors": list(kernels)}


def _kernel(
    name,
    *,
    kid="k-id",
    tile=64,
    spec_tile=64,
    kind="rocke",
    target=None,
    arch=None,
    priority=None,
) -> dict:
    source = {"kind": kind, "spec": {"tile_size": spec_tile}}
    if target is not None:
        source["target"] = target
    entry = {
        "id": kid,
        "name": name,
        "metadata": {"tile_size": tile},
        "kernel_source": source,
    }
    if arch is not None:
        entry["arch"] = arch
    if priority is not None:
        entry["priority"] = priority
    return entry


def test_the_fingerprint_ignores_ids_and_kernel_order():
    a, b = _kernel("a", kid="1"), _kernel("b", kid="2")
    renumbered = _kernel("a", kid="9"), _kernel("b", kid="8")
    assert catalog_fingerprint(_kdp(a, b)) == catalog_fingerprint(
        _kdp(*reversed(renumbered))
    )


@pytest.mark.parametrize(
    "edited",
    [
        _kdp(_kernel("a"), _kernel("b"), _kernel("c")),  # added
        _kdp(_kernel("a")),  # removed
        _kdp(_kernel("a"), _kernel("b2")),  # renamed
        _kdp(_kernel("a"), _kernel("b", tile=32)),  # metadata
        _kdp(_kernel("a"), _kernel("b", spec_tile=32)),  # spec
        _kdp(_kernel("a"), _kernel("b", kind="cktile")),  # builder
        _kdp(_kernel("a"), _kernel("b", target="gfx942")),  # target
        _kdp(_kernel("a"), _kernel("b", arch=["gfx950"])),  # arch
        _kdp(_kernel("a"), _kernel("b", priority=1)),  # priority
    ],
    ids=[
        "added",
        "removed",
        "renamed",
        "metadata",
        "spec",
        "builder",
        "target",
        "arch",
        "priority",
    ],
)
def test_the_fingerprint_changes_with_the_catalog(edited):
    """Every edit ``catalog_diff``'s regeneration gate (g3) catches must also move the
    fingerprint: a builder (kernel_source kind), target, arch or priority edit that the
    gate flags as a different catalog must not leave a trained ranker's fingerprint
    unchanged (it would then rank a catalog it was never trained on, undetected)."""
    assert catalog_fingerprint(edited) != catalog_fingerprint(
        _kdp(_kernel("a"), _kernel("b"))
    )


def test_the_fingerprint_covers_multi_launch_specs():
    def launches(reduce_tile):
        return {
            "id": "k",
            "name": "m",
            "metadata": {},
            "sources": {
                "segment": {"spec": {"t": 1}},
                "reduce": {"spec": {"t": reduce_tile}},
            },
        }

    assert catalog_fingerprint(_kdp(launches(1))) != catalog_fingerprint(
        _kdp(launches(2))
    )


def _write_kdp(path: Path, *kernels) -> Path:
    path.write_text(json.dumps(_kdp(*kernels)))
    return path


def _cli_fingerprint(capsys, *paths) -> str:
    assert catalog_fingerprint_tool.main([str(p) for p in paths]) == 0
    return capsys.readouterr().out.strip()


def test_the_cli_fingerprints_one_kdp_as_the_function_does(tmp_path, capsys):
    kdp = _write_kdp(tmp_path / "a.kdp.json", _kernel("a"), _kernel("b"))
    assert _cli_fingerprint(capsys, kdp) == catalog_fingerprint(
        _kdp(_kernel("a"), _kernel("b"))
    )


def test_the_cli_fingerprints_shards_as_their_kernels_together(tmp_path, capsys):
    """A catalog sharded over several KDPs hashes as one KDP of all their kernels,
    in any shard order."""
    a = _write_kdp(tmp_path / "a.kdp.json", _kernel("a"))
    b = _write_kdp(tmp_path / "b.kdp.json", _kernel("b"), _kernel("c"))
    whole = catalog_fingerprint(_kdp(_kernel("a"), _kernel("b"), _kernel("c")))
    assert _cli_fingerprint(capsys, a, b) == whole
    assert _cli_fingerprint(capsys, b, a) == whole
    assert _cli_fingerprint(capsys, a) != whole


def test_a_kdp_named_twice_counts_once(tmp_path, capsys, monkeypatch):
    """The same file passed twice, directly or through another spelling of its path
    (overlapping globs), is still the catalog's fingerprint."""
    a = _write_kdp(tmp_path / "a.kdp.json", _kernel("a"))
    b = _write_kdp(tmp_path / "b.kdp.json", _kernel("b"))
    (tmp_path / "sub").mkdir()
    whole = _cli_fingerprint(capsys, a, b)
    assert _cli_fingerprint(capsys, a, a, b) == whole
    # Spellings only resolve() equates: Path keeps ".." and a relative path as written.
    assert (
        _cli_fingerprint(capsys, a, tmp_path / "sub" / ".." / "a.kdp.json", b) == whole
    )
    monkeypatch.chdir(tmp_path)
    assert _cli_fingerprint(capsys, a, Path("a.kdp.json"), b) == whole
    assert kdp_files_fingerprint([b, a, b]) == whole


def test_a_slot_fingerprint_spans_its_packs_and_ignores_the_split():
    """A slot ranker is trained on every pack serving its slot: one KDP fingerprints as
    before, and moving a kernel between the slot's KDPs leaves the hash unchanged."""

    def kernel(name, tile):
        return {
            "name": name,
            "kernel_source": {"kind": "rocke", "spec": {"t": tile}},
            "metadata": {"tile": tile},
        }

    a, b, c = kernel("a", 1), kernel("b", 2), kernel("c", 3)
    one = {"kernelDescriptors": [a, b, c]}
    assert catalog_fingerprints([one]) == catalog_fingerprint(one)
    split = [{"kernelDescriptors": [a]}, {"kernelDescriptors": [c, b]}]
    assert catalog_fingerprints(split) == catalog_fingerprint(one)
    assert catalog_fingerprints(split[:1]) != catalog_fingerprint(one)


# ---------------------------------------------------------------------------
# codegen fingerprint
# ---------------------------------------------------------------------------


@pytest.fixture
def stub_lowering(monkeypatch):
    """Lower a kernel_source to text naming its spec's tile and the flavor, so the
    fingerprint's own rules are checked without importing rocKE."""
    ir = {}

    def lower(source, arch, flavor):
        return (
            ir.get(source["spec"]["tile_size"], f"{arch}/{flavor}/{source['spec']}"),
        )

    monkeypatch.setattr(codegen_fingerprint, "kernel_irs", lower)
    return ir


def test_the_codegen_fingerprint_ignores_kernel_order(stub_lowering):
    a, b = _kernel("a", spec_tile=32), _kernel("b", spec_tile=64)
    assert codegen_fingerprint.codegen_fingerprint(
        _kdp(a, b), "gfx942", "llvm24"
    ) == codegen_fingerprint.codegen_fingerprint(_kdp(b, a), "gfx942", "llvm24")


def test_the_codegen_fingerprint_moves_with_the_ir_and_the_flavor(stub_lowering):
    kdp = _kdp(_kernel("a", spec_tile=32), _kernel("b", spec_tile=64))
    base = codegen_fingerprint.codegen_fingerprint(kdp, "gfx942", "llvm24")
    assert codegen_fingerprint.codegen_fingerprint(kdp, "gfx942", "llvm23") != base
    # The same specs, one kernel emitting other code: the catalog fingerprint stays.
    stub_lowering[64] = "changed IR"
    assert codegen_fingerprint.codegen_fingerprint(kdp, "gfx942", "llvm24") != base
    assert catalog_fingerprint(kdp) == catalog_fingerprint(
        _kdp(_kernel("a", spec_tile=32), _kernel("b", spec_tile=64))
    )


def test_a_modules_digest_moves_with_any_kernel_and_the_link_order():
    digest = codegen_fingerprint._kernel_digest
    assert digest(("p", "m")) != digest(("p", "m2"))
    assert digest(("p", "m")) != digest(("m", "p"))
    assert digest(("p",)) == codegen_fingerprint._sha256("p")


def test_the_codegen_fingerprint_builds_through_the_packer(monkeypatch):
    """The tool builds each kernel with the packer's `build_rocke_kernel`, so a variant
    the packer refuses fails the fingerprint instead of being hashed anyway."""
    codegen_fingerprint._import_paths()
    rocke_compile = pytest.importorskip("hkp_pack.rocke_compile")
    calls = []

    def refuse(source, builder, spec, arch, target):
        calls.append((source, builder, spec, arch, target))
        raise rocke_compile.HkpPackError("refused by the packer")

    monkeypatch.setattr(rocke_compile, "build_rocke_kernel", refuse)
    source = dict(
        _kernel("a", spec_tile=32)["kernel_source"],
        source="kernels/gfx942/attention_tiled_2d.py",
        builder="build_unified_attention_2d_tiled",
    )
    with pytest.raises(rocke_compile.HkpPackError, match="refused by the packer"):
        codegen_fingerprint.kernel_irs(source, "gfx942", "llvm24")
    assert calls == [
        (source["source"], source["builder"], source["spec"], "gfx942", "native")
    ]


# ---------------------------------------------------------------------------
# the shipped rankers: trained on the shipped catalog, bound as configured
# ---------------------------------------------------------------------------


def _binds_a_ranker(path: Path) -> bool:
    """Whether the config binds a trained ``sort_kernel_catalog`` model for any arch.
    Selecting on the binding, not on ``trained_catalog_sha256``, keeps a binding
    that never recorded its catalog from skipping the gate."""
    engine = yaml.safe_load(path.read_text()).get("engine") or {}
    return bool((engine.get("heuristics") or {}).get("sort_kernel_catalog"))


_SELECTIONS = [
    p
    for p in sorted((_ROOT / "configs").glob("*.yaml"))
    if not p.name.endswith(".engine.yaml") and _binds_a_ranker(p)
]


@pytest.mark.parametrize("selection_path", _SELECTIONS, ids=lambda p: p.name)
class TestShippedRankers:
    @pytest.fixture
    def config(self, selection_path):
        return load_config(selection_path)

    @pytest.fixture
    def bundle(self, config) -> Path:
        return _DESCRIPTORS / config.authored_subpath

    def test_every_bound_arch_records_its_trained_catalog(self, config):
        """A ranker bound with no recorded catalog cannot be checked against the
        shipped one, so the binding alone requires the fingerprint."""
        bound = config.engine.heuristics["sort_kernel_catalog"]
        recorded = config.engine.trained_catalog_sha256 or {}
        missing = sorted(set(bound) - set(recorded))
        assert not missing, (
            f"{config.engine.name} binds sort_kernel_catalog for {missing} without "
            f"engine.trained_catalog_sha256: record the catalog the models were trained "
            f"on (tools/catalog_fingerprint.py) in both configs."
        )

    def test_trained_on_the_shipped_catalog(self, config, bundle):
        """The catalog is every pack's kernels together, as catalog_fingerprint.py
        hashes the KDPs it is given: one ranker serves the engine's whole catalog,
        however many packs shard it."""
        kdps = [
            bundle / "artifacts" / f"{config.kdp_stem(pack)}.kdp.json"
            for pack in config.packs
        ]
        for kdp in kdps:
            if not kdp.is_file():
                pytest.skip(f"shipped KDP not in this checkout (dvc pull): {kdp}")
        shipped = kdp_files_fingerprint(kdps)
        bound = config.engine.heuristics["sort_kernel_catalog"]
        names = " ".join(kdp.name for kdp in kdps)
        for arch, trained in config.engine.trained_catalog_sha256.items():
            assert shipped == trained, (
                f"{config.engine.name}'s {arch} ranker(s) {bound[arch]} were trained on "
                f"catalog {trained}, but {names} is now {shipped}. "
                f"The loader would keep using the stale model silently: retrain on the new "
                f"catalog (hipdnn-uhd skill) and record the new fingerprint "
                f"(tools/catalog_fingerprint.py over every pack's KDP), or remove the "
                f"binding."
            )

    @pytest.mark.allow_skip(
        reason="lowering the shipped kernels needs rocKE importable (numpy) and the "
        "shipped KDP pulled (dvc pull)"
    )
    def test_trained_on_the_shipped_codegen(self, config, bundle):
        if not config.engine.trained_codegen:
            pytest.skip(f"{config.engine.name} records no engine.trained_codegen")
        pytest.importorskip("numpy", reason="rocKE lowering needs numpy")
        for pack in config.packs:
            kdp = bundle / "artifacts" / f"{config.kdp_stem(pack)}.kdp.json"
            if not kdp.is_file():
                pytest.skip(f"shipped KDP not in this checkout (dvc pull): {kdp}")
            catalog = json.loads(kdp.read_text())
            bound = config.engine.heuristics["sort_kernel_catalog"]
            for arch, trained in config.engine.trained_codegen.items():
                shipped = codegen_fingerprint.codegen_fingerprint(
                    catalog, arch, trained["llvm_flavor"]
                )
                assert shipped == trained["sha256"], (
                    f"{config.engine.name}'s {arch} ranker(s) {bound[arch]} were trained on "
                    f"kernels whose {trained['llvm_flavor']} IR fingerprint is "
                    f"{trained['sha256']}, but {kdp.name}'s kernels now lower to {shipped}: "
                    f"their generated code changed under unchanged specs, so the model ranks "
                    f"kernels it never timed. Retrain (hipdnn-uhd skill) and record the new "
                    f"fingerprint (tools/codegen_fingerprint.py), or remove the binding."
                )

    def test_the_shipped_ued_binds_the_configured_ids(self, config, bundle):
        ued = json.loads((bundle / f"{config.engine.slug}.ued.json").read_text())
        bound = config.engine.heuristics["sort_kernel_catalog"]
        assert set(bound) == set(config.engine.trained_catalog_sha256 or {})
        for arch, ids in bound.items():
            assert ued["sort_kernel_catalog"].get(arch) == ids

    def test_each_bound_id_is_installed(self, config, bundle):
        heuristics = bundle / "heuristics"
        if not heuristics.is_dir():
            pytest.skip(
                f"heuristic models not in this checkout (dvc pull): {heuristics}"
            )
        installed = {
            json.loads(p.read_text())["id"]
            for p in heuristics.rglob("heuristic.uhd.json")
        }
        for arch, ids in config.engine.heuristics["sort_kernel_catalog"].items():
            missing = sorted(set(ids) - installed)
            assert not missing, f"{arch}: {missing} bound but not under {heuristics}"


# ---------------------------------------------------------------------------
# the shipped rankers of engines whose generator config a tool emits at build time
# (no committed configs/*.yaml): the tool states the binding and the trained catalog
# ---------------------------------------------------------------------------

#: Tools under tools/ whose build_config binds a trained ranker: each exposes
#: PRODUCT_ENGINE, engine_slug, TRAINED_RANKERS and TRAINED_CATALOG_SHA256.
_GENERATED_SELECTIONS = ["make_gfx942_conv_wgrad_aot_config"]

#: Generated engines whose shipped catalog has grown past the one their ranker was
#: trained on, keyed by tool: the reason names the pending retrain. The catalog check
#: is a strict xfail for these, so it turns red again the moment the retrain lands
#: (drop the entry then) and the ranker is never silently taken as current.
_PENDING_RETRAIN = {
    "make_gfx942_conv_wgrad_aot_config": (
        "the gfx942 wgrad ranker was trained before the native NCHW packs "
        "(*_nchw_native*.kdp.json) joined the catalog; it is retrained on them, and "
        "TRAINED_CATALOG_SHA256 re-recorded, in the conv engines staging PR (#17171)"
    ),
}


@pytest.mark.parametrize("tool_name", _GENERATED_SELECTIONS)
class TestShippedGeneratedRankers:
    @pytest.fixture
    def tool(self, tool_name):
        return importlib.import_module(tool_name)

    @pytest.fixture
    def bundle(self, tool) -> Path:
        return _DESCRIPTORS / "rocKE" / tool.engine_slug(tool.PRODUCT_ENGINE)

    def test_every_bound_arch_records_its_trained_catalog(self, tool):
        assert tool.TRAINED_RANKERS, f"{tool.__name__} binds no ranker: drop it here"
        missing = sorted(set(tool.TRAINED_RANKERS) - set(tool.TRAINED_CATALOG_SHA256))
        assert not missing, (
            f"{tool.PRODUCT_ENGINE} binds sort_kernel_catalog for {missing} without a "
            f"TRAINED_CATALOG_SHA256 entry in {tool.__name__}."
        )

    def test_trained_on_the_shipped_catalog(self, tool, tool_name, bundle, request):
        kdps = sorted((bundle / "artifacts").glob("*.kdp.json"))
        if not kdps:
            pytest.skip(f"shipped KDPs not in this checkout (dvc pull): {bundle}")
        if tool_name in _PENDING_RETRAIN:
            # allow_skip: hipdnn_strict_skips fails an xfail like any other skip.
            reason = _PENDING_RETRAIN[tool_name]
            request.applymarker(pytest.mark.xfail(strict=True, reason=reason))
            request.applymarker(pytest.mark.allow_skip(reason=reason))
        # The engine's packs are shards of one catalog: the ranker ranks all of them.
        shipped = catalog_fingerprints(json.loads(k.read_text()) for k in kdps)
        for arch, trained in tool.TRAINED_CATALOG_SHA256.items():
            assert shipped == trained, (
                f"{tool.PRODUCT_ENGINE}'s {arch} ranker(s) {tool.TRAINED_RANKERS[arch]} "
                f"were trained on catalog {trained}, but its KDPs are now {shipped}: "
                f"retrain on the new catalog (hipdnn-uhd skill) and record the new "
                f"fingerprint in {tool.__name__}, or remove the binding."
            )

    def test_pending_retrain_still_matches_the_rest_of_the_catalog(
        self, tool, tool_name, bundle
    ):
        """While the retrain is pending (strict xfail above), the packs the ranker
        was trained on must still fingerprint as trained: the xfail covers the
        native NCHW packs it never saw, not a change to the ones it did."""
        if tool_name not in _PENDING_RETRAIN:
            pytest.skip(f"{tool_name} has no pending retrain")
        kdps = sorted((bundle / "artifacts").glob("*.kdp.json"))
        if not kdps:
            pytest.skip(f"shipped KDPs not in this checkout (dvc pull): {bundle}")
        trained_on = [kdp for kdp in kdps if not is_native_nchw_pack(kdp)]
        assert len(trained_on) < len(kdps), (
            f"{bundle} ships no native NCHW pack: the retrain is not pending, drop "
            f"{tool_name} from _PENDING_RETRAIN"
        )
        shipped = catalog_fingerprints(json.loads(k.read_text()) for k in trained_on)
        for arch, trained in tool.TRAINED_CATALOG_SHA256.items():
            assert shipped == trained, (
                f"{tool.PRODUCT_ENGINE}'s {arch} packs other than the native NCHW "
                f"ones are now {shipped}, not the trained {trained}"
            )

    def test_the_shipped_ued_binds_the_configured_ids(self, tool, bundle):
        ued = json.loads(
            (bundle / f"{tool.engine_slug(tool.PRODUCT_ENGINE)}.ued.json").read_text()
        )
        for arch, ids in tool.TRAINED_RANKERS.items():
            assert ued["sort_kernel_catalog"].get(arch) == ids

    def test_each_bound_id_is_installed(self, tool, bundle):
        heuristics = bundle / "heuristics"
        if not heuristics.is_dir():
            pytest.skip(
                f"heuristic models not in this checkout (dvc pull): {heuristics}"
            )
        installed = {
            json.loads(p.read_text())["id"]
            for p in heuristics.rglob("heuristic.uhd.json")
        }
        for arch, ids in tool.TRAINED_RANKERS.items():
            missing = sorted(set(ids) - installed)
            assert not missing, f"{arch}: {missing} bound but not under {heuristics}"


# ---------------------------------------------------------------------------
# the shipped slot rankers (RFC 0021): the same gates, per slot
# ---------------------------------------------------------------------------


def _binds_a_slot_ranker(path: Path) -> bool:
    """Whether any slot of the config binds a trained ``sort_kernel_catalog`` model."""
    slots = yaml.safe_load(path.read_text()).get("slots") or []
    return any(
        (slot.get("heuristics") or {}).get("sort_kernel_catalog") for slot in slots
    )


_SLOT_SELECTIONS = [
    p
    for p in sorted((_ROOT / "configs").glob("*.yaml"))
    if not p.name.endswith(".engine.yaml") and _binds_a_slot_ranker(p)
]


def _bound_slots(config):
    return [s for s in config.slots if s.heuristics.get("sort_kernel_catalog")]


@pytest.mark.parametrize("selection_path", _SLOT_SELECTIONS, ids=lambda p: p.name)
class TestShippedSlotRankers:
    @pytest.fixture
    def config(self, selection_path):
        return load_config(selection_path)

    @pytest.fixture
    def bundle(self, config) -> Path:
        return _DESCRIPTORS / config.authored_subpath

    def test_every_bound_slot_arch_records_its_trained_catalog(self, config):
        for slot in _bound_slots(config):
            bound = slot.heuristics["sort_kernel_catalog"]
            missing = sorted(set(bound) - set(slot.trained_catalog_sha256))
            assert not missing, (
                f"{config.engine.name} slot {slot.name!r} binds sort_kernel_catalog for "
                f"{missing} without slots[{slot.name}].trained_catalog_sha256: record "
                f"the catalog the models were trained on (tools/catalog_fingerprint.py "
                f"over every KDP of the slot on that arch)."
            )

    def test_trained_on_the_shipped_slot_catalog(self, config, bundle):
        for slot in _bound_slots(config):
            for arch, trained in slot.trained_catalog_sha256.items():
                packs = [
                    p
                    for p in config.packs
                    if p.slot == slot.name and (not p.arch or arch in p.arch)
                ]
                kdps = [
                    bundle / "artifacts" / f"{config.kdp_stem(p)}.kdp.json"
                    for p in packs
                ]
                absent = [k for k in kdps if not k.is_file()]
                if absent:
                    pytest.skip(
                        f"shipped KDP not in this checkout (dvc pull): {absent}"
                    )
                shipped = catalog_fingerprints(json.loads(k.read_text()) for k in kdps)
                assert shipped == trained, (
                    f"{config.engine.name} slot {slot.name!r} {arch} ranker(s) "
                    f"{slot.heuristics['sort_kernel_catalog'][arch]} were trained on "
                    f"catalog {trained}, but its KDPs {[k.name for k in kdps]} are now "
                    f"{shipped}: retrain on the new catalog (hipdnn-uhd skill) and record "
                    f"the new fingerprint, or remove the binding."
                )

    def test_the_shipped_ued_binds_the_configured_slot_ids(self, config, bundle):
        ued = json.loads((bundle / f"{config.engine.slug}.ued.json").read_text())
        entries = {entry["name"]: entry for entry in ued["slots"]}
        for slot in _bound_slots(config):
            catalog = entries[slot.name]["sort_kernel_catalog"]
            for arch, ids in slot.heuristics["sort_kernel_catalog"].items():
                assert catalog.get(arch) == ids

    def test_each_bound_slot_id_is_installed(self, config, bundle):
        for slot in _bound_slots(config):
            heuristics = bundle / "heuristics"
            installed_dirs = list(heuristics.glob(f"*/{slot.name}"))
            if not installed_dirs:
                pytest.skip(
                    f"slot {slot.name!r} models not in this checkout (dvc pull): "
                    f"{heuristics}"
                )
            installed = {
                json.loads(p.read_text())["id"]
                for d in installed_dirs
                for p in d.rglob("heuristic.uhd.json")
            }
            for arch, ids in slot.heuristics["sort_kernel_catalog"].items():
                missing = sorted(set(ids) - installed)
                assert not missing, (
                    f"slot {slot.name!r} {arch}: {missing} bound but not under "
                    f"{heuristics}/<ued>/{slot.name}"
                )
