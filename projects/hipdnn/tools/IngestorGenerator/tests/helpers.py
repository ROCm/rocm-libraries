# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Factory helpers for building minimal valid model instances in unit tests, and
readers for the descriptor trees the generator writes."""

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from codegen.models import (
    DIALECT_DIRECT_LOAD,
    DIALECT_PACKAGED,
    EngineSpec,
    GraphMatchSpec,
    IngestorConfig,
    KernelSource,
    KernelSpec,
    KmdField,
    PackSpec,
)
from codegen.generator import resolve_ids

_CONFIGS = Path(__file__).resolve().parents[1] / "configs"
_MANIFEST_SUFFIX = ".engine.yaml"


def shipped_bundles() -> tuple:
    """Every manifest-backed shipped rocKE bundle, named by its engine manifest
    (``configs/<bundle>.engine.yaml``; its selection is ``configs/<bundle>.yaml``). The
    gates over shipped bundles read this, so a new manifest is gated without editing
    them."""
    return tuple(
        sorted(
            p.name[: -len(_MANIFEST_SUFFIX)]
            for p in _CONFIGS.glob("*" + _MANIFEST_SUFFIX)
        )
    )


def shipped_bundle_params(known_failures: dict) -> list:
    """``shipped_bundles()`` as pytest params. A bundle in ``known_failures`` (bundle to
    reason) is a strict xfail rather than dropped, so the run reports it and its owners'
    fix fails the gate until the entry goes. ``allow_skip`` carries the same reason
    because hipdnn_strict_skips fails an xfail like any other skip."""
    bundles = shipped_bundles()
    unknown = set(known_failures) - set(bundles)
    assert not unknown, f"no shipped manifest for {sorted(unknown)}"
    return [
        pytest.param(
            bundle,
            marks=(
                (
                    pytest.mark.xfail(strict=True, reason=known_failures[bundle]),
                    pytest.mark.allow_skip(reason=known_failures[bundle]),
                )
                if bundle in known_failures
                else ()
            ),
            id=bundle,
        )
        for bundle in bundles
    ]


def make_engine(**overrides) -> EngineSpec:
    defaults = dict(name="hipkernel:Test", knobs=["block_size"])
    defaults.update(overrides)
    return EngineSpec(**defaults)


def make_kmd_field(**overrides) -> KmdField:
    defaults = dict(name="block_size", type="int", default_value=64)
    defaults.update(overrides)
    return KmdField(**defaults)


def make_kernel(**overrides) -> KernelSpec:
    defaults = dict(
        name="test.f32_block64",
        kernel_source=KernelSource(
            kind="embedded_source", source_file="Test.cpp", entry_point="Test"
        ),
        metadata={"block_size": 64, "dtype": "FLOAT"},
    )
    defaults.update(overrides)
    return KernelSpec(**defaults)


def make_pack(**overrides) -> PackSpec:
    defaults = dict(name="test", kernels=[make_kernel()])
    defaults.update(overrides)
    return PackSpec(**defaults)


def make_minimal_config(**overrides) -> IngestorConfig:
    """A minimal valid single-pack IngestorConfig. ``specialization`` is derived from
    the caller's final ``kmd_fields`` as the all-matcher-only declaration the
    direct-load dialect requires; pass your own to test the declaration itself."""
    defaults = dict(
        engine=make_engine(),
        kmd_fields=[make_kmd_field(), KmdField(name="dtype", type="string")],
        packs=[make_pack()],
        graph_match=GraphMatchSpec(),
    )
    defaults.update(overrides)
    if defaults.get("dialect", DIALECT_DIRECT_LOAD) == DIALECT_DIRECT_LOAD:
        # Required of a direct-load bundle; the loader refuses one without it. The
        # packaged dialect legitimately falls back to <kind>/<slug>.
        defaults.setdefault("authored_subpath", "unit")
    defaults.setdefault(
        "specialization",
        {
            "metadata_fields": [],
            "matcher_only_fields": [f.name for f in defaults["kmd_fields"]],
            "bindings": {},
            "vocabulary": {},
        },
    )
    return IngestorConfig(**defaults)


def make_rocke_kernel(name: str, block: int) -> KernelSpec:
    """A packaged kernel whose candidate identity follows ``block``: two kernels built
    from one ``block`` are the same candidate, whatever their names."""
    return make_kernel(
        name=name,
        kernel_source=KernelSource(
            kind="rocke", source="m.py", builder="build_x", spec={"block": block}
        ),
        metadata={"block_size": block, "dtype": "FLOAT"},
    )


def make_packaged_config(subpath: str, blocks: list, **overrides) -> IngestorConfig:
    """A packaged single-pack bundle of the engine ``hipkernel:Test`` at
    ``descriptors/<subpath>``. Bundles of one engine differ in ``subpath``."""
    tag = subpath.rsplit("/", 1)[-1]
    return make_minimal_config(
        dialect=DIALECT_PACKAGED,
        kernel_source_kind="rocke",
        authored_subpath=subpath,
        packs=[
            make_pack(
                kernels=[make_rocke_kernel(f"{tag}.b{b}", b) for b in blocks],
                arch=["gfx950"],
            )
        ],
        **overrides,
    )


def read_docs(directory: Path) -> dict:
    """Every ``*.json`` directly under ``directory``, file name -> parsed document."""
    return {
        path.name: json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(directory.glob("*.json"))
    }


def json_bytes(directory: Path) -> dict:
    """Every ``*.json`` directly under ``directory``, file name -> raw bytes."""
    return {path.name: path.read_bytes() for path in sorted(directory.glob("*.json"))}


def kdps(docs: dict) -> list:
    """The KDP documents of a :func:`read_docs` mapping."""
    return [doc for name, doc in docs.items() if name.endswith(".kdp.json")]


def all_ids(docs: dict) -> set:
    """Every descriptor id of a tree: documents and the kernels inside the KDPs."""
    ids = {doc["id"] for doc in docs.values()}
    for kdp in kdps(docs):
        ids.update(entry["id"] for entry in kdp["kernelDescriptors"])
    return ids


def render_resolved(generator, config, root, **resolve_kwargs):
    """Resolve ids, then render with exactly that resolution, as the CLI does.
    Returns ``(resolution, written)``."""
    resolution = resolve_ids(config, root, **resolve_kwargs)
    written = generator.render(config, root, resolution=resolution)
    return resolution, written


def home_and_satellite(generator, tmp_path, same_tree=False):
    """Bundle ``a`` (the home: every engine-level file) and bundle ``b`` (a satellite
    holding only its KDP) of one engine. The kernel at block 128 is in both.
    ``same_tree`` renders both into one output root, as an installed provider tree
    holds them: the bundles then sit side by side under ``descriptors/rocKE/``."""
    home = make_packaged_config("rocKE/a", [64, 128])
    home_root = tmp_path / "a"
    render_resolved(generator, home, home_root)
    satellite = make_packaged_config("rocKE/b", [128, 256])
    satellite_root = home_root if same_tree else tmp_path / "b"
    home_dir = home_root / home.descriptor_dir
    resolution, written = render_resolved(
        generator, satellite, satellite_root, engine_ids_from=[home_dir]
    )
    return SimpleNamespace(
        home=home,
        home_root=home_root,
        home_dir=home_dir,
        satellite=satellite,
        satellite_root=satellite_root,
        satellite_dir=satellite_root / satellite.descriptor_dir,
        satellite_resolution=resolution,
        satellite_written=written,
    )


#: What names a native NCHW pack (make_conv_nchw_native_kdp.py) among a bundle's KDPs.
NATIVE_NCHW_MARK = "_nchw_native"


def is_native_nchw_pack(path: Path) -> bool:
    """Whether ``path`` is a native NCHW pack rather than an AOT catalog shard."""
    return NATIVE_NCHW_MARK in Path(path).name


def native_nchw_packs(folder: Path) -> list:
    """The native NCHW packs of the bundle ``folder``. They are DVC content: only its
    ``artifacts/`` counts, and the test is skipped when DVC has not fetched it."""
    artifacts = Path(folder) / "artifacts"
    kdps = sorted(artifacts.glob("*.kdp.json"))
    if not kdps:
        pytest.skip(f"KDPs not fetched: dvc pull -r ingestor {folder}/artifacts.dvc")
    return [path for path in kdps if is_native_nchw_pack(path)]


#: What names a hand-made pack of a conv AOT bundle among its KDPs: the direct, label,
#: implicit-GEMM and flex packs written by tools/make_conv_direct_kdp.py,
#: make_conv_direct_label_kdp.py, make_conv_implicit_label_kdp.py and
#: make_conv_flex_kdp.py, ``<slug>_<kind>_<dtype>.kdp.json`` (the ``c0`` and ``pn``
#: packs are make_conv_implicit_label_kdp.py runs under that --tag). Their kernels are
#: not catalog instances (nor what a trained ranker saw), so catalog checks leave them
#: out.
HAND_MADE_PACK = re.compile(
    r"_(?P<kind>c0|pn|fx|fx_split|ig|ig_sk|label|label_rr"
    r"|(?:nchw|nhwc)_flex(?:_[a-z_]+)?)"
    r"_(?:fp16|bf16)\.kdp\.json$"
)


def hand_made_pack_kind(path: Path):
    """The kind (``fx_split``, ``nchw_flex_rtc`` ...) of the hand-made pack ``path``,
    or None when it is not one."""
    match = HAND_MADE_PACK.search(Path(path).name)
    return match["kind"] if match else None


def is_hand_made_pack(path: Path) -> bool:
    """Whether ``path`` is a hand-made pack rather than an AOT catalog shard."""
    return hand_made_pack_kind(path) is not None


def hand_made_packs(folder: Path) -> list:
    """The hand-made packs of the bundle ``folder``. They are DVC content: only its
    ``artifacts/`` counts (a test checks that none is committed beside it)."""
    artifacts = Path(folder) / "artifacts"
    return sorted(p for p in artifacts.glob("*.kdp.json") if is_hand_made_pack(p))
