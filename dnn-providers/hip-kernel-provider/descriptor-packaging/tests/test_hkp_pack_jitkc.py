# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""jitkc content: the AOT catalog tree `jitkc hipdnn --aot` writes, mounted as an
extra root.

The fixture under `fixtures/jitkc/rownorm/` is that tree written by hand: one AOT
KDP per arch holding `hsaco` UKDs that carry the `jitkc_artifact` and
`jitkc_descriptor` metadata, one JIT KDP holding `jitkc` UKDs, and the descriptor
bundle (the jitkc descriptor, its kernel file and `jitkc_modules/`). Its code
object is the committed hsaco fixture, copied in under the CLI's
`<name>-<key>.co` name.

Every test here is compiler-free.
"""

import copy
import hashlib
import importlib.util
import json
import shutil
from pathlib import Path

import pytest

from hkp_pack import jitkc_bundle, provenance_sidecar, sources
from hkp_pack.descriptors import load_flat_input
from hkp_pack.errors import HkpPackError
from hkp_pack.hsaco_source import hsaco_variant_key
from hkp_pack.kernel_signature import kernel_signature
from hkp_pack.source_tree import SourceTree, parse_extra_root
from pack_helpers import GENERIC_TARGETS, read_shipped, run_pipeline

pytestmark = pytest.mark.quick

AOT_ARCH = "gfx942"
JIT_ONLY_ARCH = "gfx950"
NAME = "rownorm"
FOLDER = f"jitkc/{NAME}"
CO_NAME = f"{NAME}-0123456789abcdef0123456789abcdef.co"
AOT_KDP = f"{NAME}.{AOT_ARCH}.kdp.json"
JIT_KDP = f"{NAME}.kdp.json"
DESCRIPTOR = f"{NAME}.jitkcd.json"
BUNDLE = (
    DESCRIPTOR,
    f"{NAME}.jitkc",
    "jitkc_modules/digests.json",
    "jitkc_modules/std/math.lua",
)
NO_COMPILER = "compiler-not-invoked"
LABEL = "product"

_VERIFY_TOOL = (
    Path(__file__).resolve().parents[1] / "tools" / "hkp_verify_embedded_sources.py"
)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path, doc):
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")


def _silent(*_args, **_kwargs):
    pass


@pytest.fixture
def catalog(tmp_path, fixtures_dir, hsaco_fixture_dir):
    """A writable copy of the generated tree, outside any source root."""
    tree = tmp_path / "jitkc_aot" / NAME
    shutil.copytree(fixtures_dir / "jitkc" / NAME, tree)
    shutil.copyfile(hsaco_fixture_dir / AOT_ARCH / "HsacoFixture.co", tree / CO_NAME)
    return tree


@pytest.fixture
def source_root(tmp_path):
    """An authored root with nothing of its own, as a build with no jitkc in it."""
    root = tmp_path / "root"
    root.mkdir()
    return root


def _pack(tmp_path, root, arches, extra_roots=(), **kwargs):
    return run_pipeline(
        source_root=root,
        arches=list(arches),
        out_root=tmp_path / "out",
        hip_compiler=NO_COMPILER,
        rocm_kpack_dir=kwargs.pop("rocm_kpack_dir"),
        inter_root=tmp_path / "inter",
        source_label=LABEL,
        extra_roots=extra_roots,
        log=_silent,
        **kwargs,
    )


def _shard(tmp_path, arch):
    return tmp_path / "out" / arch / FOLDER


def _tree_bytes(root):
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


# --- Shipped shape ----------------------------------------------------------------
def test_a_jit_entry_ships_as_authored_with_its_descriptor_in_the_sidecar(
    tmp_path, source_root, catalog, rocm_kpack_dir
):
    """A `jitkc` UKD runs no producer: kernel_source ships as written, `arch`
    narrows to the shard, and the sidecar records `descriptor` (not
    `source_file`)."""
    authored = _read(catalog / JIT_KDP)["kernelDescriptors"][0]

    results = _pack(
        tmp_path,
        source_root,
        [JIT_ONLY_ARCH],
        {FOLDER: catalog},
        rocm_kpack_dir=rocm_kpack_dir,
    )

    shard = _shard(tmp_path, JIT_ONLY_ARCH)
    shipped = read_shipped(shard / JIT_KDP)
    assert shipped["arch"] == [JIT_ONLY_ARCH]
    (ukd,) = shipped["kernelDescriptors"]
    provenance = ukd.pop("provenance")
    assert ukd == {**authored, "arch": [JIT_ONLY_ARCH]}
    assert ukd["kernel_source"] == {"kind": "jitkc", "descriptor": DESCRIPTOR}
    assert provenance == {
        "origin_kind": "jitkc",
        "source_label": LABEL,
        "rel_dir": FOLDER,
        "descriptor": DESCRIPTOR,
        "authored_arch": [],
        "rewritten": ["arch"],
    }
    # A shard holding only jitkc UKDs packs no archive, and the AOT KDP of
    # another arch does not reach it.
    assert results[JIT_ONLY_ARCH].kpack_path is None
    assert not (tmp_path / "out" / JIT_ONLY_ARCH / "kpack").exists()
    assert not (shard / AOT_KDP).exists()


def test_an_aot_entry_packs_to_kpack_with_its_metadata_unchanged(
    tmp_path, source_root, catalog, rocm_kpack_dir
):
    """An AOT `hsaco` UKD takes the ordinary hsaco path: its object enters the
    arch kpack byte for byte, and `metadata`, `arch` and `priority`, the
    `jitkc_*` strings included, ship exactly as authored."""
    authored = _read(catalog / AOT_KDP)["kernelDescriptors"][0]
    fixture = (catalog / CO_NAME).read_bytes()

    results = _pack(
        tmp_path,
        source_root,
        [AOT_ARCH],
        {FOLDER: catalog},
        rocm_kpack_dir=rocm_kpack_dir,
    )

    (ukd,) = read_shipped(_shard(tmp_path, AOT_ARCH) / AOT_KDP)["kernelDescriptors"]
    assert ukd["metadata"] == authored["metadata"]
    assert ukd["arch"] == authored["arch"]
    assert ukd["priority"] == authored["priority"]
    ks = ukd["kernel_source"]
    assert ks["kind"] == "kpack"
    # The KDP sits at <arch>/jitkc/<name>/, two folders below the arch root.
    assert ks["library"] == f"../../kpack/hip_kernel_provider_{AOT_ARCH}.kpack"
    assert ks["symbol"] == "HsacoFixtureAdd"
    assert ks["sha256"] == hashlib.sha256(fixture).hexdigest()
    assert ks["signature"] == kernel_signature(fixture, "HsacoFixtureAdd", "fixture")
    # The object's identity is its root-relative path under the mount folder,
    # never the build directory it was generated in.
    assert ks["toc_key"] == hsaco_variant_key(f"{FOLDER}/{CO_NAME}")
    assert ukd["provenance"]["file"] == f"{FOLDER}/{CO_NAME}"

    from hkp_pack.kpack_resolver import load_kpack

    kpack, _comp = load_kpack(rocm_kpack_dir)
    archive = kpack.PackedKernelArchive.read(results[AOT_ARCH].kpack_path)
    assert bytes(archive.get_kernel(ks["toc_key"], AOT_ARCH)) == fixture
    # The object ships only inside the archive.
    assert not list((tmp_path / "out").rglob("*.co"))


# --- Bundle staging -----------------------------------------------------------------
def test_the_bundle_ships_beside_every_kdp_that_references_it(
    tmp_path, source_root, catalog, rocm_kpack_dir
):
    """The AOT shard names the bundle through `jitkc_descriptor` and the JIT-only
    shard through its `jitkc` UKD; both carry it byte for byte at the authored
    paths."""
    _pack(
        tmp_path,
        source_root,
        [AOT_ARCH, JIT_ONLY_ARCH],
        {FOLDER: catalog},
        rocm_kpack_dir=rocm_kpack_dir,
    )

    for arch in (AOT_ARCH, JIT_ONLY_ARCH):
        shard = _shard(tmp_path, arch)
        for rel in BUNDLE:
            assert (shard / rel).read_bytes() == (catalog / rel).read_bytes(), (
                arch,
                rel,
            )
    assert (_shard(tmp_path, AOT_ARCH) / JIT_KDP).is_file()
    assert (_shard(tmp_path, AOT_ARCH) / AOT_KDP).is_file()


def test_an_aot_kdp_alone_stages_the_bundle_through_jitkc_descriptor(
    tmp_path, source_root, catalog, rocm_kpack_dir
):
    """With no JIT KDP the AOT UKD's `jitkc_descriptor` is the only reference,
    and it alone stages the bundle a fused graph compiles from."""
    (catalog / JIT_KDP).unlink()

    _pack(
        tmp_path,
        source_root,
        [AOT_ARCH],
        {FOLDER: catalog},
        rocm_kpack_dir=rocm_kpack_dir,
    )

    shard = _shard(tmp_path, AOT_ARCH)
    for rel in BUNDLE:
        assert (shard / rel).is_file(), rel


def test_a_kdp_naming_no_bundle_stages_none(
    tmp_path, source_root, catalog, rocm_kpack_dir
):
    """An AOT UKD with an empty `jitkc_descriptor` (`--no-artifact-fields`)
    references no bundle, so a shard holding only it carries none."""
    (catalog / JIT_KDP).unlink()
    doc = _read(catalog / AOT_KDP)
    doc["kernelDescriptors"][0]["metadata"] = {"dtype": "f16", "block": 256}
    _write(catalog / AOT_KDP, doc)

    _pack(
        tmp_path,
        source_root,
        [AOT_ARCH],
        {FOLDER: catalog},
        rocm_kpack_dir=rocm_kpack_dir,
    )

    shard = _shard(tmp_path, AOT_ARCH)
    assert (shard / AOT_KDP).is_file()
    for rel in BUNDLE:
        assert not (shard / rel).exists(), rel


def test_the_jitkc_descriptor_is_not_read_as_a_descriptor(catalog, source_root):
    """`*.jitkcd.json` and `jitkc_modules/digests.json` are skipped silently: the
    first carries an unknown type token and the second none."""
    logs = []
    flat = load_flat_input(
        SourceTree.mount(source_root, {FOLDER: catalog}),
        GENERIC_TARGETS,
        log=logs.append,
    )

    names = {d.path.name for d in flat.descriptors}
    assert DESCRIPTOR not in names
    assert "digests.json" not in names
    assert not [line for line in logs if "jitkc" in line]
    assert {Path(d.rel_dir).as_posix() for d in flat.descriptors} == {FOLDER}


# --- Auxiliary bundles (hipdnn.auxiliaries) -------------------------------------------
AUX_NAME = "helper"
AUX_DIR = "jitkc_aux"
AUX_DESCRIPTOR = f"{AUX_DIR}/{AUX_NAME}/{AUX_NAME}.jitkcd.json"
AUX_BUNDLE = (
    AUX_DESCRIPTOR,
    f"{AUX_DIR}/{AUX_NAME}/{AUX_NAME}.jitkc",
    f"{AUX_DIR}/{AUX_NAME}/jitkc_modules/digests.json",
    f"{AUX_DIR}/{AUX_NAME}/jitkc_modules/std/math.lua",
)


def _add_auxiliary(catalog, value=None):
    """Writes an auxiliary bundle under jitkc_aux/helper/ (a renamed copy of the main
    one) and names it on every UKD of both KDPs, as `jitkc hipdnn` does for
    `hipdnn.auxiliaries`.
    """
    aux = catalog / AUX_DIR / AUX_NAME
    (aux / "jitkc_modules" / "std").mkdir(parents=True)
    desc = _read(catalog / DESCRIPTOR)
    desc["name"] = AUX_NAME
    desc["kernel"] = f"{AUX_NAME}.jitkc"
    _write(aux / f"{AUX_NAME}.jitkcd.json", desc)
    shutil.copyfile(catalog / f"{NAME}.jitkc", aux / f"{AUX_NAME}.jitkc")
    for rel in ("digests.json", "std/math.lua"):
        shutil.copyfile(catalog / "jitkc_modules" / rel, aux / "jitkc_modules" / rel)
    field = json.dumps({AUX_NAME: AUX_DESCRIPTOR}) if value is None else value
    kmd = _read(catalog / f"{NAME}.kmd.json")
    kmd["fields"].append(
        {"name": "jitkc_auxiliaries", "type": "string", "default_value": ""}
    )
    _write(catalog / f"{NAME}.kmd.json", kmd)
    for kdp in (JIT_KDP, AOT_KDP):
        doc = _read(catalog / kdp)
        for ukd in doc["kernelDescriptors"]:
            ukd["metadata"]["jitkc_auxiliaries"] = field
        # The AOT KDP's specialization contract lists the field as matcher-only, as the CLI writes it.
        for consumer in (
            doc.get("provenance", {})
            .get("specialization_contract", {})
            .get("consumers", [])
        ):
            consumer["matcher_only_fields"].append("jitkc_auxiliaries")
        _write(catalog / kdp, doc)


def test_the_auxiliaries_a_ukd_names_ship_as_bundles_beside_it(
    tmp_path, source_root, catalog, rocm_kpack_dir
):
    """Every auxiliary bundle `jitkc_auxiliaries` names ships byte for byte at its
    authored path in each shard that ships a UKD naming it, JIT or AOT."""
    _add_auxiliary(catalog)

    _pack(
        tmp_path,
        source_root,
        [AOT_ARCH, JIT_ONLY_ARCH],
        {FOLDER: catalog},
        rocm_kpack_dir=rocm_kpack_dir,
    )

    for arch in (AOT_ARCH, JIT_ONLY_ARCH):
        shard = _shard(tmp_path, arch)
        for rel in AUX_BUNDLE + BUNDLE:
            assert (shard / rel).read_bytes() == (catalog / rel).read_bytes(), (
                arch,
                rel,
            )


def test_an_auxiliary_bundle_no_ukd_names_does_not_ship(
    tmp_path, source_root, catalog, rocm_kpack_dir
):
    """A stray jitkc_aux/ folder is not a bundle: nothing names it, nothing ships it."""
    _add_auxiliary(catalog)
    for kdp in (JIT_KDP, AOT_KDP):
        doc = _read(catalog / kdp)
        for ukd in doc["kernelDescriptors"]:
            ukd["metadata"]["jitkc_auxiliaries"] = ""
        _write(catalog / kdp, doc)

    _pack(
        tmp_path,
        source_root,
        [JIT_ONLY_ARCH],
        {FOLDER: catalog},
        rocm_kpack_dir=rocm_kpack_dir,
    )

    assert not (_shard(tmp_path, JIT_ONLY_ARCH) / AUX_DIR).exists()


def test_a_missing_auxiliary_bundle_file_fails_the_load(source_root, catalog):
    _add_auxiliary(catalog)
    (catalog / AUX_DIR / AUX_NAME / f"{AUX_NAME}.jitkc").unlink()

    with pytest.raises(
        HkpPackError, match="jitkc kernel file 'helper.jitkc' not found"
    ):
        load_flat_input(
            SourceTree.mount(source_root, {FOLDER: catalog}),
            GENERIC_TARGETS,
            log=_silent,
        )


@pytest.mark.parametrize(
    "value, message",
    [
        ("not json", "is not JSON"),
        (json.dumps([AUX_DESCRIPTOR]), "must be a JSON object"),
        (
            json.dumps({AUX_NAME: "../x.jitkcd.json"}),
            r"must not contain a '\.\.' segment",
        ),
        (
            json.dumps({AUX_NAME: f"{AUX_DIR}/helper/helper.json"}),
            r"must name a '\*\.jitkcd\.json' file",
        ),
    ],
    ids=["not-json", "not-object", "parent", "not-descriptor"],
)
def test_a_malformed_auxiliaries_field_is_refused(source_root, catalog, value, message):
    _add_auxiliary(catalog, value)

    with pytest.raises(HkpPackError, match=message):
        load_flat_input(
            SourceTree.mount(source_root, {FOLDER: catalog}),
            GENERIC_TARGETS,
            log=_silent,
        )


def test_a_non_string_auxiliaries_field_is_refused(source_root, catalog):
    _add_auxiliary(catalog)
    doc = _read(catalog / JIT_KDP)
    doc["kernelDescriptors"][0]["metadata"]["jitkc_auxiliaries"] = 7
    _write(catalog / JIT_KDP, doc)

    with pytest.raises(HkpPackError, match="'jitkc_auxiliaries' must be a string"):
        load_flat_input(
            SourceTree.mount(source_root, {FOLDER: catalog}),
            GENERIC_TARGETS,
            log=_silent,
        )


# --- Missing bundle files -----------------------------------------------------------
@pytest.mark.parametrize(
    "missing, message",
    [
        (DESCRIPTOR, "jitkc descriptor 'rownorm.jitkcd.json' not found"),
        (f"{NAME}.jitkc", "jitkc kernel file 'rownorm.jitkc' not found"),
        ("jitkc_modules/digests.json", "has no digests.json"),
        ("jitkc_modules/std/math.lua", "module 'std.math' listed in digests.json"),
    ],
    ids=["descriptor", "kernel", "digests", "module"],
)
def test_a_missing_bundle_file_fails_the_load(source_root, catalog, missing, message):
    (catalog / missing).unlink()

    with pytest.raises(HkpPackError, match=message):
        load_flat_input(
            SourceTree.mount(source_root, {FOLDER: catalog}),
            GENERIC_TARGETS,
            log=_silent,
        )


@pytest.mark.parametrize(
    "linked",
    [DESCRIPTOR, f"{NAME}.jitkc", "jitkc_modules/std/math.lua"],
    ids=["descriptor", "kernel", "module"],
)
def test_a_bundle_file_symlinked_out_of_its_mount_is_refused(
    tmp_path, source_root, catalog, linked
):
    """Containment is checked on the resolved path: a bundle file that is a
    symlink leaving the mounted tree is refused, even though its name is inside."""
    outside = tmp_path / "outside" / Path(linked).name
    outside.parent.mkdir()
    shutil.copyfile(catalog / linked, outside)
    (catalog / linked).unlink()
    try:
        (catalog / linked).symlink_to(outside)
    except OSError as exc:
        pytest.skip(f"symlinks are unavailable here: {exc}")

    with pytest.raises(HkpPackError, match="escapes the source root"):
        load_flat_input(
            SourceTree.mount(source_root, {FOLDER: catalog}),
            GENERIC_TARGETS,
            log=_silent,
        )


def test_a_bundle_in_a_subdirectory_ships_at_its_authored_path(
    tmp_path, source_root, catalog, rocm_kpack_dir
):
    """A reference may descend into a subdirectory: the bundle, its kernel file and
    the `jitkc_modules/` beside it ship under that subdirectory of the KDP's folder."""
    sub = catalog / "src"
    sub.mkdir()
    for rel in (DESCRIPTOR, f"{NAME}.jitkc", "jitkc_modules"):
        shutil.move(catalog / rel, sub / rel)
    reference = f"src/{DESCRIPTOR}"
    jit = _read(catalog / JIT_KDP)
    jit["kernelDescriptors"][0]["kernel_source"]["descriptor"] = reference
    _write(catalog / JIT_KDP, jit)
    aot = _read(catalog / AOT_KDP)
    aot["kernelDescriptors"][0]["metadata"]["jitkc_descriptor"] = reference
    _write(catalog / AOT_KDP, aot)

    _pack(
        tmp_path,
        source_root,
        [AOT_ARCH, JIT_ONLY_ARCH],
        {FOLDER: catalog},
        rocm_kpack_dir=rocm_kpack_dir,
    )

    for arch in (AOT_ARCH, JIT_ONLY_ARCH):
        shard = _shard(tmp_path, arch)
        for rel in BUNDLE:
            assert (shard / "src" / rel).read_bytes() == (sub / rel).read_bytes()
            assert not (shard / rel).exists(), (arch, rel)
    (ukd,) = read_shipped(_shard(tmp_path, JIT_ONLY_ARCH) / JIT_KDP)[
        "kernelDescriptors"
    ]
    assert ukd["provenance"]["descriptor"] == reference


@pytest.mark.parametrize(
    "digests, message",
    [
        ({"modules": {"../evil": "0f"}}, "has bad entry '../evil'"),
        ({"modules": {"std/math": "0f"}}, "has bad entry 'std/math'"),
        ({"modules": {"std.math": 5}}, "has bad entry 'std.math'"),
        ({"modules": ["std.math"]}, "is not a digest list"),
        ({"std_version": "0.1.0"}, "is not a digest list"),
    ],
    ids=["dotdot", "slash", "non-string-digest", "list", "absent"],
)
def test_a_malformed_digest_list_fails_the_load(source_root, catalog, digests, message):
    """Each listed module name must be one jitkc accepts (a dotted identifier), so it
    maps to a file inside `jitkc_modules/`; anything else is refused before any
    file is looked for."""
    _write(catalog / "jitkc_modules" / "digests.json", digests)

    with pytest.raises(HkpPackError, match=message):
        load_flat_input(
            SourceTree.mount(source_root, {FOLDER: catalog}),
            GENERIC_TARGETS,
            log=_silent,
        )


def test_two_ukds_staging_one_destination_from_different_files_are_refused(tmp_path):
    """Two bundle files bound for one shard path must be the same file; the shard
    cannot hold both, so different sources fail rather than one silently
    replacing the other."""
    from hkp_pack.descriptors import FlatInput
    from hkp_pack.jitkc_bundle import BundleFile
    from hkp_pack.pipeline import (
        ArchKDP,
        IntermediateArch,
        PassthroughUKD,
        _stage_jitkc_bundles,
    )

    first = tmp_path / "first.jitkcd.json"
    second = tmp_path / "second.jitkcd.json"
    first.write_text("{}", encoding="utf-8")
    second.write_text("{}", encoding="utf-8")
    flat = FlatInput()
    flat.jitkc_bundles = {
        ("a", "x.jitkcd.json"): (BundleFile(first, Path("a"), "x.jitkcd.json"),),
        ("b", "y.jitkcd.json"): (BundleFile(second, Path("a"), "x.jitkcd.json"),),
    }

    def kdp(rel_dir, descriptor):
        ukd = {
            "id": f"ukd-{rel_dir}",
            "kernel_source": {"kind": "jitkc", "descriptor": descriptor},
            "metadata": {},
        }
        return ArchKDP(
            id=f"kdp-{rel_dir}",
            filename="p.kdp.json",
            header={},
            rel_dir=Path(rel_dir),
            entries=[PassthroughUKD(doc=ukd, rel_dir=Path(rel_dir))],
        )

    inter = IntermediateArch(
        arch=AOT_ARCH,
        directory=tmp_path / "inter",
        kdps=[kdp("a", "x.jitkcd.json"), kdp("b", "y.jitkcd.json")],
    )

    with pytest.raises(HkpPackError, match="is staged from both"):
        _stage_jitkc_bundles(flat, inter, tmp_path / "out")


def test_a_missing_bundle_fails_even_for_an_arch_that_does_not_ship_it(
    tmp_path, source_root, catalog, rocm_kpack_dir
):
    """Bundles resolve at load, for every UKD, so a broken one cannot hide behind
    the arch list of one build."""
    (catalog / "jitkc_modules" / "std" / "math.lua").unlink()

    with pytest.raises(HkpPackError, match="listed in digests.json"):
        _pack(
            tmp_path,
            source_root,
            ["gfx90a"],
            {FOLDER: catalog},
            rocm_kpack_dir=rocm_kpack_dir,
        )


@pytest.mark.parametrize(
    "descriptor, message",
    [
        ("../rownorm.jitkcd.json", r"must not contain a '\.\.' segment"),
        ("/abs/rownorm.jitkcd.json", "must be relative"),
        ("rownorm.json", r"must name a '\*\.jitkcd\.json' file"),
        ("", "must be a non-empty string"),
    ],
    ids=["dotdot", "absolute", "suffix", "empty"],
)
def test_a_jit_descriptor_reference_outside_the_bundle_rules_is_refused(
    source_root, catalog, descriptor, message
):
    doc = _read(catalog / JIT_KDP)
    doc["kernelDescriptors"][0]["kernel_source"]["descriptor"] = descriptor
    _write(catalog / JIT_KDP, doc)

    with pytest.raises(HkpPackError, match=message):
        load_flat_input(
            SourceTree.mount(source_root, {FOLDER: catalog}),
            GENERIC_TARGETS,
            log=_silent,
        )


def test_a_non_string_jitkc_descriptor_is_refused(source_root, catalog):
    doc = _read(catalog / AOT_KDP)
    doc["kernelDescriptors"][0]["metadata"]["jitkc_descriptor"] = 7
    _write(catalog / AOT_KDP, doc)

    with pytest.raises(HkpPackError, match="'jitkc_descriptor' must be a string"):
        load_flat_input(
            SourceTree.mount(source_root, {FOLDER: catalog}),
            GENERIC_TARGETS,
            log=_silent,
        )


def test_jitkc_is_refused_as_a_sources_entry(source_root, catalog):
    doc = _read(catalog / JIT_KDP)
    ukd = doc["kernelDescriptors"][0]
    entry = ukd.pop("kernel_source")
    ukd["sources"] = {"first": dict(entry), "second": dict(entry)}
    _write(catalog / JIT_KDP, doc)

    with pytest.raises(HkpPackError, match="cannot be a sources entry"):
        load_flat_input(
            SourceTree.mount(source_root, {FOLDER: catalog}),
            GENERIC_TARGETS,
            log=_silent,
        )
    assert "jitkc" in sources.UNSUPPORTED_AUTHORED_KINDS


# --- kernel_source knobs ---------------------------------------------------------------
def _load(source_root, catalog):
    return load_flat_input(
        SourceTree.mount(source_root, {FOLDER: catalog}),
        GENERIC_TARGETS,
        log=_silent,
    )


def _set_jit_knobs(catalog, knobs):
    doc = _read(catalog / JIT_KDP)
    doc["kernelDescriptors"][0]["kernel_source"]["knobs"] = knobs
    _write(catalog / JIT_KDP, doc)


def test_a_jit_entry_ships_its_knobs_as_authored(
    tmp_path, source_root, catalog, rocm_kpack_dir
):
    """A `jitkc` source's `knobs` (the full knob vector `jitkc hipdnn
    --emit-knobs` writes) ships unchanged."""
    knobs = {"dtype": "f32", "block": 128, "vec": 4}
    _set_jit_knobs(catalog, knobs)

    _pack(
        tmp_path,
        source_root,
        [JIT_ONLY_ARCH],
        {FOLDER: catalog},
        rocm_kpack_dir=rocm_kpack_dir,
    )

    (ukd,) = read_shipped(_shard(tmp_path, JIT_ONLY_ARCH) / JIT_KDP)[
        "kernelDescriptors"
    ]
    assert ukd["kernel_source"] == {
        "kind": "jitkc",
        "descriptor": DESCRIPTOR,
        "knobs": knobs,
    }


def test_jit_knobs_take_every_metadata_value_kind(source_root, catalog):
    """As the loader's metadataValueFromJson: a boolean, an integer, a float, a
    string and an array of integers."""
    _set_jit_knobs(
        catalog,
        {"causal": True, "block": 128, "scale": 0.5, "dtype": "f32", "tile": [64, 32]},
    )
    _load(source_root, catalog)


@pytest.mark.parametrize(
    "knobs, message",
    [
        ([128], "'knobs' must be an object"),
        ({"": 128}, "has an empty knob name"),
        ({"block": None}, "knob 'block' must be a boolean, a number"),
        ({"block": {"value": 128}}, "knob 'block' must be a boolean, a number"),
        ({"tile": ["64"]}, "knob 'tile' must be a boolean, a number"),
        ({"block": 2**63}, "knob 'block' must be a boolean, a number"),
    ],
    ids=[
        "not_an_object",
        "empty_name",
        "null",
        "object",
        "string_array",
        "int64_overflow",
    ],
)
def test_malformed_jit_knobs_are_refused(source_root, catalog, knobs, message):
    _set_jit_knobs(catalog, knobs)

    with pytest.raises(HkpPackError, match=message):
        _load(source_root, catalog)


def test_knobs_on_a_non_jitkc_source_are_refused(source_root, catalog):
    """The loader refuses `knobs` on any kind but `jitkc`; so does the packer."""
    doc = _read(catalog / AOT_KDP)
    doc["kernelDescriptors"][0]["kernel_source"]["knobs"] = {"block": 128}
    _write(catalog / AOT_KDP, doc)

    with pytest.raises(HkpPackError, match="belongs only to a 'jitkc' kernel source"):
        _load(source_root, catalog)


# --- Disabled kind -------------------------------------------------------------------
def test_disabling_jitkc_leaves_an_existing_root_byte_identical(
    tmp_path, empty_arch_fixture, hsaco_fixture_dir, rocm_kpack_dir
):
    """`--disable-kind jitkc` with no extra roots packs exactly what a pack
    without it does: the build with jitkc OFF ships what it did before."""
    root = tmp_path / "root" / "solo"
    shutil.copytree(empty_arch_fixture, root)
    shutil.copyfile(hsaco_fixture_dir / AOT_ARCH / "HsacoFixture.co", root / "x.co")
    doc = _read(root / "solo.kdp.json")
    doc["kernelDescriptors"][0]["kernel_source"] = {
        "kind": "hsaco",
        "file": "x.co",
        "symbol": "HsacoFixtureAdd",
    }
    doc["kernelDescriptors"][0]["arch"] = [AOT_ARCH]
    _write(root / "solo.kdp.json", doc)

    trees = []
    for disabled in ((), ("jitkc",)):
        run_dir = tmp_path / ("off" if disabled else "baseline")
        run_dir.mkdir()
        _pack(
            run_dir,
            tmp_path / "root",
            [AOT_ARCH],
            rocm_kpack_dir=rocm_kpack_dir,
            disabled_kinds=disabled,
        )
        trees.append(_tree_bytes(run_dir / "out"))

    assert trees[0], "the baseline pack wrote nothing"
    assert trees[0] == trees[1]


def test_disabling_jitkc_prunes_the_jit_kdp(
    tmp_path, source_root, catalog, rocm_kpack_dir
):
    """A disabled kind prunes like an arch-pruned UKD: the JIT KDP, left empty,
    does not ship, and a shard left with nothing is skipped."""
    results = _pack(
        tmp_path,
        source_root,
        [AOT_ARCH, JIT_ONLY_ARCH],
        {FOLDER: catalog},
        rocm_kpack_dir=rocm_kpack_dir,
        disabled_kinds=("jitkc",),
    )

    assert not (_shard(tmp_path, AOT_ARCH) / JIT_KDP).exists()
    assert (_shard(tmp_path, AOT_ARCH) / AOT_KDP).is_file()
    assert results[JIT_ONLY_ARCH].skipped


# --- Extra roots ----------------------------------------------------------------------
def test_an_extra_root_packs_beside_the_source_roots_own_content(
    tmp_path, empty_arch_fixture, catalog, rocm_kpack_dir, hsaco_fixture_dir
):
    """The mounted tree and the authored root pack into one shard and one archive;
    each keeps its own folder."""
    root = tmp_path / "root"
    authored = root / "solo"
    shutil.copytree(empty_arch_fixture, authored)
    shutil.copyfile(
        hsaco_fixture_dir / AOT_ARCH / "HsacoFixture.co", authored / "HsacoFixture.co"
    )
    doc = _read(authored / "solo.kdp.json")
    doc["kernelDescriptors"][0]["kernel_source"] = {
        "kind": "hsaco",
        "file": "HsacoFixture.co",
        "symbol": "HsacoFixtureScale",
    }
    doc["kernelDescriptors"][0]["arch"] = [AOT_ARCH]
    _write(authored / "solo.kdp.json", doc)

    results = _pack(
        tmp_path,
        root,
        [AOT_ARCH],
        {FOLDER: catalog},
        rocm_kpack_dir=rocm_kpack_dir,
    )

    out = tmp_path / "out" / AOT_ARCH
    solo = read_shipped(out / "solo" / "solo.kdp.json")["kernelDescriptors"][0]
    aot = read_shipped(_shard(tmp_path, AOT_ARCH) / AOT_KDP)["kernelDescriptors"][0]
    # Same bytes under two root-relative identities: two archive entries.
    assert solo["kernel_source"]["toc_key"] != aot["kernel_source"]["toc_key"]
    from hkp_pack.kpack_resolver import load_kpack

    kpack, _comp = load_kpack(rocm_kpack_dir)
    archive = kpack.PackedKernelArchive.read(results[AOT_ARCH].kpack_path)
    assert sorted(archive.toc) == sorted(
        [solo["kernel_source"]["toc_key"], aot["kernel_source"]["toc_key"]]
    )


def test_the_cli_mounts_an_extra_root(tmp_path, source_root, catalog, rocm_kpack_dir):
    """`--extra-root <folder>=<dir>` reaches the pipeline."""
    import subprocess
    import sys

    from pack_helpers import GENERIC_TARGETS_JSON, PACKAGING

    kpack_args = (
        [] if rocm_kpack_dir is None else ["--kpack-python-dir", rocm_kpack_dir]
    )
    proc = subprocess.run(
        [
            sys.executable,
            str(PACKAGING / "tools" / "hkp_pack.py"),
            "--source-root",
            str(source_root),
            "--out-root",
            str(tmp_path / "out"),
            "--arches",
            JIT_ONLY_ARCH,
            "--hip-compiler",
            NO_COMPILER,
            "--inter-root",
            str(tmp_path / "inter"),
            "--generic-targets-json",
            str(GENERIC_TARGETS_JSON),
            *(str(arg) for arg in kpack_args),
            "--source-label",
            LABEL,
            "--extra-root",
            f"{FOLDER}={catalog}",
        ],
        capture_output=True,
        text=True,
    )

    assert proc.returncode == 0, proc.stderr
    assert (_shard(tmp_path, JIT_ONLY_ARCH) / JIT_KDP).is_file()


@pytest.mark.parametrize(
    "text, message",
    [
        ("jitkc/rownorm", "is not '<folder>=<dir>'"),
        ("=dir", "is not '<folder>=<dir>'"),
        ("jitkc/rownorm=", "is not '<folder>=<dir>'"),
    ],
)
def test_a_malformed_extra_root_is_refused(text, message):
    with pytest.raises(HkpPackError, match=message):
        parse_extra_root(text)


def test_an_extra_root_path_may_hold_an_equals_sign():
    assert parse_extra_root("jitkc/a=/b=c") == ("jitkc/a", "/b=c")


@pytest.mark.parametrize(
    "folder, message",
    [
        ("../escape", "empty, '.', '..' or hidden segment"),
        ("jitkc/./x", "empty, '.', '..' or hidden segment"),
        ("jitkc/.hidden", "empty, '.', '..' or hidden segment"),
        ("/abs", "must be relative"),
        ("KPACK/x", "reserved 'kpack/'"),
    ],
)
def test_an_extra_root_folder_outside_the_rules_is_refused(
    source_root, catalog, folder, message
):
    with pytest.raises(HkpPackError, match=message):
        SourceTree.mount(source_root, {folder: catalog})


def test_an_extra_root_may_not_hide_an_authored_path(source_root, catalog):
    (source_root / FOLDER).mkdir(parents=True)

    with pytest.raises(HkpPackError, match="collides with"):
        SourceTree.mount(source_root, {FOLDER: catalog})


def test_extra_roots_may_not_nest(source_root, catalog, tmp_path):
    other = tmp_path / "other"
    other.mkdir()

    with pytest.raises(HkpPackError, match="overlap"):
        SourceTree.mount(source_root, [("jitkc", other), (FOLDER, catalog)])


def test_an_extra_root_inside_the_source_root_is_refused(source_root):
    inside = source_root / "generated"
    inside.mkdir()

    with pytest.raises(HkpPackError, match="lies inside the source root"):
        SourceTree.mount(source_root, {FOLDER: inside})


def test_a_missing_extra_root_is_refused(source_root, tmp_path):
    with pytest.raises(HkpPackError, match="does not exist"):
        SourceTree.mount(source_root, {FOLDER: tmp_path / "absent"})


def test_a_file_named_by_a_mounted_descriptor_stays_inside_its_mount(
    tmp_path, source_root, catalog
):
    """A mounted descriptor resolves its files inside its own tree: a path that
    climbs out of the mount is refused even when it lands in the source root."""
    (source_root / "outside.co").write_bytes(b"\0")
    doc = _read(catalog / AOT_KDP)
    doc["kernelDescriptors"][0]["kernel_source"]["file"] = "../../root/outside.co"
    _write(catalog / AOT_KDP, doc)
    flat = load_flat_input(
        SourceTree.mount(source_root, {FOLDER: catalog}), GENERIC_TARGETS, log=_silent
    )
    from hkp_pack.pipeline import compile_intermediate

    with pytest.raises(HkpPackError, match="escapes the source root"):
        compile_intermediate(
            flat,
            SourceTree.mount(source_root, {FOLDER: catalog}),
            AOT_ARCH,
            NO_COMPILER,
            tmp_path / "inter",
            log=_silent,
        )


# --- Provenance sidecar ---------------------------------------------------------------
def _jit_ukd(provenance):
    return {
        "id": "u",
        "kernel_source": {"kind": "jitkc", "descriptor": DESCRIPTOR},
        "metadata": {},
        "priority": 0,
        "provenance": provenance,
    }


def test_the_sidecar_round_trips_a_jitkc_descriptor_provenance(tmp_path):
    kdp = {
        "id": "k",
        "kernelDescriptors": [_jit_ukd({"descriptor": DESCRIPTOR, "rel_dir": "x"})],
    }
    name, data = provenance_sidecar.detach("x.kdp.json", kdp)
    (tmp_path / name).write_bytes(data)
    (tmp_path / provenance_sidecar.PACKED_MARKER).write_bytes(b"")

    provenance_sidecar.attach(tmp_path / "x.kdp.json", kdp)

    assert kdp["kernelDescriptors"][0]["provenance"]["descriptor"] == DESCRIPTOR


@pytest.mark.parametrize(
    "provenance, message",
    [
        ({}, "records provenance 'descriptor' None"),
        ({"descriptor": "../x.jitkcd.json"}, "relative path without '..'"),
        ({"descriptor": "other.jitkcd.json"}, "but its kernel_source names"),
        (
            {"descriptor": DESCRIPTOR, "source_file": DESCRIPTOR},
            "records provenance 'source_file'",
        ),
    ],
    ids=["absent", "dotdot", "mismatch", "foreign-key"],
)
def test_the_sidecar_refuses_a_bad_jitkc_descriptor_provenance(provenance, message):
    kdp = {"id": "k", "kernelDescriptors": [_jit_ukd(provenance)]}

    with pytest.raises(HkpPackError, match=message):
        provenance_sidecar.detach("x.kdp.json", kdp)


def test_the_sidecar_refuses_a_jitkc_provenance_tampered_after_packing(tmp_path):
    kdp = {"id": "k", "kernelDescriptors": [_jit_ukd({"descriptor": DESCRIPTOR})]}
    name, data = provenance_sidecar.detach("x.kdp.json", kdp)
    tampered = json.loads(provenance_sidecar._inflate(data, tmp_path / name, 1 << 20))
    tampered["entries"]["u"]["provenance"]["descriptor"] = "other.jitkcd.json"
    (tmp_path / name).write_bytes(provenance_sidecar.encode(tampered))
    (tmp_path / provenance_sidecar.PACKED_MARKER).write_bytes(b"")

    with pytest.raises(HkpPackError, match="but its kernel_source names"):
        provenance_sidecar.attach(tmp_path / "x.kdp.json", copy.deepcopy(kdp))


# --- Verify tools ---------------------------------------------------------------------
def _verify_tool():
    spec = importlib.util.spec_from_file_location("hkp_verify_tool", _VERIFY_TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_verify_tool_does_not_read_bundle_files_as_descriptors(
    tmp_path, source_root, catalog, rocm_kpack_dir
):
    _pack(
        tmp_path,
        source_root,
        [JIT_ONLY_ARCH],
        {FOLDER: catalog},
        rocm_kpack_dir=rocm_kpack_dir,
    )
    tool = _verify_tool()
    out = tmp_path / "out"

    walked = {p.relative_to(out).as_posix() for p in tool.descriptor_files(out)}

    assert f"{JIT_ONLY_ARCH}/{FOLDER}/{JIT_KDP}" in walked
    assert not [p for p in walked if jitkc_bundle.is_bundle_file(p)]
    failures, checked, _keys = tool.verify("t", None, [out], {})
    assert failures == []
    assert checked == 0


def test_a_stamped_root_holding_only_bundle_files_holds_no_descriptor(tmp_path):
    root = tmp_path / "root"
    (root / "jitkc_modules").mkdir(parents=True)
    (root / DESCRIPTOR).write_text("{}", encoding="utf-8")
    (root / "jitkc_modules" / "digests.json").write_text("{}", encoding="utf-8")
    stamp = root / ".hkp-packed.stamp"
    stamp.write_text("", encoding="utf-8")

    failures = _verify_tool().stamped_root_failures([stamp])

    assert len(failures) == 1
    assert "holds no descriptor" in failures[0]


# --- Probe kinds ----------------------------------------------------------------------
def test_the_probe_registry_knows_jitkc_as_a_passthrough_kind():
    import sys

    tools = str(Path(__file__).resolve().parents[1] / "tools")
    sys.path.insert(0, tools)
    try:
        from hkp_probe_kinds import KINDS
    finally:
        sys.path.remove(tools)

    assert KINDS["jitkc"].output == "passthrough"
    assert KINDS["jitkc"].group_by == ()
    assert set(provenance_sidecar.PASSTHROUGH_SOURCE_KEYS) == {
        kind for kind, rules in KINDS.items() if rules.output == "passthrough"
    }
