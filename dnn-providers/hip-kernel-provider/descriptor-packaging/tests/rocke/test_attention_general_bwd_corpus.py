# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The committed artifacts of hipkernel:AttentionGeneralBwd match rocKE's Python.

The engine's C++ lowering, predicate and plan restate rocKE's backward reference
(``rocke/library/dispatch/attention_bwd/hipdnn.py``). Generated artifacts tie the
halves together: the constants / catalog headers the C++ compiles against, the
replay corpus its tests assert against, and the IngestorGenerator config and
descriptor bundle the kernels ship in. All are regenerated here from the in-tree
rocKE sources and must equal the committed files, so a Python change that moves a
verdict, a kernel symbol or a kernarg fails here rather than as a silent mismatch on a
device. The descriptors must also serve every accepted corpus plan, and every bound
KMD field must agree with the specs hkp_pack hydrates.

The GPU suites' device cases are generated the same way. These are rocKE tests: they
run only in a rocKE-enabled build, where a missing requirement (the rocKE sources,
PyYAML and Jinja2, clang-format) fails rather than skips.
"""

import importlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

HKP = Path(__file__).resolve().parents[3]
TOOLS = HKP / "descriptor-packaging" / "tools"
KIE = HKP / "src" / "engines" / "kernel_ingestor_engine"
PACKS = KIE / "packs"
BUNDLE = KIE / "descriptors" / "rocKE" / "attention_general_bwd"
FIXTURES = HKP / "src" / "tests" / "fixtures" / "attention_general_bwd"
ARCHES = ("gfx942", "gfx950")
MAX_BYTES = 6 * 1024 * 1024
_NO_CLANG_FORMAT = (
    "clang-format not found: set HKP_CLANG_FORMAT (the ctest entries forward the one "
    "next to the configured Python, else on PATH)"
)


def _env():
    env = dict(os.environ)
    env.setdefault("ROCKE_BACKEND", "python")
    return env


def _run(*args):
    return subprocess.run(
        [sys.executable, *map(str, args)],
        capture_output=True,
        text=True,
        check=False,
        env=_env(),
        cwd=TOOLS,
    )


@pytest.fixture(scope="module")
def rocke_sources():
    probe = _run(
        "-c",
        "import sys; sys.path[:0] = [sys.argv[1], sys.argv[2]]; "
        "import dispatch.attention_bwd.hipdnn_catalog",
        HKP / "rocke" / "platform" / "python",
        HKP / "rocke" / "library",
    )
    if probe.returncode != 0:
        pytest.fail(f"rocKE sources not importable: {probe.stderr.strip()[-300:]}")


def _corpus(arch):
    lines = (FIXTURES / f"corpus_{arch}.jsonl").read_text(encoding="utf-8").splitlines()
    return json.loads(lines[0])["meta"], [json.loads(x) for x in lines[1:]]


@pytest.mark.parametrize("arch", ARCHES)
def test_corpus_subset_is_current(rocke_sources, arch):
    out = FIXTURES / f"corpus_{arch}.jsonl"
    r = _run(
        "general_bwd_corpus.py",
        "--arch",
        arch,
        "--mode",
        "subset",
        "--out",
        out,
        "--check",
    )
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("arch", ARCHES)
def test_alternates_are_current(rocke_sources, arch):
    r = _run("general_bwd_alternates.py", "--arch", arch, "--check")
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("arch", ARCHES)
def test_alternates_shape(arch):
    """Alternates join the corpus on id, only for accepted entries, never repeat the pick,
    and every row is either an alternate or declined, never both. A candidate is named by
    its family as well: a dense kernel states the default tuning key and no head pack, as
    the default general kernel does."""
    lines = (
        (FIXTURES / f"alternates_{arch}.jsonl").read_text(encoding="utf-8").splitlines()
    )
    meta = json.loads(lines[0])["meta"]
    records = [json.loads(x) for x in lines[1:]]
    _corpus_meta, entries = _corpus(arch)
    accepted = {e["id"]: e for e in entries if e["expect"]["code"] == "OK"}
    assert meta["arch"] == arch and meta["accepted_entries"] == len(accepted)
    assert len(records) == meta["entries_with_alternates"]
    assert sum(len(r["alternates"]) for r in records) == meta["alternates"]
    assert sum(len(r["declined"]) for r in records) == meta["declined"]
    assert meta["alternates"] > 0 and meta["declined"] > 0
    ids = [r["id"] for r in records]
    assert len(ids) == len(set(ids)) and set(ids) <= set(accepted)
    dense_abi: dict[str, set] = {}
    for record in records:
        pick_main = accepted[record["id"]]["expect"]["tokens"]
        pick = (
            pick_main["attention_general_bwd.main.family"],
            pick_main["attention_general_bwd.main.tuning_key"],
            pick_main["attention_general_bwd.main.head_pack"],
        )
        assert pick[0] == 0, "the engine's own pick is a general kernel"
        keys = [
            (a["family"], a["tuning_key"], a["head_pack"]) for a in record["alternates"]
        ]
        keys += [
            (d["family"], d["tuning_key"], d["head_pack"]) for d in record["declined"]
        ]
        assert len(keys) == len(set(keys)) and pick not in keys, record["id"]
        assert record["alternates"] or record["declined"]
        for alternate in record["alternates"]:
            main = [
                x
                for x in accepted[record["id"]]["expect"]["launches"]
                if x["slot"] == "main"
            ]
            assert [x["launch"] for x in alternate["launches"]] == [
                x["launch"] for x in main
            ]
            for got, want in zip(alternate["launches"], main):
                if got["kernel"].startswith("rocke_attn_dense_bwd"):
                    # A dense kernel takes its own ABI, not the pick's: the main
                    # kernel always, the dQ kernel under split dQ.
                    assert alternate["family"] == 1, record["id"]
                    dense_abi.setdefault(got["launch"], set()).add(len(got["values"]))
                    continue
                assert len(got["values"]) == len(want["kernargs"])
            if alternate["family"] == 1:
                assert alternate["launches"][0]["kernel"].startswith(
                    "rocke_attn_dense_bwd_"
                ), record["id"]
        for refused in record["declined"]:
            if refused["family"] == 1:
                # the dense candidate's own verdict (hipdnn.engine_dense_verdict)
                assert refused["reason"].split(":")[0] in (
                    "DENSE_UNPLANNABLE",
                    "DENSE_PREP",
                    "DENSE_WORKSPACE",
                    "DENSE_PERSISTENT",
                    "DENSE_SPLIT_DQ",
                ), refused
                continue
            assert refused["reason"] in (
                "thd_pick_only",
                "tuned_class",
                "head_pack_group",
            )
        # A THD graph keeps the engine's own pick (no trained ranker has seen THD).
        if pick_main["attention_general_bwd.main.seq_mode"] == 1:
            assert not record["alternates"], record["id"]
    # each dense launch has one ABI, whatever the shape
    assert all(len(sizes) == 1 for sizes in dense_abi.values()), dense_abi


def test_constants_headers_are_current(rocke_sources):
    sys.path.insert(0, str(TOOLS))
    try:
        from general_bwd_constants import find_clang_format
    finally:
        sys.path.remove(str(TOOLS))
    binary = find_clang_format()
    if binary is None:
        pytest.fail(_NO_CLANG_FORMAT)
    r = _run(
        "general_bwd_constants.py",
        "--out-dir",
        PACKS,
        "--check",
        "--clang-format",
        binary,
    )
    assert r.returncode == 0, r.stderr


def test_gpu_cases_header_is_current(rocke_sources):
    _require_artifacts()
    sys.path.insert(0, str(TOOLS))
    try:
        from general_bwd_constants import find_clang_format
    finally:
        sys.path.remove(str(TOOLS))
    binary = find_clang_format()
    if binary is None:
        pytest.fail(_NO_CLANG_FORMAT)
    r = _run(
        "general_bwd_gpu_cases.py",
        "--out-dir",
        HKP / "src" / "integration_tests" / "kernel_ingestor_engine",
        "--check",
        "--clang-format",
        binary,
    )
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize(
    "field, value",
    [("xcdChunk", 4), ("dkvSink", "slices")],
    ids=["xcd_chunk", "dkv_sink"],
)
def test_tuned_record_refuses_a_knob_the_engine_cannot_honour(
    rocke_sources, field, value
):
    sys.path.insert(0, str(TOOLS))
    try:
        from general_bwd_constants import _check_tuned_record
    finally:
        sys.path.remove(str(TOOLS))
    record = {"key": "k", "id": 0, "xcdChunk": 0, "dkvSink": "atomic"}
    _check_tuned_record(record, [])
    with pytest.raises(AssertionError):
        _check_tuned_record({**record, field: value}, [])


@pytest.mark.parametrize("arch", ARCHES)
def test_corpus_shape(arch):
    meta, entries = _corpus(arch)
    assert meta["arch"] == arch and meta["mode"] == "subset"
    assert len(entries) == meta["entries"]
    assert (FIXTURES / f"corpus_{arch}.jsonl").stat().st_size <= MAX_BYTES
    ids = [e["id"] for e in entries]
    assert len(ids) == len(set(ids))
    codes = {}
    for e in entries:
        codes[e["expect"]["code"]] = codes.get(e["expect"]["code"], 0) + 1
        assert e["arch"] == arch and e["num_cus"] > 0
    assert codes.get("OK", 0) > 0
    for code, n in codes.items():
        assert code == "OK" or n >= 10, (code, n)
    assert not set(meta["unreachable"]) & set(codes)
    # every accepted plan launches prep then main, and dQ next
    for e in entries:
        if e["expect"]["code"] != "OK":
            continue
        launches = [(x["slot"], x["launch"]) for x in e["expect"]["launches"]]
        assert launches[:3] == [("prep", ""), ("main", "main"), ("main", "dq")], e["id"]
        assert set(launches[3:]) <= {("main", "convert_dk"), ("main", "convert_dv")}


@pytest.mark.parametrize("arch", ARCHES)
def test_corpus_kernels_are_catalog_kernels(arch):
    """Every kernel a corpus plan launches is a kernel the catalog header ships."""
    catalog = (PACKS / "AttentionGeneralBwdCatalog.generated.hpp").read_text(
        encoding="utf-8"
    )
    _meta, entries = _corpus(arch)
    missing = set()
    for e in entries:
        if e["expect"]["code"] == "OK":
            for launch in e["expect"]["launches"]:
                if f'"{launch["kernel"]}"' not in catalog:
                    missing.add(launch["kernel"])
    assert not missing, sorted(missing)[:10]


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _bundle():
    """``(ued, {slot: kmd}, {pack: kdp})`` of the committed bundle."""
    ued = _json(BUNDLE / "attention_general_bwd.ued.json")
    kmds = {d["id"]: d for d in map(_json, BUNDLE.glob("*.kmd.json"))}
    slots = {s["name"]: kmds[s["metadata"]] for s in ued["slots"]}
    kdps = {}
    for path in [*BUNDLE.glob("*.kdp.json"), *BUNDLE.glob("artifacts/*.kdp.json")]:
        kdps[path.name[len("attention_general_bwd_") : -len(".kdp.json")]] = _json(path)
    return ued, slots, kdps


def _require_artifacts():
    """Skips when the bundle's DVC output (its KDPs) is not pulled
    (descriptors/README.md: a build without a `dvc pull` still runs its tests)."""
    if not any((BUNDLE / "artifacts").glob("*.kdp.json")):
        pytest.skip(
            f"{BUNDLE.name} KDPs not pulled; run: "
            f"dvc pull -r ingestor {BUNDLE / 'artifacts.dvc'}"
        )


def _launch_sources(kernel):
    return kernel.get("sources") or {"": kernel["kernel_source"]}


@pytest.fixture(scope="module")
def generator_deps(rocke_sources):
    probe = _run("-c", "import yaml, jinja2")
    if probe.returncode != 0:
        pytest.fail(f"IngestorGenerator needs PyYAML and Jinja2: {probe.stderr[-200:]}")


def test_catalog_config_and_descriptors_are_current(generator_deps):
    """The config and the bundle regenerate byte for byte (ids reused) and pass
    the structural variant-set gate. Regenerating reads the shipped KDPs, so a build
    without the DVC pull skips it, as the module's other KDP tests do."""
    _require_artifacts()
    r = _run("general_bwd_catalog.py", "--check", "--generate", "--verify")
    assert r.returncode == 0, r.stdout + r.stderr


def test_descriptor_compare_ignores_line_endings(tmp_path):
    """A CRLF checkout of the bundle is current; a changed value is still stale."""
    sys.path.insert(0, str(TOOLS))
    try:
        from general_bwd_catalog import stale_files
    finally:
        sys.path.remove(str(TOOLS))
    generated, bundle = tmp_path / "generated", tmp_path / "bundle"
    generated.mkdir()
    bundle.mkdir()
    (generated / "a.json").write_bytes(b'{\n  "x": 1\n}\n')
    (bundle / "a.json").write_bytes(b'{\r\n  "x": 1\r\n}\r\n')
    assert stale_files(generated, bundle) == []
    (bundle / "a.json").write_bytes(b'{\r\n  "x": 2\r\n}\r\n')
    assert stale_files(generated, bundle) == ["a.json"]


def test_launch_surface_profile_checks():
    """Every surface of the launch-surface profile names real files, symbols and KMD
    fields."""
    if _run("-c", "import yaml").returncode != 0:
        pytest.fail("tools/launch_surface.py needs PyYAML")
    generator = HKP.parents[1] / "projects" / "hipdnn" / "tools" / "IngestorGenerator"
    r = _run(
        generator / "tools" / "launch_surface.py",
        generator / "configs" / "attention_general_bwd.profile.yaml",
        "--check",
    )
    assert r.returncode == 0, r.stdout + r.stderr


def test_bundle_shape():
    _require_artifacts()
    ued, slots, kdps = _bundle()
    assert ued["version"] == "1.1" and ued["name"] == "hipkernel:AttentionGeneralBwd"
    assert ued["sdk_version"] == "1.4.0" and ued["shared_workspace"] == "ws.bytes"
    assert [s["name"] for s in ued["slots"]] == ["prep", "main"]
    expected = {
        "prep_gfx942": ("prep", "gfx942"),
        "prep_gfx950": ("prep", "gfx950"),
        "main_gfx942": ("main", "gfx942"),
        "main_gfx950": ("main", "gfx950"),
        "main_splitdq_gfx950": ("main", "gfx950"),
        # the dense overlay's kernels, in packs of their own in the same slot
        "dense_gfx942": ("main", "gfx942"),
        "dense_gfx950": ("main", "gfx950"),
    }
    assert {p: (k["slot"], k["arch"][0]) for p, k in kdps.items()} == expected
    for pack, kdp in kdps.items():
        assert kdp["version"] == "1.1" and kdp["arch"] == [expected[pack][1]]
        assert kdp["engine"] == ued["id"]
        assert 0 < len(kdp["kernelDescriptors"]) <= 1000, pack
        consumer = kdp["provenance"]["specialization_contract"]["consumers"][0]
        assert consumer["kmd_id"] == slots[kdp["slot"]]["id"]
        for kernel in kdp["kernelDescriptors"]:
            if kdp["slot"] == "prep":
                assert "kernel_source" in kernel and "sources" not in kernel
            else:
                assert list(kernel["sources"]) == [
                    "main",
                    "dq",
                    "convert_dk",
                    "convert_dv",
                ]
                split = kernel["metadata"]["dq_mode"] == "split"
                assert split == (pack == "main_splitdq_gfx950"), kernel["name"]
                dq = kernel["sources"]["dq"]["builder"]
                assert dq == (
                    "build_attn_bwd_dq" if split else "build_attn_bwd_convert"
                )


def _rocke_path():
    for sub in ("rocke/platform/python", "rocke/library"):
        if str(HKP / sub) not in sys.path:
            sys.path.insert(0, str(HKP / sub))


def _hydrate(source):
    import importlib

    from hkp_pack.rocke_compile import (
        _module_from_source,
        _resolve_spec_class,
        build_spec,
    )

    module = importlib.import_module(_module_from_source(source["source"]))
    builder = getattr(module, source["builder"])
    return build_spec(_resolve_spec_class(module, builder), source["spec"]), builder


def _symbol(spec, builder):
    stage = {
        "build_attn_bwd_main": "main",
        "build_attn_bwd_prep": "prep",
        "build_attn_bwd_convert": "convert",
    }.get(builder.__name__)
    return spec.kernel_name() if stage is None else spec.kernel_name(stage)


@pytest.fixture(scope="module")
def hydrated(rocke_sources):
    """``{pack: [(kernel, {launch: (spec, builder)})]}`` of the committed bundle."""
    _require_artifacts()
    _rocke_path()
    os.environ.setdefault("ROCKE_BACKEND", "python")
    _ued, _slots, kdps = _bundle()
    return {
        pack: [
            (k, {n: _hydrate(s) for n, s in _launch_sources(k).items()})
            for k in kdp["kernelDescriptors"]
        ]
        for pack, kdp in kdps.items()
    }


def test_every_launch_passes_its_builders_support_predicate(hydrated):
    """What hkp_pack checks before it builds a launch: the builder's module has a
    spec-first support predicate, and it accepts the launch's spec on the pack's
    arch. hkp_pack refuses a builder without one, which only a build would show."""
    import importlib

    from hkp_pack.rocke_compile import _check_support_predicate, _module_from_source

    _ued, _slots, kdps = _bundle()
    checked = 0
    for pack, kernels in hydrated.items():
        (arch,) = kdps[pack]["arch"]
        for kernel, launches in kernels:
            sources = _launch_sources(kernel)
            for name, (spec, builder) in launches.items():
                module = importlib.import_module(
                    _module_from_source(sources[name]["source"])
                )
                _check_support_predicate(module, builder.__name__, spec, arch)
                checked += 1
    assert checked


def test_bound_fields_agree_with_the_hydrated_specs(hydrated):
    """What hkp_pack checks at pack time, without compiling: every bound KMD field
    of every kernel is observed off each launch's hydrated spec and agrees."""
    from hkp_pack import agreement

    _ued, slots, kdps = _bundle()
    for pack, kernels in hydrated.items():
        kmd = slots[kdps[pack]["slot"]]
        consumer = kdps[pack]["provenance"]["specialization_contract"]["consumers"][0]
        agreement.validate_consumer(consumer, kmd)
        request = agreement.observation_request(consumer, kmd)
        requests = {agreement.digest(request): request}
        for kernel, launches in kernels:
            observed = {
                name: agreement.observe(
                    spec,
                    builder,
                    requests,
                    agreement.OriginObserver(),
                    tolerate_missing=True,
                )
                for name, (spec, builder) in launches.items()
            }
            if "sources" in kernel:
                agreement.compare_launches(consumer, kmd, kernel["metadata"], observed)
            else:
                agreement.compare(consumer, kmd, kernel["metadata"], observed[""])


def _encoded(metadata, prefix, fields, arch):
    from dispatch.attention_bwd import hipdnn as H

    ids = {s: i for i, _k, s in H.tuned_keys(arch)}
    out = {}
    for f in fields:
        v = metadata[f]
        if f == "dtype":
            v = v.lower()
        if f == "tuning_key":
            out[f"{prefix}.{f}"] = ids.get(v, 0) if v else 0
        elif f in H.ENCODINGS:
            out[f"{prefix}.{f}"] = H.ENCODINGS[f][v]
        else:
            out[f"{prefix}.{f}"] = int(v)
    return out


@pytest.mark.parametrize("arch", ARCHES)
def test_corpus_plans_select_one_kernel_per_slot(hydrated, arch):
    """Every accepted corpus plan's class tokens select exactly one prep and one
    main kernel of the arch's packs, and those kernels' launches are the plan's
    kernel symbols."""
    from dispatch.attention_bwd import hipdnn as H

    prep_prefix, main_prefix = (
        "attention_general_bwd.prep",
        "attention_general_bwd.main",
    )
    index = {"prep": {}, "main": {}}
    for pack, kernels in hydrated.items():
        slot = "prep" if pack.startswith("prep_") else "main"
        if not pack.endswith(arch):
            continue
        prefix, fields = (
            (prep_prefix, H.PREP_TOKENS)
            if slot == "prep"
            else (main_prefix, H.MAIN_TOKENS)
        )
        for kernel, launches in kernels:
            key = tuple(
                sorted(_encoded(kernel["metadata"], prefix, fields, arch).items())
            )
            assert key not in index[slot], kernel["name"]
            index[slot][key] = {n: _symbol(*sb) for n, sb in launches.items()}
    _meta, entries = _corpus(arch)
    served = 0
    for e in entries:
        if e["expect"]["code"] != "OK":
            continue
        tokens = e["expect"]["tokens"]
        picked = {}
        for slot, prefix in (("prep", prep_prefix), ("main", main_prefix)):
            key = tuple(
                sorted((k, v) for k, v in tokens.items() if k.startswith(prefix + "."))
            )
            assert key in index[slot], (e["id"], slot)
            picked[slot] = index[slot][key]
        for launch in e["expect"]["launches"]:
            symbols = picked[launch["slot"]]
            assert symbols[launch["launch"]] == launch["kernel"], (
                e["id"],
                launch["launch"],
            )
        served += 1
    assert served > 0


# The main slot's int knobs restate the KMD's bool and string choices (a slot knob must be
# an int). The engine plans from the string fields while a ranker and a knob pin read the
# ints, so the shipped kernels must keep the two in step.


def _knob_mismatches(metadata, tuning_ids, static_scales):
    """What differs between one main kernel's int knobs and the fields they restate."""
    want = {
        "head_pack_on": int(metadata["head_pack"]),
        "lb_mirror_on": int(metadata["lb_mirror"]),
        "lb_interleave_on": int(metadata["lb_interleave"]),
        "worklist_on": int(metadata["main_worklist"]),
        "tuning_key_id": tuning_ids[metadata["tuning_key"]],
        "static_scale_id": static_scales.index(metadata["main_static_scale"]),
    }
    return [
        f"{knob}={metadata.get(knob)!r}, its source field says {value!r}"
        for knob, value in want.items()
        if metadata.get(knob) != value
    ]


def _shipped_main_kernels(arch):
    _require_artifacts()
    # Every pack of the main slot, the dense ones included. The general packs come first,
    # so the first kernel is a general one.
    packs = []
    for path in sorted((BUNDLE / "artifacts").glob("*.kdp.json")):
        kdp = _json(path)
        if kdp["slot"] == "main" and kdp["arch"] == [arch]:
            packs.append(("_dense_" in path.name, path.name, kdp))
    out = []
    for _dense, name, kdp in sorted(packs, key=lambda p: p[:2]):
        out += [(name, k) for k in kdp["kernelDescriptors"]]
    assert out, f"no main KDP for {arch}"
    return out


@pytest.fixture(scope="module")
def knob_sources(rocke_sources):
    sys.path.insert(0, str(TOOLS))
    try:
        import general_bwd_constants as constants
    finally:
        sys.path.remove(str(TOOLS))
    return constants


def _tuning_ids(constants, arch):
    ids = {"": 0}
    ids.update({text: key_id for key_id, _key, text in constants.H.tuned_keys(arch)})
    return ids


@pytest.mark.parametrize("arch", ARCHES)
def test_shipped_knob_ints_match_the_fields_they_restate(knob_sources, arch):
    """Every shipped main kernel's int knobs equal the KMD field each restates, and no two
    kernels a request can be offered together share a knob tuple (the bench keys a
    candidate by it). Those are the kernels of one class and, for the dense family, of one
    compiled shape and band: a dense kernel serves that request only."""
    ids = _tuning_ids(knob_sources, arch)
    scales = list(knob_sources.STATIC_SCALES)
    seen = {}
    for pack, kernel in _shipped_main_kernels(arch):
        meta = kernel["metadata"]
        assert not _knob_mismatches(meta, ids, scales), (
            pack,
            kernel["name"],
            _knob_mismatches(meta, ids, scales),
        )
        tuple_ = tuple(meta[k] for k in knob_sources.H.MAIN_KNOBS)
        cls = (
            pack,
            *(meta[f] for f in knob_sources.H.MAIN_PINNED_FIELDS),
            *(meta[f] for f in knob_sources.H.DENSE_SHAPE_FIELDS),
        )
        assert (cls, tuple_) not in seen, (kernel["name"], seen[(cls, tuple_)])
        seen[(cls, tuple_)] = kernel["name"]


@pytest.mark.parametrize(
    "field",
    [
        "head_pack_on",
        "lb_mirror_on",
        "lb_interleave_on",
        "worklist_on",
        "tuning_key_id",
        "static_scale_id",
    ],
)
def test_knob_check_fires_on_a_disagreeing_int(knob_sources, field):
    """The consistency check can fail: break one int of a shipped kernel in memory."""
    arch = "gfx950"
    ids = _tuning_ids(knob_sources, arch)
    scales = list(knob_sources.STATIC_SCALES)
    # Moving the int away from the field it restates is what the check must catch.
    _pack, kernel = _shipped_main_kernels(arch)[0]
    meta = dict(kernel["metadata"])
    assert not _knob_mismatches(meta, ids, scales)
    meta[field] = meta[field] + 1
    problems = _knob_mismatches(meta, ids, scales)
    assert len(problems) == 1 and problems[0].startswith(field), problems


def _generated_strings(name):
    """The strings of one `std::array<std::string_view, N> NAME` the engine reads."""
    text = (PACKS / "AttentionGeneralBwdConstants.generated.hpp").read_text(
        encoding="utf-8"
    )
    body = re.search(rf"\b{name} = \{{\{{(.*?)\}}\}};", text, re.S)
    assert body, f"{name} is not in the generated header"
    return tuple(re.findall(r'"([^"]*)"', body.group(1)))


def _import_tool(module):
    sys.path.insert(0, str(TOOLS))
    try:
        return importlib.import_module(module)
    finally:
        sys.path.remove(str(TOOLS))
        assert str(TOOLS) not in sys.path, (
            f"{module} left tools/ on sys.path: spawned pack workers would import "
            "tools/hkp_pack.py as the hkp_pack package"
        )


def test_the_pinned_class_and_knobs_have_one_source(knob_sources, rocke_sources):
    """rocKE's hipDNN adapter owns the pinned fields and the knob list; the generated
    header the engine compiles, the alternates tool and the catalog all read them, so a
    field added to the class cannot reach one home and miss another."""
    H = knob_sources.H
    assert _generated_strings("MAIN_TOKENS") == H.MAIN_TOKENS
    assert _generated_strings("MAIN_PINNED_FIELDS") == H.MAIN_PINNED_FIELDS
    assert _generated_strings("MAIN_KNOBS") == H.MAIN_KNOBS
    assert _import_tool("general_bwd_alternates").PINNED is H.MAIN_PINNED_FIELDS
    catalog = _import_tool("general_bwd_catalog")
    assert catalog.MAIN_KNOBS is H.MAIN_KNOBS
    assert tuple(name for name, _kind, _spec in catalog.MAIN_FIELDS) == H.MAIN_TOKENS


@pytest.mark.parametrize("arch", ARCHES)
def test_every_shipped_main_kernel_states_each_token_and_knob(knob_sources, arch):
    """The KMD of every shipped main kernel carries every token and knob the engine and
    the rankers read, so a field added to the generated lists cannot ship unstated."""
    H = knob_sources.H
    for pack, kernel in _shipped_main_kernels(arch):
        missing = [
            k for k in (*H.MAIN_TOKENS, *H.MAIN_KNOBS) if k not in kernel["metadata"]
        ]
        assert not missing, (pack, kernel["name"], missing)


@pytest.mark.parametrize(
    "text, fails",
    [
        ("sort_kernel_catalog: {}\ntrained_catalog_sha256: {}\n", False),
        (
            "sort_kernel_catalog:\n  gfx942: [10c3f054-934d-4c8d-98ca-f8c9111c8009]\n"
            "trained_catalog_sha256:\n  gfx942: " + "a" * 64 + "\n",
            False,
        ),
        (
            "sort_kernel_catalog:\n  gfx942: [10c3f054-934d-4c8d-98ca-f8c9111c8009]\n"
            "trained_catalog_sha256: {}\n",
            True,
        ),
        (
            "sort_kernel_catalog: {}\ntrained_catalog_sha256:\n  gfx942: "
            + "a" * 64
            + "\n",
            True,
        ),
        (
            "sort_kernel_catalog:\n  gfx942: [10c3f054-934d-4c8d-98ca-f8c9111c8009]\n"
            "trained_catalog_sha256:\n  gfx950: " + "a" * 64 + "\n",
            True,
        ),
    ],
    ids=["empty", "bound-and-gated", "no-fingerprint", "no-binding", "arch-mismatch"],
)
def test_trained_rankers_file_binds_an_arch_only_with_its_fingerprint(
    generator_deps, tmp_path, text, fails
):
    sys.path.insert(0, str(TOOLS))
    try:
        import general_bwd_catalog as catalog
    finally:
        sys.path.remove(str(TOOLS))
    path = tmp_path / "trained.yaml"
    path.write_text(text, encoding="utf-8")
    if fails:
        with pytest.raises(catalog.CatalogError):
            catalog.trained_rankers(path)
    else:
        assert bool(catalog.trained_rankers(path)) == ("gfx942" in text)


# --------------------------------------------------------------------------- dense rows
# The shipped dense rows are held by test_corpus_kernels_are_catalog_kernels and the shape
# tests above, as the general rows are. These check the generated C++ carries a dense row
# correctly against an injected table, so they do not depend on which keys are shipped.

_DENSE_KEY = (
    "gfx950",
    (4096, 4096, 64, 8, 128, "bf16", "bshd", "causal_tl", (-1, 0, False)),
)


@pytest.fixture
def injected_dense_row(knob_sources, monkeypatch):
    """One admissible tuned dense entry: the shipped gfx950 causal_tl entry
    without its `g_split`, so its dK / dV mode and workspace are the engine's
    own pick's. Yields that arch's catalog rows."""
    H, C = knob_sources.H, knob_sources.C
    from dispatch.attention_bwd import gfx950_tuning

    knobs = {
        k: v for k, v in gfx950_tuning.DENSE_TUNED[_DENSE_KEY].items() if k != "g_split"
    }
    table = {_DENSE_KEY: knobs}
    for mod in (H, C):
        monkeypatch.setattr(mod, "engine_dense_table", lambda: table, raising=True)
    monkeypatch.setattr(H, "_engine_dense_policy", H._engine_dense_policy.__wrapped__)
    C._catalog.cache_clear()
    yield C.catalog_rows("gfx950")
    C._catalog.cache_clear()


def test_a_dense_row_generates_its_family_shape_and_layout(
    knob_sources, injected_dense_row
):
    H = knob_sources.H
    dense = [r for r in injected_dense_row if r.family == H.DENSE_FAMILY]
    assert len(dense) == 1
    (row,) = dense
    init = knob_sources._row_init(row)
    _arch, key = _DENSE_KEY
    s_q, s_kv, h_q, h_k, _d, _dt, layout, _mask, _band = key
    assert "Family::DENSE" in init
    assert f"{s_q}, {s_kv}, {h_q}, {h_k}, Layout::{layout.upper()}" in init
    # the dense kernel's own symbol, and the general family's shared aux kernels
    assert row.kernels["main"].startswith("rocke_attn_dense_bwd_")
    assert row.kernels["prep"].startswith("rocke_attn_bwd_prep_")
    assert row.kernels["convert_dk"].startswith("rocke_attn_bwd_convert_")


def test_general_rows_generate_the_wildcard_shape(knob_sources, injected_dense_row):
    """A general kernel serves any shape of its class, so it states no shape."""
    H = knob_sources.H
    general = [r for r in injected_dense_row if r.family == H.GENERAL_FAMILY]
    assert general
    for row in general:
        init = knob_sources._row_init(row)
        assert "Family::GENERAL" in init
        assert "0, 0, 0, 0, Layout::NONE" in init
