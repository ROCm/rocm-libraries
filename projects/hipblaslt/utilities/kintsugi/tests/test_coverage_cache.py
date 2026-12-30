# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The on-disk cache of coverage.matrix and coverage.variant_rows, with fake probes. CPU only."""

import json
from pathlib import Path

import pytest
from kintsugi.advisor.zeroshot import coverage, provenance

ARCH = "gfxX"
LABELS = {"a->a/a": {"key": ["A"] * 4}, "b->b/b": {"key": ["B"] * 4}}
REAL_SOURCE_DIGEST = coverage.source_digest
REAL_GENERATOR_DIGEST = coverage.generator_digest


@pytest.fixture
def fake(tmp_path, monkeypatch):
    calls = {"probe": 0, "variants": 0}
    caps = {"value": {"HasX": True}}

    def probe(arch, label, layout="NN"):
        calls["probe"] += 1
        return {
            "type": label,
            "layout": layout,
            "key": LABELS[label]["key"],
            "status": "excluded",
            "served": False,
            "reason": "rule",
            "refusals": {"[16, 16, 4]": ("isa", "refused")},
        }

    def variants(arch, rows):
        calls["variants"] += 1
        return [
            {
                "type": r["type"],
                "variant": "v",
                "class": "c",
                "layouts": {"NN": "refused"},
                "reasons": {"NN": "r"},
                "status": "refused",
            }
            for r in rows
        ]

    monkeypatch.setattr(coverage, "preflight", lambda arch: None)
    monkeypatch.setattr(coverage, "candidates", lambda: LABELS)
    monkeypatch.setattr(coverage, "probe", probe)
    monkeypatch.setattr(coverage, "layouts", lambda label: ("NN", "NT"))
    monkeypatch.setattr(coverage, "_same_kernel", lambda *args: None)
    monkeypatch.setattr(coverage, "variants", variants)
    monkeypatch.setattr(coverage, "asm_caps", lambda arch: caps["value"])
    monkeypatch.setattr(coverage, "fp8_encodings", lambda arch: frozenset({"OCP"}))
    monkeypatch.setattr(coverage, "scorer_digest", lambda arch: caps.get("scorer", "s"))
    monkeypatch.setattr(coverage, "generator_digest", lambda: caps.get("generator", "g"))
    monkeypatch.setattr(coverage, "source_digest", lambda: caps.get("source", "k"))
    real = coverage.profile_digest

    def profile(arch):
        return caps["profile"] if "profile" in caps else real(arch)

    monkeypatch.setattr(coverage, "profile_digest", profile)
    monkeypatch.setattr(coverage, "_MATRIX", {})
    monkeypatch.setattr(coverage, "_VARIANTS", {})
    monkeypatch.setattr(coverage, "CACHE_DIR", None)
    monkeypatch.setattr(coverage, "_CACHE_DIR_SET", False)
    monkeypatch.delenv(coverage.CACHE_ENV, raising=False)
    cache = tmp_path / "cache"
    coverage.set_cache_dir(cache)
    return calls, caps, cache


def files(cache, kind="matrix"):
    return sorted(cache.glob(f"{kind}-*.json")) if cache.exists() else []


def rewrite(path, edit, sign=True):
    """Apply ``edit`` to the cached record; ``sign`` keeps its payload digest in step."""
    record = json.loads(path.read_text())
    record = edit(record) or record
    if sign:
        record["rows_sha256"] = coverage._payload_digest(record["rows"])
    path.write_text(json.dumps(record))


def test_first_call_writes_and_second_call_hits(fake, monkeypatch):
    calls, _, cache = fake
    first = coverage.matrix(ARCH)
    assert calls["probe"] == 4 and len(files(cache)) == 1
    record = json.loads(files(cache)[0].read_text())
    assert record["schema"] == coverage.CACHE_SCHEMA and record["kind"] == "matrix"
    assert record["key"] == {
        "arch": ARCH,
        "toolchain": coverage.toolchain_digest(ARCH),
        "generator": "g",
        "source": "k",
        "scorer": "s",
        "profile": coverage.profile_digest(ARCH),
    }
    assert record["rows_sha256"] == coverage._payload_digest(record["rows"])
    monkeypatch.setattr(coverage, "_MATRIX", {})
    second = coverage.matrix(ARCH)
    assert calls["probe"] == 4
    assert second == first  # tuples survive the round trip
    assert second[0]["refusals"]["[16, 16, 4]"] == ("isa", "refused")


@pytest.mark.parametrize("part", ["scorer", "generator", "source", "profile"])
def test_a_changed_dependency_misses(fake, monkeypatch, part):
    calls, caps, cache = fake
    coverage.matrix(ARCH)
    caps[part] = "other"  # the assembler facts stay the same
    monkeypatch.setattr(coverage, "_MATRIX", {})
    coverage.matrix(ARCH)
    assert calls["probe"] == 8 and len(files(cache)) == 2


def test_changed_toolchain_misses(fake, monkeypatch):
    calls, caps, cache = fake
    coverage.matrix(ARCH)
    caps["value"] = {"HasX": False}
    monkeypatch.setattr(coverage, "_MATRIX", {})
    coverage.matrix(ARCH)
    assert calls["probe"] == 8 and len(files(cache)) == 2


@pytest.mark.parametrize("part", ["generator", "source", "scorer"])
def test_a_dependency_without_a_digest_disables_the_cache(fake, monkeypatch, part):
    calls, caps, cache = fake
    monkeypatch.setattr(coverage, f"{part}_digest", lambda *arch: None)
    first = coverage.matrix(ARCH)
    monkeypatch.setattr(coverage, "_MATRIX", {})
    assert coverage.matrix(ARCH) == first
    assert calls["probe"] == 8 and not files(cache)


def test_memo_wins_without_touching_disk(fake, monkeypatch):
    _, _, cache = fake
    monkeypatch.setattr(coverage, "_MATRIX", {ARCH: ["memo"]})
    assert coverage.matrix(ARCH) == ["memo"]
    assert not files(cache)


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda r: "{not json",
        lambda r: json.dumps(dict(r, schema="kintsugi.coverage-cache/1")),
        lambda r: json.dumps({k: v for k, v in r.items() if k != "rows_sha256"}),
        lambda r: json.dumps(dict(r, kind="variants")),
        lambda r: json.dumps(dict(r, key=dict(r["key"], source="x"))),
        lambda r: json.dumps(dict(r, rows=[1, 2])),
        lambda r: json.dumps(dict(r, rows={"__items__": [[[1], 2]]})),
        lambda r: "[]",  # JSON, and not a record
        lambda r: json.dumps({k: v for k, v in r.items() if k != "rows"}),
    ],
)
def test_bad_file_recomputes_and_overwrites(fake, monkeypatch, corrupt):
    calls, _, cache = fake
    first = coverage.matrix(ARCH)
    (path,) = files(cache)
    path.write_text(corrupt(json.loads(path.read_text())))
    monkeypatch.setattr(coverage, "_MATRIX", {})
    assert coverage.matrix(ARCH) == first
    assert calls["probe"] == 8
    assert json.loads(path.read_text())["schema"] == coverage.CACHE_SCHEMA


def _drop_label(record):
    del record["rows"][1]


def _drop_layout(record):
    del record["rows"][0]["layouts"]["NT"]


def _swap_labels(record):
    record["rows"].reverse()


def _unknown_status(record):
    record["rows"][0]["layouts"]["NT"]["status"] = "fine"


def _claim_served(record):
    record["rows"][0].update(status="served", served=True)


def _other_key(record):
    record["rows"][0]["key"] = ["B"] * 4


def _extra_verdict_field(record):
    record["rows"][0]["layouts"]["NN"]["served"] = True


def _not_rows(record):
    record["rows"] = [1, 2]


def _not_a_list(record):
    record["rows"] = {"rows": record["rows"]}


def _unhashable_key(record):
    record["rows"] = {"__items__": [[[1], 2]]}  # decodes to a mapping keyed by a list


@pytest.mark.parametrize(
    "edit",
    [
        _drop_label,
        _drop_layout,
        _swap_labels,
        _unknown_status,
        _claim_served,
        _other_key,
        _extra_verdict_field,
        _not_rows,
        _not_a_list,
        _unhashable_key,
    ],
)
def test_an_incomplete_or_inconsistent_payload_is_recomputed(fake, monkeypatch, edit):
    """Key, schema and payload digest are intact, so only the shape check can refuse it."""
    calls, _, cache = fake
    first = coverage.matrix(ARCH)
    (path,) = files(cache)
    rewrite(path, edit)
    monkeypatch.setattr(coverage, "_MATRIX", {})
    assert coverage.matrix(ARCH) == first
    assert calls["probe"] == 8 and len(first) == len(LABELS)
    assert coverage._decode(json.loads(path.read_text())["rows"]) == first


def test_a_payload_that_does_not_match_its_digest_misses(fake, monkeypatch):
    calls, _, cache = fake
    first = coverage.matrix(ARCH)
    (path,) = files(cache)

    def reword(record):  # still a well-formed matrix
        row = record["rows"][0]
        row["reason"] = "edited"
        for verdict in row["layouts"].values():
            verdict["reason"] = "edited"

    rewrite(path, reword, sign=False)
    monkeypatch.setattr(coverage, "_MATRIX", {})
    assert coverage.matrix(ARCH) == first and calls["probe"] == 8
    rewrite(path, reword)  # the same edit with a matching digest is a hit
    monkeypatch.setattr(coverage, "_MATRIX", {})
    assert coverage.matrix(ARCH)[0]["reason"] == "edited" and calls["probe"] == 8


def test_variant_rows_are_cached_separately(fake, monkeypatch):
    calls, _, cache = fake
    first = coverage.variant_rows(ARCH)
    assert calls["variants"] == 1 and len(files(cache, "variants")) == 1
    assert json.loads(files(cache, "variants")[0].read_text())["kind"] == "variants"
    monkeypatch.setattr(coverage, "_MATRIX", {})
    monkeypatch.setattr(coverage, "_VARIANTS", {})
    assert coverage.variant_rows(ARCH) == first
    assert calls["variants"] == 1 and calls["probe"] == 4


def test_variant_rows_are_cached_for_the_owners_that_listed_them(fake, monkeypatch):
    from kintsugi.advisor.zeroshot import axes

    calls, _, cache = fake
    monkeypatch.setattr(axes, "OWNERS", {})  # no MX stage report is registered
    first = coverage.variant_rows(ARCH)
    monkeypatch.setattr(axes, "OWNERS", {"mx": lambda label, layout: []})
    assert coverage.variant_rows(ARCH) == first
    assert calls["variants"] == 2 and len(files(cache, "variants")) == 2
    monkeypatch.setattr(axes, "OWNERS", {})
    assert coverage.variant_rows(ARCH) == first and calls["variants"] == 2  # the first file


def _unknown_type(record):
    record["rows"][0]["type"] = "c->c/c"


def _missing_field(record):
    del record["rows"][0]["class"]


def _missing_reason(record):
    record["rows"][0]["reasons"]["NN"] = ""


def _missing_reasons(record):
    del record["rows"][0]["reasons"]


def _unknown_variant_status(record):
    record["rows"][0]["layouts"]["NN"] = "served"


def _unknown_aggregate_status(record):
    record["rows"][0]["status"] = "served"  # the layout verdicts stay valid


def _wrong_aggregate_status(record):
    record["rows"][0]["status"] = "scoped"  # a status, but not the one of the layouts


def _unknown_layout(record):
    record["rows"][0].update(layouts={"TT": "refused"}, reasons={"TT": "r"})


def _listed_twice(record):
    record["rows"].append(dict(record["rows"][0]))


def _matrix_payload(record):
    record["rows"] = [{"type": label} for label in LABELS]


@pytest.mark.parametrize(
    "edit",
    [
        _unknown_type,
        _missing_field,
        _missing_reason,
        _missing_reasons,
        _unknown_variant_status,
        _unknown_aggregate_status,
        _wrong_aggregate_status,
        _unknown_layout,
        _listed_twice,
        _matrix_payload,
        _not_a_list,
    ],
)
def test_malformed_variant_rows_are_recomputed(fake, monkeypatch, edit):
    calls, _, cache = fake
    first = coverage.variant_rows(ARCH)
    (path,) = files(cache, "variants")
    rewrite(path, edit)
    monkeypatch.setattr(coverage, "_VARIANTS", {})
    assert coverage.variant_rows(ARCH) == first and calls["variants"] == 2


@pytest.mark.parametrize(
    "note, cached",
    [
        # Keys JSON cannot hold, one of them the tag of a tuple, are stored as items.
        ({(16, 16, 4): ("isa", "refused"), "__tuple__": [1]}, True),
        (Path("kernel.s"), False),  # no JSON form
        (float("nan"), False),  # read back, it would not equal what was computed
    ],
    ids=["keys that are not text", "a path", "not a number"],
)
def test_rows_are_cached_only_if_a_hit_would_equal_them(fake, monkeypatch, note, cached):
    calls, _, cache = fake
    plain = coverage.probe
    monkeypatch.setattr(coverage, "probe", lambda *args: dict(plain(*args), note=note))
    first = coverage.matrix(ARCH)
    assert first[0]["note"] is note and len(files(cache)) == int(cached)
    monkeypatch.setattr(coverage, "_MATRIX", {})
    # Never an error and never other rows. It is a hit, or the enumeration again.
    assert coverage.matrix(ARCH) == first and calls["probe"] == (4 if cached else 8)


def test_an_unusable_cache_directory_costs_only_the_enumeration(fake, monkeypatch, tmp_path):
    calls, _, _ = fake
    (tmp_path / "taken").write_text("a file where the directory would be")
    coverage.set_cache_dir(tmp_path / "taken" / "cache")
    first = coverage.matrix(ARCH)
    monkeypatch.setattr(coverage, "_MATRIX", {})
    assert coverage.matrix(ARCH) == first and calls["probe"] == 8
    assert (tmp_path / "taken").read_text() == "a file where the directory would be"


def test_disabled_cache_writes_nothing(fake, monkeypatch, tmp_path):
    calls, _, cache = fake
    coverage.set_cache_dir(None)
    monkeypatch.setenv(coverage.CACHE_ENV, str(tmp_path / "env"))
    coverage.matrix(ARCH)
    assert calls["probe"] == 4
    assert not list(tmp_path.rglob("*.json"))


def test_env_names_the_cache_when_not_set(fake, monkeypatch, tmp_path):
    monkeypatch.setattr(coverage, "CACHE_DIR", None)
    monkeypatch.setattr(coverage, "_CACHE_DIR_SET", False)
    monkeypatch.setenv(coverage.CACHE_ENV, str(tmp_path / "env"))
    coverage.matrix(ARCH)
    assert files(tmp_path / "env")


def test_cli_option_sets_the_cache_dir(fake, monkeypatch, tmp_path):
    monkeypatch.setattr(coverage, "report", lambda *a, **k: (_ for _ in ()).throw(OSError("x")))
    assert coverage.main(["--arch", ARCH, "--coverage-cache", str(tmp_path / "cli")]) == 2
    assert coverage._cache_dir() == tmp_path / "cli"


# --- the digests themselves ------------------------------------------------------------------


def test_the_source_digest_is_the_provenance_one(monkeypatch):
    digest = REAL_SOURCE_DIGEST.__wrapped__
    assert digest() == provenance.sources()["sha256"]
    monkeypatch.setattr(provenance, "sources", lambda: provenance.unavailable("unreadable"))
    assert digest() is None


def test_the_scorer_digest_is_its_module_or_says_why_not(tmp_path, monkeypatch):
    from kintsugi.advisor.zeroshot import scoring

    module = tmp_path / "scorer.so"
    module.write_bytes(b"scorer")
    found = {"module": str(module)}
    monkeypatch.setattr(scoring, "probe_native", lambda executable=None, *, arch: found)
    assert coverage.scorer_digest(ARCH) == provenance.sha256_file(module)
    found["module"] = str(tmp_path / "missing.so")
    assert coverage.scorer_digest(ARCH) is None  # unreadable, so no key and no cache
    found["module"] = None
    assert coverage.scorer_digest(ARCH) == "unavailable"


def test_the_profile_digest_is_what_the_scorer_probe_says_of_the_architecture(monkeypatch):
    from kintsugi.advisor.zeroshot import scoring

    profile = {"status": "ok", "device": {"N_CU": 80}, "policy": {"StreamK": 3}}
    said = {"available": True, "detail": "", "module": "/a.so", "device_profile": profile}

    def digest(**changes):
        answer = dict(said, **changes)
        monkeypatch.setattr(scoring, "probe_native", lambda executable=None, *, arch: answer)
        return coverage.profile_digest(ARCH)

    first = digest()
    assert len(first) == 64 and digest() == first
    assert digest(module="/b.so") == first  # the scorer digest's part of the key, not this one's
    others = [
        digest(available=False),
        digest(detail="no profile of the architecture"),
        digest(device_profile=dict(profile, status="unknown")),
        digest(device_profile=dict(profile, device={"N_CU": 64})),
        digest(device_profile=dict(profile, policy={"StreamK": 0})),
        digest(device_profile=None),  # no profile at all is a key too
    ]
    assert len({first, *others}) == 1 + len(others) and all(len(d) == 64 for d in others)


def test_the_generator_digest_follows_the_generator_and_its_helpers(monkeypatch):
    catalog = pytest.importorskip("tensilelite.Kintsugi.space.catalog")
    digest = REAL_GENERATOR_DIGEST.__wrapped__
    first = digest()
    assert len(first) == 64 and digest() == first
    monkeypatch.setattr(catalog, "generator_fingerprint", lambda: "0" * 64)
    changed = digest()
    assert changed != first
    real = coverage._tree_digest
    monkeypatch.setattr(coverage, "_tree_digest", lambda root, patterns: real(root, ("*.json",)))
    assert digest() not in (first, changed)

    def unreadable():
        raise OSError("gone")

    monkeypatch.setattr(catalog, "generator_fingerprint", unreadable)
    assert digest() is None


def test_tree_digest_names_and_hashes_files_outside_tests(tmp_path):
    (tmp_path / "pkg" / "tests").mkdir(parents=True)
    (tmp_path / "pkg" / "a.py").write_text("x = 1\n")
    (tmp_path / "pkg" / "tests" / "t.py").write_text("y = 1\n")
    first = coverage._tree_digest(tmp_path / "pkg", ("*.py",))
    (tmp_path / "pkg" / "tests" / "t.py").write_text("y = 2\n")
    assert coverage._tree_digest(tmp_path / "pkg", ("*.py",)) == first
    (tmp_path / "pkg" / "a.py").write_text("x = 2\n")
    edited = coverage._tree_digest(tmp_path / "pkg", ("*.py",))
    (tmp_path / "pkg" / "a.py").rename(tmp_path / "pkg" / "b.py")
    assert len({first, edited, coverage._tree_digest(tmp_path / "pkg", ("*.py",))}) == 3
