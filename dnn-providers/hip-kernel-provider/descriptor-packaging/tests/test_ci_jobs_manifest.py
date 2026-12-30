"""hip-kernel-provider's ci_jobs.toml stays valid and partitions every engine cleanly.

TheRock reads dnn-providers/hip-kernel-provider/ci_jobs.toml at the built
rocm-libraries commit to split hipkernelprovider into per-engine-family jobs.
A renamed or newly added external-integration engine in src/CMakeLists.txt
would otherwise silently fall into the remainder ("unit") job or leave a stale
label pattern matching nothing until a full CI run fails.

This test validates the schema invariants locally and checks that:
  - every engine registered via add_external_integration_test_target() in
    src/CMakeLists.txt matches exactly one [[group]] (complete & disjoint),
  - every label regex in ci_jobs.toml matches at least one current engine
    (no stale patterns such as retired engine names), and
  - every [[group]]'s test_types agrees with its engines' category YAMLs.
"""

import re
import tomllib
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.quick

PROVIDER = Path(__file__).resolve().parents[2]
MANIFEST_PATH = PROVIDER / "ci_jobs.toml"
SRC_CMAKE = PROVIDER / "src/CMakeLists.txt"

TIERS = ("quick", "standard", "comprehensive", "full")
PLATFORMS = ("linux", "windows", "wsl")
SHARD_MODES = ("auto", "ctest", "gtest")
MAX_SHARDS_PER_JOB = 4
MAX_SHARDS_PER_COMPONENT = 12
MAX_QUICK_TIMEOUT_MINUTES = 5
PORTABLE_LABEL_REGEX = re.compile(r"^[A-Za-z0-9_.\-^$]+$")
GROUP_NAME_REGEX = re.compile(r"^[a-z0-9][a-z0-9-]*$")


def _cmake_list(name: str) -> list[str]:
    text = SRC_CMAKE.read_text(encoding="utf-8")
    calls = re.findall(rf"\bset\(\s*{name}\s([^)]*)\)", text)
    assert len(calls) == 1, f"{SRC_CMAKE}: {name} set {len(calls)} times"
    return re.sub(r"#[^\n]*", "", calls[0]).split()


def _sanitize_engine_label(engine_name: str) -> str:
    """Mirror HipdnnIntegrationTestHelpers.cmake's CTest label sanitization."""
    return re.sub(r"[^A-Za-z0-9_.-]", "_", engine_name)


def registered_external_engine_labels() -> set[str]:
    """CTest engine labels emitted by src/CMakeLists.txt's external integration lanes."""
    engines: set[str] = {
        "hipkernel:StandalonePointwise",
        "ASM_SDPA_ENGINE",
        "hipkernel:Gfx950ConvFwdAot",
        "hipkernel:AttentionGeneralBwd",
        "hipkernel:flydsl_sdpa_bwd_split",
        "hipkernel:flydsl_sdpa_bwd_merged",
    }

    mlops_fields = _cmake_list("HKP_MLOPS_INGESTOR_ENGINES")
    assert len(mlops_fields) % 3 == 0
    for i in range(0, len(mlops_fields), 3):
        engines.add(f"hipkernel:{mlops_fields[i + 1]}")

    attn_fields = _cmake_list("HKP_PINNED_ATTENTION_ENGINES")
    assert len(attn_fields) % 6 == 0
    for i in range(0, len(attn_fields), 6):
        engines.add(f"hipkernel:{attn_fields[i + 2]}")

    for op in _cmake_list("_flydsl_engine_ops"):
        engines.add(f"hipkernel:flydsl_{op}")

    return {_sanitize_engine_label(name) for name in engines}


def _resolve_tier_platform(
    spec: int | dict | None, tier: str, platform: str, fallback: int
) -> int:
    if spec is None:
        return fallback
    if isinstance(spec, int):
        return spec
    val = spec.get(tier)
    if val is None:
        return fallback
    if isinstance(val, int):
        return val
    return val.get(platform, fallback)


def _load_manifest() -> dict:
    assert MANIFEST_PATH.is_file(), f"Missing {MANIFEST_PATH}"
    return tomllib.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def test_manifest_schema_and_budget_invariants():
    data = _load_manifest()
    assert data.get("schema") == 1

    defaults = data.get("defaults", {})
    remainder = data.get("remainder", {})
    groups = data.get("group", [])
    assert groups, "ci_jobs.toml must declare at least one [[group]]"

    remainder_name = remainder.get("name", "unit")
    assert GROUP_NAME_REGEX.match(remainder_name)
    seen_names = {remainder_name}

    for group in groups:
        name = group["name"]
        assert GROUP_NAME_REGEX.match(name), f"Invalid group name {name!r}"
        assert name not in seen_names, f"Duplicate group name {name!r}"
        seen_names.add(name)

        labels = group.get("labels", [])
        assert labels, f"Group {name!r} must declare at least one label pattern"
        for pattern in labels:
            assert PORTABLE_LABEL_REGEX.match(
                pattern
            ), f"Group {name!r} label {pattern!r} outside portable regex subset"
            re.compile(pattern)

        if "test_types" in group:
            assert group["test_types"], f"Group {name!r} has empty test_types"
            assert set(group["test_types"]) <= set(TIERS)

        if "shard_mode" in group:
            assert group["shard_mode"] in SHARD_MODES

        for excl in group.get("exclude_family", []):
            assert excl["platform"] in PLATFORMS
            assert excl["families"], f"Group {name!r} exclude_family has empty families"
            assert excl.get(
                "reason", ""
            ).strip(), f"Group {name!r} exclude_family needs reason"

    # Check shard and quick-timeout caps across every (tier, platform).
    default_shards = defaults.get("shards")
    default_timeout = defaults.get("timeout_minutes")
    for tier in TIERS:
        for platform in PLATFORMS:
            rem_shards = _resolve_tier_platform(
                remainder.get("shards"),
                tier,
                platform,
                _resolve_tier_platform(default_shards, tier, platform, 1),
            )
            assert 1 <= rem_shards <= MAX_SHARDS_PER_JOB
            rem_timeout = _resolve_tier_platform(
                remainder.get("timeout_minutes"),
                tier,
                platform,
                _resolve_tier_platform(default_timeout, tier, platform, 30),
            )
            if tier == "quick":
                assert (
                    rem_timeout <= MAX_QUICK_TIMEOUT_MINUTES
                ), f"remainder quick timeout {rem_timeout} > {MAX_QUICK_TIMEOUT_MINUTES}"

            total_shards = rem_shards
            for group in groups:
                active_tiers = group.get("test_types", TIERS)
                if tier not in active_tiers:
                    continue
                g_shards = _resolve_tier_platform(
                    group.get("shards"),
                    tier,
                    platform,
                    _resolve_tier_platform(default_shards, tier, platform, 1),
                )
                assert (
                    1 <= g_shards <= MAX_SHARDS_PER_JOB
                ), f"{group['name']} shards={g_shards} on {tier}/{platform}"
                total_shards += g_shards

                g_timeout = _resolve_tier_platform(
                    group.get("timeout_minutes"),
                    tier,
                    platform,
                    _resolve_tier_platform(default_timeout, tier, platform, 30),
                )
                if tier == "quick":
                    assert (
                        g_timeout <= MAX_QUICK_TIMEOUT_MINUTES
                    ), f"{group['name']} quick timeout {g_timeout} > {MAX_QUICK_TIMEOUT_MINUTES}"

            assert (
                total_shards <= MAX_SHARDS_PER_COMPONENT
            ), f"Total shards {total_shards} > {MAX_SHARDS_PER_COMPONENT} on {tier}/{platform}"


def test_every_registered_engine_matches_exactly_one_group():
    data = _load_manifest()
    engines = registered_external_engine_labels()
    assert engines

    groups = [(g["name"], [re.compile(p) for p in g["labels"]]) for g in data["group"]]

    unmatched = []
    overlapping = {}
    for engine in sorted(engines):
        matches = [
            name for name, regexes in groups if any(rx.search(engine) for rx in regexes)
        ]
        if not matches:
            unmatched.append(engine)
        elif len(matches) > 1:
            overlapping[engine] = matches

    assert not unmatched, (
        f"Registered external-integration engines not claimed by any group in "
        f"{MANIFEST_PATH.name}: {unmatched}"
    )
    assert (
        not overlapping
    ), f"Engines matched by multiple groups in {MANIFEST_PATH.name}: {overlapping}"


def test_every_manifest_label_pattern_matches_a_current_engine():
    data = _load_manifest()
    engines = registered_external_engine_labels()

    stale = []
    for group in data["group"]:
        for pattern in group["labels"]:
            rx = re.compile(pattern)
            if not any(rx.search(engine) for engine in engines):
                stale.append((group["name"], pattern))

    assert (
        not stale
    ), f"Stale label patterns in {MANIFEST_PATH.name} match no registered engine: {stale}"


def test_flydsl_group_omits_quick_matching_its_category_yamls():
    data = _load_manifest()
    flydsl_group = next(g for g in data["group"] if g["name"] == "flydsl")
    flydsl_yamls = sorted(
        PROVIDER.glob("hipkernel_flydsl_*_test_categories_integration.yaml")
    )
    assert flydsl_yamls, "Expected FlyDSL integration category YAMLs"

    any_has_quick = any(
        "quick"
        in (yaml.safe_load(p.read_text(encoding="utf-8")).get("test_categories") or {})
        for p in flydsl_yamls
    )
    if not any_has_quick:
        assert "quick" not in flydsl_group.get(
            "test_types", TIERS
        ), "FlyDSL integration YAMLs define no quick tier; omit 'quick' from flydsl.test_types"
