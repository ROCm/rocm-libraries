# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Unit tests for the hipdnn-deep-review partition.py helper (areas, plan, packets, gate,
orient-gate)."""

import importlib.util
import os
import re
import subprocess
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = (
    Path(__file__).resolve().parent.parent
    / "skills"
    / "hipdnn-deep-review"
    / "scripts"
    / "partition.py"
)


@pytest.fixture
def part() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "hipdnn_deep_review_partition", SCRIPT
    )
    assert spec and spec.loader, f"could not load {SCRIPT}"
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(part, cmd, rd, *extra):
    part.main([cmd, "--round-dir", str(rd), *extra])


def make_round(tmp_path, numstat, files=None):
    """numstat: list of (added, deleted, path); files.txt defaults to the same paths."""
    (tmp_path / "numstat.txt").write_text(
        "".join(f"{a}\t{d}\t{p}\n" for a, d, p in numstat)
    )
    paths = files if files is not None else [p for _, _, p in numstat]
    (tmp_path / "files.txt").write_text("".join(f"{p}\n" for p in paths))
    return tmp_path


def read_tsv(path):
    return [tuple(ln.split("\t")) for ln in path.read_text().splitlines()]


@pytest.mark.parametrize(
    "path, slug",
    [
        ("projects/hipdnn/frontend/a.hpp", "frontend"),
        ("bindings/python/hipdnn-frontend/x.py", "frontend"),
        ("projects/hipdnn/flatbuffers_sdk/s.fbs", "data-sdk"),
        ("projects/hipdnn/plugin_sdk/p.hpp", "plugin-sdk"),
        ("projects/hipdnn/test_sdk/t.hpp", "test-sdk"),
        ("dnn-providers/integration-tests/t.cpp", "integration-tests"),
        ("dnn-providers/miopen-provider/src/a.cpp", "provider-miopen-provider"),
        ("projects/hipdnn/tests/t.cpp", "core-tests"),
        ("projects/hipdnn/CMakeLists.txt", "core-build"),
        ("projects/hipdnn/cmake/a.cmake", "core-build"),
        ("CMakeLists.txt", "build-ci"),
        (".github/workflows/ci.yml", "build-ci"),
        ("shared/util/x.hpp", "shared-util"),
        ("projects/hipdnn/samples/s.cpp", "samples"),
        ("projects/hipdnn/tools/ai/a.py", "tooling"),
        ("tools/x.sh", "tooling"),
        ("projects/hipdnn/docs/conf.py", "hipdnn-docs"),
        ("projects/other/src/a.cpp", "other-src"),
        ("docs/guide.md", "docs"),
    ],
)
def test_area_table_rows_and_fallback(part, path, slug):
    assert part.area_of(path) == slug


def test_first_matching_row_wins_over_docs(part):
    """A markdown file under a table row's path takes that row's slug, not `docs`."""
    assert part.area_of("projects/hipdnn/backend/README.md") == "backend"


@pytest.mark.parametrize(
    "path, docs",
    [
        ("a/b.md", True),
        ("a/b.rst", True),
        ("LICENSE", True),
        ("projects/x/README", True),
        ("docs/notes.txt", True),
        ("a/CMakeLists.txt", False),
        ("a/requirements.txt", False),
        ("a/.clang-format", False),
        ("a/b.cpp", False),
    ],
)
def test_docs_detection(part, path, docs):
    assert part.is_docs(path) is docs


def test_areas_writes_tsv(part, tmp_path):
    rd = make_round(
        tmp_path, [(1, 1, "projects/hipdnn/backend/a.cpp"), (2, 0, "docs/x.md")]
    )
    run(part, "areas", rd)
    assert read_tsv(rd / "areas.tsv") == [
        ("projects/hipdnn/backend/a.cpp", "backend"),
        ("docs/x.md", "docs"),
    ]


def plan(part, rd, *extra):
    run(part, "areas", rd)
    run(part, "plan", rd, *extra)
    owners = read_tsv(rd / "owners.tsv")
    lanes = {}
    for owner, path in owners:
        lanes.setdefault(owner, []).append(path)
    return lanes


def test_plan_small_change_with_binary_and_delete_add_pair_is_one_lane(part, tmp_path):
    rd = make_round(
        tmp_path,
        [
            (10, 5, "projects/hipdnn/backend/old.cpp"),
            (10, 5, "projects/hipdnn/backend/new.cpp"),
            ("-", "-", "projects/hipdnn/tests/golden.bin"),
        ],
    )
    lanes = plan(part, rd)
    assert list(lanes) == ["CORR1"]
    assert len(lanes["CORR1"]) == 3


def test_plan_groups_by_area_and_never_splits_a_file(part, tmp_path):
    rd = make_round(
        tmp_path,
        [
            (900, 0, "projects/hipdnn/backend/a.cpp"),
            (900, 0, "projects/hipdnn/backend/b.cpp"),
            (900, 0, "projects/hipdnn/frontend/c.hpp"),
            (3000, 0, "projects/hipdnn/frontend/huge.hpp"),
            (50, 0, "projects/hipdnn/samples/s.cpp"),
        ],
    )
    lanes = plan(part, rd)
    assert ["projects/hipdnn/frontend/huge.hpp"] in lanes.values()
    flat = [p for ps in lanes.values() for p in ps]
    assert len(flat) == len(set(flat)) == 5
    backend = {o for o, ps in lanes.items() if "projects/hipdnn/backend/a.cpp" in ps}
    assert backend == {
        o for o, ps in lanes.items() if "projects/hipdnn/backend/b.cpp" in ps
    }
    for owner, paths in lanes.items():
        if paths != ["projects/hipdnn/frontend/huge.hpp"]:
            lines = {"a.cpp": 900, "b.cpp": 900, "c.hpp": 900, "s.cpp": 50}
            assert sum(lines[p.rsplit("/", 1)[-1]] for p in paths) <= part.TARGET_LINES


def test_plan_sampled_files_get_their_own_lane(part, tmp_path):
    rd = make_round(
        tmp_path,
        [
            (5, 0, "projects/hipdnn/backend/a.cpp"),
            (9000, 0, "projects/hipdnn/backend/gen.cpp"),
        ],
    )
    sampled = tmp_path / "sampled.tsv"
    sampled.write_text("projects/hipdnn/backend/gen.cpp\tcodegen tool\tsample\n")
    lanes = plan(part, rd, "--sampled", str(sampled))
    assert lanes == {
        "CORR1": ["projects/hipdnn/backend/a.cpp"],
        "CORR2": ["projects/hipdnn/backend/gen.cpp"],
    }


def test_plan_docs_only_change_is_owned_by_docs(part, tmp_path):
    rd = make_round(
        tmp_path, [(3, 1, "docs/a.md"), (1, 0, "projects/hipdnn/backend/README.md")]
    )
    assert plan(part, rd) == {
        "DOCS": ["docs/a.md", "projects/hipdnn/backend/README.md"]
    }


def test_plan_fails_when_numstat_path_has_no_area(part, tmp_path):
    rd = make_round(tmp_path, [(1, 0, "tools/a.py")], files=[])
    (rd / "areas.tsv").write_text("")
    with pytest.raises(SystemExit) as exc:
        run(part, "plan", rd)
    assert "tools/a.py" in str(exc.value)


GATE_NUMSTAT = [(10, 2, "a.cpp"), ("-", "-", "b.bin"), (5, 5, "c.cpp")]


def gate(part, tmp_path, owners, capsys):
    rd = make_round(tmp_path, GATE_NUMSTAT)
    (rd / "owners.tsv").write_text("".join(f"{o}\t{p}\n" for o, p in owners))
    try:
        run(part, "gate", rd)
        code = 0
    except SystemExit as e:
        code = e.code
    return code, capsys.readouterr().out


def test_gate_passes_when_every_path_is_owned_once(part, tmp_path, capsys):
    code, out = gate(
        part,
        tmp_path,
        [("CORR1", "a.cpp"), ("CORR1", "b.bin"), ("CORR2", "c.cpp")],
        capsys,
    )
    assert code == 0
    assert "3 files, 22 lines" in out


@pytest.mark.parametrize(
    "owners, message",
    [
        ([("CORR1", "a.cpp"), ("CORR1", "b.bin")], "unowned: c.cpp"),
        (
            [
                ("CORR1", "a.cpp"),
                ("CORR2", "a.cpp"),
                ("CORR1", "b.bin"),
                ("CORR1", "c.cpp"),
            ],
            "owned twice: a.cpp",
        ),
        (
            [
                ("CORR1", "a.cpp"),
                ("CORR1", "b.bin"),
                ("CORR1", "c.cpp"),
                ("CORR1", "x.cpp"),
            ],
            "not in numstat: x.cpp",
        ),
    ],
)
def test_gate_failures(part, tmp_path, capsys, owners, message):
    code, out = gate(part, tmp_path, owners, capsys)
    assert code == 1
    assert message in out


def test_gate_line_sum_mismatch(part, tmp_path, capsys):
    """An unowned path leaves the owned lines short of the total."""
    code, out = gate(part, tmp_path, [("CORR1", "a.cpp"), ("CORR1", "b.bin")], capsys)
    assert code == 1
    assert "owned 12 of 22 lines" in out


@pytest.mark.parametrize("cmd", ["gate", "packets"])
@pytest.mark.parametrize(
    "owners, message",
    [
        ("TESTQ\ta.cpp\n", "owner is not CORR<k> or DOCS: 'TESTQ'"),
        ("CORR\ta.cpp\n", "owner is not CORR<k> or DOCS: 'CORR'"),
        ("CORR1 a.cpp\n", "no tab"),
    ],
)
def test_malformed_owners_row_fails_with_one_line(part, tmp_path, cmd, owners, message):
    rd = make_round(tmp_path, GATE_NUMSTAT)
    run(part, "areas", rd)
    (rd / "owners.tsv").write_text(owners)
    with pytest.raises(SystemExit) as exc:
        run(part, cmd, rd)
    assert message in str(exc.value)


def test_packets_lanes_tokens_are_stripped(part, tmp_path):
    rd = make_round(
        tmp_path,
        [(1, 0, "projects/hipdnn/backend/a.cpp"), (1, 0, "CMakeLists.txt")],
    )
    run(part, "areas", rd)
    (rd / "owners.tsv").write_text(
        "CORR1\tprojects/hipdnn/backend/a.cpp\nCORR1\tCMakeLists.txt\n"
    )
    run(part, "packets", rd, "--lanes", "TESTQ, DEPS")
    assert (rd / "packets" / "TESTQ.md").is_file()
    assert (rd / "packets" / "DEPS.md").is_file()


def test_gate_empty_owners(part, tmp_path):
    rd = make_round(tmp_path, GATE_NUMSTAT)
    (rd / "owners.tsv").write_text("")
    with pytest.raises(SystemExit) as exc:
        run(part, "gate", rd)
    assert "owners.tsv empty" in str(exc.value)


def test_planned_owners_pass_the_gate(part, tmp_path):
    rd = make_round(
        tmp_path,
        [
            (1500, 0, "projects/hipdnn/backend/a.cpp"),
            (1500, 0, "projects/hipdnn/frontend/b.hpp"),
            ("-", "-", "tools/x.bin"),
        ],
    )
    plan(part, rd)
    run(part, "gate", rd)


def packets_round(part, tmp_path):
    rd = make_round(
        tmp_path,
        [
            (30, 10, "projects/hipdnn/backend/a.cpp"),
            ("-", "-", "projects/hipdnn/backend/gen.bin"),
            (4, 0, "CMakeLists.txt"),
        ],
    )
    (rd / "orient").mkdir()
    (rd / "orient" / "backend.md").write_text("x")
    return rd


def test_correctness_packet_lists_numstat_areas_orient_and_sampled(part, tmp_path):
    rd = packets_round(part, tmp_path)
    sampled = rd / "sampled.tsv"
    sampled.write_text("projects/hipdnn/backend/gen.bin\tgen.py\tsample\n")
    run(part, "areas", rd)
    (rd / "owners.tsv").write_text(
        "CORR1\tprojects/hipdnn/backend/a.cpp\nCORR1\tprojects/hipdnn/backend/gen.bin\nCORR2\tCMakeLists.txt\n"
    )
    run(part, "packets", rd, "--sampled", str(sampled))
    text = (rd / "packets" / "CORR1.md").read_text()
    assert "| `projects/hipdnn/backend/a.cpp` | 30 | 10 | backend |" in text
    assert "| `projects/hipdnn/backend/gen.bin` | - | - | backend |" in text
    assert "- orient/backend.md" in text
    assert "Sampled: gen.py; sample projects/hipdnn/backend/gen.bin" in text
    other = (rd / "packets" / "CORR2.md").read_text()
    assert "orient/build-ci.md (absent" in other
    assert "Sampled:" not in other


def test_sampled_lane_without_sample_file_fails(part, tmp_path):
    rd = packets_round(part, tmp_path)
    sampled = rd / "sampled.tsv"
    sampled.write_text("projects/hipdnn/backend/gen.bin\tgen.py\n")
    run(part, "areas", rd)
    (rd / "owners.tsv").write_text(
        "".join(
            f"CORR1\t{p}\n"
            for p in [
                "projects/hipdnn/backend/a.cpp",
                "projects/hipdnn/backend/gen.bin",
                "CMakeLists.txt",
            ]
        )
    )
    with pytest.raises(SystemExit) as exc:
        run(part, "packets", rd, "--sampled", str(sampled))
    assert "no sample file" in str(exc.value)


def test_concern_packets_scope_and_parent(part, tmp_path, capsys):
    rd = packets_round(part, tmp_path)
    run(part, "areas", rd)
    plan_owners = "".join(
        f"CORR1\t{p}\n"
        for p in [
            "projects/hipdnn/backend/a.cpp",
            "projects/hipdnn/backend/gen.bin",
            "CMakeLists.txt",
        ]
    )
    (rd / "owners.tsv").write_text(plan_owners)
    run(part, "packets", rd, "--lanes", "BUILD,TESTQ,DEPS", "--parent", "#123")
    build = (rd / "packets" / "BUILD.md").read_text()
    assert "`CMakeLists.txt`" in build and "a.cpp" not in build
    assert "Stack parent: #123" in build
    assert "a.cpp" in (rd / "packets" / "TESTQ.md").read_text()
    assert (rd / "packets" / "DEPS.md").is_file()
    assert (rd / "packets" / "CORR1.md").is_file()


def test_concern_lane_without_files_in_scope_is_not_written(part, tmp_path, capsys):
    rd = make_round(tmp_path, [(1, 0, "projects/hipdnn/backend/a.cpp")])
    run(part, "areas", rd)
    (rd / "owners.tsv").write_text("CORR1\tprojects/hipdnn/backend/a.cpp\n")
    run(part, "packets", rd, "--lanes", "BUILD")
    assert not (rd / "packets" / "BUILD.md").exists()
    assert "BUILD: no changed file in scope" in capsys.readouterr().out


def test_build_and_deps_scope_cover_registration_files_and_source(part):
    rows = [
        (p, 1, "")
        for p in (
            "projects/hipdnn/frontend/cmake/hipdnn_frontendConfig.cmake.in",
            "projects/hipdnn/CMakePresets.json",
            "dnn-providers/miopen-provider/test_categories.yaml",
            "projects/hipdnn/backend/src/a.cpp",
            "docs/guide.md",
        )
    ]
    build = {r[0] for r in part.concern_scope("BUILD", rows)}
    deps = {r[0] for r in part.concern_scope("DEPS", rows)}
    assert build == {rows[0][0], rows[1][0], rows[2][0]}
    assert deps == {rows[0][0], rows[1][0], rows[3][0]}


def test_plan_keeps_a_test_with_its_source_across_areas(part, tmp_path):
    rd = make_round(
        tmp_path,
        [
            (900, 0, "projects/hipdnn/tests/test_widget.py"),
            (900, 0, "projects/hipdnn/backend/a.cpp"),
            (900, 0, "projects/hipdnn/backend/widget.cpp"),
            (900, 0, "projects/hipdnn/backend/b.cpp"),
        ],
    )
    lanes = plan(part, rd)
    pair = {
        "projects/hipdnn/tests/test_widget.py",
        "projects/hipdnn/backend/widget.cpp",
    }
    assert any(pair <= set(ps) for ps in lanes.values())


def test_plan_pairs_a_test_with_its_header_and_implementation(part, tmp_path):
    paths = [
        "projects/hipdnn/tests/TestWidget.cpp",
        "projects/hipdnn/backend/widget.cpp",
        "projects/hipdnn/backend/widget.hpp",
    ]
    key = "projects/hipdnn/backend/widget.cpp"
    assert part.pair_tests(paths) == {p: key for p in paths}


def test_plan_leaves_a_test_unpaired_when_same_stem_files_span_directories(part):
    paths = [
        "projects/hipdnn/tests/TestWidget.cpp",
        "projects/hipdnn/backend/widget.cpp",
        "projects/hipdnn/frontend/widget.hpp",
    ]
    assert part.pair_tests(paths) == {}
    assert part.pair_tests(paths[:2]) == {p: paths[1] for p in paths[:2]}


def test_plan_gives_an_oversized_pair_its_own_lane(part, tmp_path):
    rd = make_round(
        tmp_path,
        [
            (1500, 0, "projects/hipdnn/tests/test_big.py"),
            (1500, 0, "projects/hipdnn/backend/big.cpp"),
            (50, 0, "projects/hipdnn/backend/small.cpp"),
        ],
    )
    lanes = plan(part, rd)
    assert [
        "projects/hipdnn/tests/test_big.py",
        "projects/hipdnn/backend/big.cpp",
    ] in [sorted(ps, reverse=True) for ps in lanes.values()]
    assert len(lanes) == 2


def test_packets_drift_lane_follows_the_trigger(part, tmp_path):
    rd = make_round(tmp_path, [(3, 1, "projects/hipdnn/backend/a.cpp")])
    run(part, "areas", rd)
    run(part, "plan", rd)
    (rd / "drift.txt").write_text("Target tip: abc\nTrigger: no (range review)\n")
    run(part, "packets", rd, "--lanes", "DRIFT")
    assert not (rd / "packets" / "DRIFT.md").exists()
    (rd / "drift.txt").write_text("Target tip: abc\nTrigger: yes\n")
    run(part, "packets", rd, "--lanes", "DRIFT")
    assert "drift.txt" in (rd / "packets" / "DRIFT.md").read_text()


def test_impact_scope_is_the_ingestor_paths_and_plugin_sdk_headers(part):
    inside = (
        "dnn-providers/hip-kernel-provider/rocke/library/kernels/gfx950/attention_dense.py",
        "projects/hipdnn/plugin_sdk/include/hipdnn_plugin_sdk/ingestor/Descriptors.hpp",
        "projects/hipdnn/plugin_sdk/data/gpu_generic_targets.json",
        "projects/hipdnn/plugin_sdk/include/hipdnn_plugin_sdk/GpuGenericTargets.hpp",
        "projects/hipdnn/plugin_sdk/include/hipdnn_plugin_sdk/EnginePluginApi.h",
        "projects/hipdnn/plugin_sdk/cmake/GpuGenericTargetsTable.hpp.in",
        "projects/hipdnn/tools/IngestorGenerator/configs/gfx950_attention_dense.engine.yaml",
    )
    outside = (
        "projects/hipdnn/plugin_sdk/tests/a.cpp",
        "dnn-providers/miopen-provider/src/a.cpp",
        "projects/hipdnn/tools/DescriptorGenerator/gen.py",
    )
    rows = [(p, 1, "") for p in inside + outside]
    assert {r[0] for r in part.concern_scope("IMPACT", rows)} == set(inside)


@pytest.mark.parametrize(
    ("lane", "trigger"),
    [
        (
            "IMPACT",
            "projects/hipdnn/plugin_sdk/include/hipdnn_plugin_sdk/GpuGenericTargets.hpp",
        ),
        ("APPL", "projects/hipdnn/flatbuffers_sdk/schemas/tensor_attributes.fbs"),
        ("TIER", "dnn-providers/integration-tests/tests/TestGpuPointwisePlan.cpp"),
    ],
)
def test_packets_concern_lane_takes_trigger_files_only(
    part, tmp_path, capsys, lane, trigger
):
    # catches: the lane not registered as a concern lane, or scoped to every changed file
    for sub in ("a", "b"):
        (tmp_path / sub).mkdir()
    other = "projects/hipdnn/backend/a.cpp"
    rd = make_round(tmp_path / "a", [(3, 1, trigger), (2, 0, other)])
    run(part, "areas", rd)
    run(part, "plan", rd)
    run(part, "packets", rd, "--lanes", lane)
    packet = (rd / "packets" / f"{lane}.md").read_text()
    assert trigger in packet and other not in packet
    rd = make_round(tmp_path / "b", [(2, 0, other)])
    run(part, "areas", rd)
    run(part, "plan", rd)
    capsys.readouterr()
    run(part, "packets", rd, "--lanes", lane)
    assert not (rd / "packets" / f"{lane}.md").exists()
    assert f"{lane}: no changed file in scope, N/A" in capsys.readouterr().out


def test_appl_scope_is_providers_engine_headers_and_schemas(part):
    # catches: a schema or provider change that never reaches APPL, or core code that does
    inside = (
        "projects/hipdnn/flatbuffers_sdk/schemas/tensor_attributes.fbs",
        "dnn-providers/hip-kernel-provider/src/core/GraphSchema.hpp",
        "projects/hipdnn/plugin_sdk/include/hipdnn_plugin_sdk/PluginVersionConstants.hpp",
        "dnn-providers/miopen-provider/src/a.cpp",
        "dnn-providers/hipblaslt-provider/src/a.cpp",
    )
    outside = (
        "projects/hipdnn/flatbuffers_sdk/include/a.hpp",
        "projects/hipdnn/backend/src/a.cpp",
        "projects/hipdnn/frontend/include/hipdnn_frontend/Graph.hpp",
        "projects/hipdnn/plugin_sdk/src/x.cpp",
    )
    rows = [(p, 1, "") for p in inside + outside]
    assert {r[0] for r in part.concern_scope("APPL", rows)} == set(inside)


def test_tier_scope_is_test_sources_bundles_and_tier_yaml(part):
    # catches: an added test, bundle or tier YAML that never reaches TIER, or product
    # code and documentation that does
    inside = (
        "dnn-providers/integration-tests/tests/TestGpuPointwisePlan.cpp",
        "dnn-providers/integration-tests/tests/gpu-ref/PointwiseShapeCatalog.hpp",
        "dnn-providers/integration-tests/integration-test-bundles/quick/SdpaFwd/a.json",
        "dnn-providers/miopen-provider/test_categories_integration.yaml",
        "bindings/python/hipdnn-frontend/tests/test_x.py",
        "dnn-providers/hip-kernel-provider/src/tests/GemmTests.cpp",
        "projects/hipdnn/tools/DescriptorGenerator/foo_test.py",
        "dnn-providers/hip-kernel-provider/src/integration_tests/asm_sdpa_engine/IntegrationGpuSdpaBackward.cpp",
        "dnn-providers/hipblaslt-provider/integration_tests/IntegrationGpuMxMatmulUnsupported.cpp",
        "dnn-providers/miopen-provider/integration_tests/CMakeLists.txt",
    )
    outside = (
        "projects/hipdnn/backend/src/Foo.cpp",
        "projects/hipdnn/frontend/include/hipdnn_frontend/Graph.hpp",
        "projects/hipdnn/CMakeLists.txt",
        "projects/hipdnn/docs/TESTING.md",
        "dnn-providers/integration-tests/docs/adding-tests.md",
    )
    rows = [(p, 1, "") for p in inside + outside]
    assert {r[0] for r in part.concern_scope("TIER", rows)} == set(inside)


REPO_ROOT = Path(__file__).resolve().parents[5]
GTEST_MACRO = re.compile(
    r"^\s*(?:TEST|TEST_F|TEST_P|TYPED_TEST|TYPED_TEST_P|INSTANTIATE_TEST_SUITE_P"
    r"|INSTANTIATE_TYPED_TEST_SUITE_P)\s*\(",
    re.M,
)
PYTEST_FUNC = re.compile(r"^(?:async\s+)?def test_\w*\s*\(", re.M)


def tree_test_sources(part):
    """Every non-documentation file in the hipDNN and provider trees that is a test by
    content (a GTest macro in C++, or a pytest function in a file pytest collects by its
    default `test_*.py` / `*_test.py` names), a bundle file, or a tier YAML."""
    found = []
    for top in ("projects/hipdnn", "bindings/python/hipdnn-frontend", "dnn-providers"):
        for path in (REPO_ROOT / top).rglob("*"):
            rel = path.relative_to(REPO_ROOT).as_posix()
            if not path.is_file() or part.is_docs(rel):
                continue
            if "/integration-test-bundles/" in rel or (
                "test_categories" in path.name and path.suffix == ".yaml"
            ):
                found.append(rel)
                continue
            if path.suffix in (".cpp", ".cc", ".hpp"):
                pattern = GTEST_MACRO
            elif path.suffix == ".py" and (
                path.name.startswith("test_") or path.stem.endswith("_test")
            ):
                pattern = PYTEST_FUNC
            else:
                continue
            if pattern.search(path.read_text(encoding="utf-8", errors="replace")):
                found.append(rel)
    return found


@pytest.mark.skipif(
    not (REPO_ROOT / "dnn-providers").is_dir(), reason="needs the rocm-libraries tree"
)
def test_tier_scope_covers_every_test_in_the_tree(part):
    # catches: a test directory or naming convention the TIER path patterns do not know,
    # so a change adding tests there gets no TIER packet. The oracle is the file content
    # (GTest macros, pytest functions), independent of the path patterns under test.
    sources = tree_test_sources(part)
    assert sources, "found no test sources; the tree walk is broken"
    rows = [(p, 1, "") for p in sources]
    inside = {r[0] for r in part.concern_scope("TIER", rows)}
    missed = sorted(set(sources) - inside)
    assert not missed, f"{len(missed)} test files outside TIER scope: {missed[:20]}"


def test_leak_sweep_allowlist_covers_every_report_lane(part):
    # catches: a report lane missing from the LEAK sweep's finding-ID allow-list, so its
    # finding IDs are flagged as leaks
    leaks = SCRIPT.parent.parent / "lanes" / "leaks.md"
    match = re.search(
        r"^\^\(([A-Z|]+)\)\[0-9\]\*-p\?\[0-9\]\+\$$", leaks.read_text(), re.M
    )
    assert match, "finding-ID allow-list line not found in leaks.md"
    assert sorted(match.group(1).split("|")) == sorted(part.REPORT_LANES)


@pytest.mark.parametrize("lane", ["APPL", "EXEC", "IMPACT", "TIER"])
def test_lane_id_is_a_provisional_id(part, lane):
    """A finding ID from a concern lane is recognised, like every other report lane."""
    # catches: the lane dropped from CONCERN_LANES/REPORT_LANES, so its findings are
    # invisible to the ledger and comment-reference checks.
    assert lane in part.CONCERN_LANES
    assert part.PROVISIONAL_ID.findall(f"see {lane}1-p2 and CORR1-p2") == [
        f"{lane}1-p2",
        "CORR1-p2",
    ]


def test_runbook_partition_table_lists_exactly_the_concern_lanes(part):
    """The RUNBOOK lane table names every concern lane and the CORR<k> correctness lanes."""
    # catches: a lane added to CONCERN_LANES without a RUNBOOK row (or the reverse), so
    # the host never learns when to run it.
    runbook = SCRIPT.parent.parent / "RUNBOOK.md"
    section = re.search(r"^## Partition\n(.*?)^## ", runbook.read_text(), re.M | re.S)
    assert section, "## Partition section not found in RUNBOOK.md"
    rows = re.findall(r"^\| `([A-Z]+)(?:<k>)?` \|", section.group(1), re.M)
    assert sorted(rows) == sorted({"CORR", *part.CONCERN_LANES})


def test_orient_gate_accepts_added_files_and_flags_paths_absent_at_base(
    part, tmp_path, capsys
):
    clone = tmp_path / "clone"
    (clone / "src").mkdir(parents=True)
    (clone / "src" / "old.cpp").write_text("x\n")
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t"}
    env.update(GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t", HOME=str(tmp_path))
    for args in (["init", "-q"], ["add", "."], ["commit", "-qm", "base"]):
        subprocess.run(["git", "-C", str(clone), *args], check=True, env=env)
    base = subprocess.run(
        ["git", "-C", str(clone), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    (tmp_path / "r1").mkdir()
    rd = make_round(tmp_path / "r1", [(1, 0, "src/new.hpp")])
    (rd / "PIN.md").write_text(f"CLONE: {clone}\nBASE: {base}\n")
    (rd / "orient").mkdir()
    (rd / "orient" / "a.md").write_text(
        "Adds `src/new.hpp:3`; reads `./src/old.cpp`.\n"
    )
    (rd / "CONTEXT.md").write_text("Area `src/old.cpp:1` and dir `src/x`.\n")
    with pytest.raises(SystemExit) as exc:
        run(part, "orient-gate", rd)
    assert exc.value.code == 1
    assert capsys.readouterr().out == "not at base: src/x (cited at CONTEXT.md:1)\n"
    (rd / "CONTEXT.md").write_text("Area `src/old.cpp:1` and dir `src`.\n")
    run(part, "orient-gate", rd)
    assert capsys.readouterr().out == ""


def test_orient_gate_checks_context_orient_links_against_the_round(
    part, tmp_path, capsys
):
    clone = tmp_path / "clone"
    (clone / "src").mkdir(parents=True)
    (clone / "src" / "old.cpp").write_text("x\n")
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t"}
    env.update(GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t", HOME=str(tmp_path))
    for args in (["init", "-q"], ["add", "."], ["commit", "-qm", "base"]):
        subprocess.run(["git", "-C", str(clone), *args], check=True, env=env)
    base = subprocess.run(
        ["git", "-C", str(clone), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    (tmp_path / "r1").mkdir()
    rd = make_round(tmp_path / "r1", [(1, 0, "src/old.cpp")])
    (rd / "PIN.md").write_text(f"CLONE: {clone}\nBASE: {base}\n")
    (rd / "orient").mkdir()
    (rd / "orient" / "core.md").write_text("Reads `src/old.cpp:1`.\n")
    (rd / "CONTEXT.md").write_text("| core | `orient/core.md` |\n")
    run(part, "orient-gate", rd)
    assert capsys.readouterr().out == ""
    (rd / "CONTEXT.md").write_text(
        "| core | `orient/core.md` |\n| io | `orient/io.md` |\n"
    )
    with pytest.raises(SystemExit) as exc:
        run(part, "orient-gate", rd)
    assert exc.value.code == 1
    assert (
        capsys.readouterr().out == "not at base: orient/io.md (cited at CONTEXT.md:2)\n"
    )
    (rd / "CONTEXT.md").write_text(
        "The `core` lane uses `orient/core.md` directly, not via a table.\n"
    )
    run(part, "orient-gate", rd)
    assert capsys.readouterr().out == ""


def test_orient_gate_lists_every_citation_site_for_a_path_cited_twice(
    part, tmp_path, capsys
):
    clone = tmp_path / "clone"
    (clone / "src").mkdir(parents=True)
    (clone / "src" / "old.cpp").write_text("x\n")
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t"}
    env.update(GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t", HOME=str(tmp_path))
    for args in (["init", "-q"], ["add", "."], ["commit", "-qm", "base"]):
        subprocess.run(["git", "-C", str(clone), *args], check=True, env=env)
    base = subprocess.run(
        ["git", "-C", str(clone), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    (tmp_path / "r1").mkdir()
    rd = make_round(tmp_path / "r1", [(1, 0, "src/new.hpp")])
    (rd / "PIN.md").write_text(f"CLONE: {clone}\nBASE: {base}\n")
    (rd / "orient").mkdir()
    (rd / "orient" / "a.md").write_text("Also touches `src/gone.hpp`.\n")
    (rd / "CONTEXT.md").write_text("Removes `src/gone.hpp`.\n")
    with pytest.raises(SystemExit) as exc:
        run(part, "orient-gate", rd)
    assert exc.value.code == 1
    assert (
        capsys.readouterr().out
        == "not at base: src/gone.hpp (cited at CONTEXT.md:1, orient/a.md:1)\n"
    )


def test_every_ingestor_impact_surface_pattern_triggers_the_impact_lane(part):
    """IMPACT_PREFIXES must cover each non-outside SURFACE_TABLE pattern's literal prefix,
    or a change to that surface never reaches the IMPACT lane."""
    # catches: a SURFACE_TABLE entry added under a path IMPACT_PREFIXES does not list.
    impact = SCRIPT.parent.parent.parent / "hipdnn-ingestor-impact" / "scripts"
    spec = importlib.util.spec_from_file_location(
        "hipdnn_ingestor_impact", impact / "impact.py"
    )
    assert spec and spec.loader, f"could not load {impact / 'impact.py'}"
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    uncovered = [
        (tag, pattern)
        for tag, pattern in module.SURFACE_TABLE
        if tag not in module.OUTSIDE_TAGS
        and not pattern.split("*", 1)[0].startswith(part.IMPACT_PREFIXES)
    ]
    assert uncovered == []


def test_design_lane_id_is_a_provisional_id(part):
    # catches: DESIGN missing from REPORT_LANES, so `DESIGN-p1` is not recognised.
    assert part.PROVISIONAL_ID.findall("see DESIGN-p1 and DESIGN2-p3") == [
        "DESIGN-p1",
        "DESIGN2-p3",
    ]


def test_design_scope_is_the_non_documentation_files(part):
    rows = [
        (path, 1, f"1\t0\t{path}")
        for path in (
            "projects/hipdnn/backend/a.cpp",
            "projects/hipdnn/CMakeLists.txt",
            "projects/hipdnn/docs/guide.md",
            "projects/hipdnn/docs/notes.txt",
            "LICENSE",
        )
    ]
    assert {r[0] for r in part.concern_scope("DESIGN", rows)} == {
        "projects/hipdnn/backend/a.cpp",
        "projects/hipdnn/CMakeLists.txt",
    }


def test_packets_design_lane_is_not_applicable_to_a_docs_only_change(
    part, tmp_path, capsys
):
    rd = make_round(tmp_path, [(1, 0, "projects/hipdnn/docs/guide.md")])
    run(part, "areas", rd)
    (rd / "owners.tsv").write_text("DOCS\tprojects/hipdnn/docs/guide.md\n")
    run(part, "packets", rd, "--lanes", "DESIGN")
    assert not (rd / "packets" / "DESIGN.md").exists()
    assert "DESIGN: no changed file in scope, N/A" in capsys.readouterr().out


def test_leak_sweep_allow_list_matches_every_report_lane(part):
    # catches: a lane in REPORT_LANES missing from the sweep allow-list, whose IDs of 10
    # or more then count as sweep hits and the Synthesize gate never passes.
    leaks = (SCRIPT.parent.parent / "lanes" / "leaks.md").read_text()
    allow = next(
        line
        for line in leaks.splitlines()
        if line.startswith("^(") and "[0-9]*-p?[0-9]+$" in line
    )
    pattern = re.compile(allow)
    for lane in part.REPORT_LANES:
        assert pattern.fullmatch(f"{lane}-12"), lane
        assert pattern.fullmatch(f"{lane}2-p3"), lane
    listed = allow[2 : allow.index(")")].split("|")
    assert sorted(listed) == sorted(part.REPORT_LANES)


EXEC_RST = "projects/hipdnn/docs/user-guides/how-to/capture-hipgraph.rst"
EXEC_PLUGIN_DOC = "projects/hipdnn/docs/PluginDevelopment.md"


def test_exec_scope_is_production_runtime_code_and_the_two_contract_docs(part):
    # catches: a provider or core runtime change that never reaches EXEC, a test, fixture,
    # sample or tool that does, or a contract doc that is dropped as documentation
    ingestor = "dnn-providers/hip-kernel-provider/src/engines/kernel_ingestor_engine"
    inside = (
        f"{ingestor}/packs/X.cpp",
        "projects/hipdnn/backend/src/Graph.cpp",
        "projects/hipdnn/frontend/include/hipdnn_frontend/Graph.hpp",
        "projects/hipdnn/plugin_sdk/include/hipdnn_plugin_sdk/IPlan.hpp",
        "projects/hipdnn/data_sdk/include/hipdnn_data_sdk/a.hpp",
        "dnn-providers/hip-kernel-provider/descriptors/rocKE/x/x.ued.json",
        "dnn-providers/hip-kernel-provider/flydsl/gen_descriptors.py",
        EXEC_RST,
        EXEC_PLUGIN_DOC,
    )
    outside = (
        "dnn-providers/hip-kernel-provider/src/tests/TestX.cpp",
        "projects/hipdnn/backend/tests/TestGraph.cpp",
        "projects/hipdnn/frontend/tests/test_graph.py",
        "projects/hipdnn/plugin_sdk/tests/TestPlan.cpp",
        "dnn-providers/hip-kernel-provider/src/tests/fixtures/x.ued.json",
        "dnn-providers/hip-kernel-provider/test_descriptors/x.ued.json",
        "dnn-providers/hip-kernel-provider/descriptor-packaging/examples/x.ued.json",
        "dnn-providers/miopen-provider/integration_tests/IntegrationX.cpp",
        "dnn-providers/miopen-provider/integration-tests/x.cpp",
        "dnn-providers/miopen-provider/README.md",
        "projects/hipdnn/backend/docs/notes.md",
        "projects/hipdnn/docs/Other.md",
        "projects/hipdnn/docs/user-guides/how-to/other.rst",
        "projects/hipdnn/tools/ai/a.py",
        "projects/hipdnn/samples/a.cpp",
    )
    rows = [(p, 1, "") for p in inside + outside]
    assert {r[0] for r in part.concern_scope("EXEC", rows)} == set(inside)


def test_packets_exec_lane_takes_trigger_files_only(part, tmp_path, capsys):
    # catches: EXEC not registered as a concern lane, or scoped to every changed file
    for sub in ("a", "b"):
        (tmp_path / sub).mkdir()
    trigger = "dnn-providers/hip-kernel-provider/src/packs/X.cpp"
    other = "projects/hipdnn/tools/ai/a.py"
    rd = make_round(tmp_path / "a", [(3, 1, trigger), (2, 0, other)])
    run(part, "areas", rd)
    run(part, "plan", rd)
    run(part, "packets", rd, "--lanes", "EXEC")
    packet = (rd / "packets" / "EXEC.md").read_text()
    assert trigger in packet and other not in packet
    rd = make_round(tmp_path / "b", [(2, 0, other)])
    run(part, "areas", rd)
    run(part, "plan", rd)
    capsys.readouterr()
    run(part, "packets", rd, "--lanes", "EXEC")
    assert not (rd / "packets" / "EXEC.md").exists()
    assert "EXEC: no changed file in scope, N/A" in capsys.readouterr().out


def test_exec_does_not_change_any_other_lane_packet(part, tmp_path):
    # catches: a change to shared packet code that alters another lane's packet text when
    # EXEC is named in --lanes
    paths = [
        "dnn-providers/hip-kernel-provider/src/packs/X.cpp",
        "projects/hipdnn/backend/src/Graph.cpp",
        EXEC_RST,
        "projects/hipdnn/tools/ai/a.py",
    ]
    rd = make_round(tmp_path, [(3, 1, p) for p in paths])
    run(part, "areas", rd)
    run(part, "plan", rd)
    others = "TESTQ,TESTB,TIER,AUTH,BUILD,DEPS,API,IMPACT,APPL,DESIGN,DOCS"
    run(part, "packets", rd, "--lanes", others)
    before = {p.name: p.read_text() for p in (rd / "packets").glob("*.md")}
    run(part, "packets", rd, "--lanes", f"{others},EXEC")
    after = {p.name: p.read_text() for p in (rd / "packets").glob("*.md")}
    assert after.pop("EXEC.md")
    assert after == before


HARNESS_DIR = "dnn-providers/integration-tests/src/harness"
CAPTURE_HARNESS_HPP = f"{HARNESS_DIR}/GraphCapture.hpp"
PACK_CPP = (
    "dnn-providers/hip-kernel-provider/src/engines/kernel_ingestor_engine/packs/X.cpp"
)


@pytest.mark.parametrize(
    ("paths", "listed"),
    [
        ((CAPTURE_HARNESS_HPP,), True),
        ((f"{HARNESS_DIR}/GraphCapture.cpp",), True),
        ((f"{HARNESS_DIR}/Capture.hpp",), True),
        ((f"{HARNESS_DIR}/CaptureReport.hpp",), True),
        ((f"{HARNESS_DIR}/PlanWorkspace.hpp",), True),
        # catches: a packet that lists only the first of several changed capture-harness files
        ((CAPTURE_HARNESS_HPP, f"{HARNESS_DIR}/Capture.hpp"), True),
        (
            (
                "dnn-providers/hip-kernel-provider/GRAPH_CAPTURE_test_categories_integration.yaml",
            ),
            True,
        ),
        (
            ("dnn-providers/hipblaslt-provider/test_categories_graph_capture.yaml",),
            True,
        ),
        (("dnn-providers/hipblaslt-provider/test_categories.yaml",), False),
        ((f"{HARNESS_DIR}/bundle/IntegrationBundleVerificationHarness.cpp",), False),
        ((f"{HARNESS_DIR}/Benchmark.hpp",), False),
        ((PACK_CPP,), False),
    ],
)
def test_testq_packet_lists_capture_harness_files(part, tmp_path, paths, listed):
    # catches: a capture harness or capture category YAML change that never reaches TESTQ's
    # Capture harness check (route removed or a pattern dropped), or an ordinary category YAML,
    # harness or engine file that is routed there
    rd = make_round(tmp_path, [(3, 1, p) for p in paths])
    run(part, "areas", rd)
    run(part, "plan", rd)
    run(part, "packets", rd, "--lanes", "TESTQ")
    packet = (rd / "packets" / "TESTQ.md").read_text()
    assert ("## Capture harness" in packet) == listed
    section = packet.partition("## Capture harness")[2]
    for path in paths:
        assert (f"- {path}" in section) == listed
    assert ("lanes/test-quality.md *Capture harness*" in packet) == listed


@pytest.mark.parametrize(
    ("path", "exec_lane"), [(CAPTURE_HARNESS_HPP, False), (PACK_CPP, True)]
)
def test_capture_harness_route_leaves_exec_scope_unchanged(
    part, tmp_path, capsys, path, exec_lane
):
    # catches: the capture-harness route widening EXEC's scope to the test harness, or a pack
    # change that stops dispatching EXEC
    rd = make_round(tmp_path, [(3, 1, path)])
    run(part, "areas", rd)
    run(part, "plan", rd)
    capsys.readouterr()
    run(part, "packets", rd, "--lanes", "TESTQ,EXEC")
    packet = rd / "packets" / "EXEC.md"
    assert packet.exists() == exec_lane
    if exec_lane:
        assert path in packet.read_text()
        assert "## Capture harness" not in packet.read_text()
    else:
        assert "EXEC: no changed file in scope, N/A" in capsys.readouterr().out


def test_capture_harness_changes_only_the_testq_packet(part, tmp_path, monkeypatch):
    # catches: the Capture harness section written into a packet other than TESTQ's, or an
    # edit to shared packet code that changes any other packet text
    paths = [
        CAPTURE_HARNESS_HPP,
        "dnn-providers/hipblaslt-provider/test_categories_graph_capture.yaml",
        PACK_CPP,
        "projects/hipdnn/backend/src/Graph.cpp",
        "projects/hipdnn/tools/ai/a.py",
    ]
    rd = make_round(tmp_path, [(3, 1, p) for p in paths])
    (rd / "drift.txt").write_text("Target tip: abc\nTrigger: yes\n")
    run(part, "areas", rd)
    run(part, "plan", rd)
    lanes = ",".join(sorted(part.CONCERN_LANES))
    monkeypatch.setattr(part, "CAPTURE_HARNESS", ())
    run(part, "packets", rd, "--lanes", lanes)
    before = {p.name: p.read_text() for p in (rd / "packets").glob("*.md")}
    monkeypatch.undo()
    run(part, "packets", rd, "--lanes", lanes)
    after = {p.name: p.read_text() for p in (rd / "packets").glob("*.md")}
    testq = after.pop("TESTQ.md")
    assert "## Capture harness" in testq
    assert testq.startswith(before.pop("TESTQ.md").rstrip("\n"))
    assert after == before
