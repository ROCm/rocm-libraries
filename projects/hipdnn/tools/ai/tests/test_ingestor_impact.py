# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Unit tests for hipdnn-ingestor-impact's impact.py (kernel ABI and dispatch facts of a diff).

Every case builds a throwaway git repository under tmp_path with paths the script classifies, so no
test depends on this clone's history or on rocKE. Git runs for real with the user's configuration
isolated.
"""

import ast
import importlib.util
import json
import re
import subprocess
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = (
    Path(__file__).resolve().parent.parent
    / "skills"
    / "hipdnn-ingestor-impact"
    / "scripts"
    / "impact.py"
)

HKP = "dnn-providers/hip-kernel-provider/"
BUILDER = HKP + "rocke/library/kernels/gfx950/attn.py"
KERNELS_INIT = HKP + "rocke/library/kernels/__init__.py"
OTHER_KERNEL = HKP + "rocke/library/kernels/gfx942/other.py"
PIN = HKP + "descriptor-packaging/tests/test_pin.py"
PACK = HKP + "src/engines/kernel_ingestor_engine/packs/Gfx950Native.cpp"
KDP = (
    HKP
    + "src/engines/kernel_ingestor_engine/descriptors/rocKE/gfx950_attn/gfx950_attn.kdp.json"
)
MANIFEST = "projects/hipdnn/tools/IngestorGenerator/configs/gfx950_attn.engine.yaml"
HEADER = "projects/hipdnn/plugin_sdk/include/hipdnn_plugin_sdk/ingestor/Plan.hpp"
UTIL = HKP + "descriptor-packaging/python/hkp_pack/util.py"
READER = HKP + "descriptor-packaging/tests/test_use.py"
GENERIC = "projects/hipdnn/plugin_sdk/data/gpu_generic_targets.json"

BUILD = """\
def build_attn(b, spec):
    b.param("q_ptr", PTR)
    b.param("k_ptr", PTR)
    b.param("scale", F32)
    if spec.sinks:
        b.param("sink_ptr", PTR)
    return b
"""
BUILD_REORDERED = BUILD.replace('    b.param("q_ptr", PTR)\n    b.param("k_ptr", PTR)\n',
                                '    b.param("k_ptr", PTR)\n    b.param("q_ptr", PTR)\n')  # fmt: skip
PIN_TEST = (
    'def test_sig(signature):\n    assert signature == ["q_ptr", "k_ptr", "scale"]\n'
)
PIN_TEST_NEW = PIN_TEST.replace('"q_ptr", "k_ptr"', '"k_ptr", "q_ptr"')
PACK_STATIC = """\
std::vector<KernelArgument> attnSignature()
{
    return {KernelArgument{"global_buffer", PTR, 0, "q_ptr"},
            KernelArgument{"global_buffer", PTR, 8, "k_ptr"},
            KernelArgument{"by_value", F32, 16, "scale"}};
}
"""
PACK_DYNAMIC = """\
std::vector<KernelArgument> attnSignature(const KernelDefinition& kernel)
{
    std::vector<KernelArgument> sig;
    sig.emplace_back(KernelArgument{"global_buffer", 8, 0, "q_ptr"});
    return sig;
}
"""
MANIFEST_YAML = f"""\
arch: gfx950
provider_root: {HKP.rstrip("/")}
launch_surface:
  - name: kernargs
    python_source: kernels/gfx950/attn.py:build_attn
    cpp_mirror: {PACK}
    kmd_fields: []
    guard: none
    test: none
"""
KDP_JSON = json.dumps(
    {
        "kernelDescriptors": [
            {"name": "v", "kernel_source": {"source": "kernels/gfx950/attn.py"}}
        ]
    }
)


@pytest.fixture(scope="module")
def mod() -> ModuleType:
    spec = importlib.util.spec_from_file_location("hipdnn_ingestor_impact", SCRIPT)
    assert spec and spec.loader, f"could not load {SCRIPT}"
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True)
def isolated_git(tmp_path_factory, monkeypatch):
    empty = tmp_path_factory.mktemp("gitcfg") / "gitconfig"
    empty.write_text("")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(empty))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for who in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{who}_NAME", "Test")
        monkeypatch.setenv(f"GIT_{who}_EMAIL", "test@example.com")


def git(repo: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return done.stdout.strip()


_COUNTER = {}


def commit(
    repo: Path, files: dict, message: str = "c", parent: str | None = None
) -> str:
    """One commit on top of `parent` (default: the last commit made in `repo`), written with a
    single fast-import so a test spawns few git processes. A None value deletes the file.
    """
    parent = parent or _COUNTER.get(repo)
    n = _COUNTER[str(repo) + "#n"] = _COUNTER.get(str(repo) + "#n", 0) + 1
    msg = message.encode()
    stream = [f"commit refs/heads/b{n}\nmark :1\ncommitter T <t@example.com> {n} +0000\n".encode(),
              b"data %d\n%s\n" % (len(msg), msg)]  # fmt: skip
    if parent:
        stream.append(f"from {parent}\n".encode())
    for path, content in files.items():
        if content is None:
            stream.append(f"D {path}\n".encode())
            continue
        data = content if isinstance(content, bytes) else content.encode("utf-8")
        stream.append(
            f"M 100644 inline {path}\ndata {len(data)}\n".encode() + data + b"\n"
        )
    marks = repo.parent / "marks"
    subprocess.run(["git", "-C", str(repo), "fast-import", "--quiet", f"--export-marks={marks}"],
                   input=b"".join(stream), check=True, capture_output=True)  # fmt: skip
    sha = marks.read_text().split()[1]
    _COUNTER[repo] = sha
    return sha


def make_repo(tmp_path: Path, base: dict) -> tuple:
    repo = tmp_path / "repo"
    repo.mkdir(parents=True)
    git(repo, "init", "-q", "-b", "main")
    return repo, commit(repo, base, "base")


def branch_commit(repo: Path, start: str, files: dict, name: str) -> str:
    return commit(repo, files, name, parent=start)


def set_config(repo: Path, **values) -> None:
    with (repo / ".git" / "config").open("a", encoding="utf-8") as cfg:
        for key, value in values.items():
            section, name = key.split("__")
            cfg.write(f"[{section}]\n\t{name} = {value}\n")


def report(mod, capsys, repo, base, head, *extra, cmd="report") -> dict:
    rc = mod.main(
        [cmd, "--repo", str(repo), "--base", base, "--head", head, "--json", *extra]
    )
    out = capsys.readouterr().out
    assert rc == 0, out
    return json.loads(out)


def git_version() -> tuple:
    out = subprocess.run(["git", "--version"], capture_output=True, text=True).stdout
    found = re.search(r"(\d+)\.(\d+)", out)
    return tuple(map(int, found.groups())) if found else (0, 0)


#: The merged view runs `git merge-tree --write-tree`, which git 2.38 added.
needs_merge_tree = pytest.mark.skipif(
    git_version() < (2, 38), reason="merge-tree --write-tree needs git 2.38"
)


def rows_of(data, kind=None, status=None):
    return [
        r
        for r in data["rows"]
        if (kind is None or r["kind"] == kind)
        and (status is None or r["status"] == status)
    ]


def file_class(data, path):
    return next(f["class"] for f in data["files"] if f["path"] == path)


def abi_repo(tmp_path, extra=None):
    """base: builder + literal pin; returns (repo, base)."""
    return make_repo(tmp_path, {BUILDER: BUILD, PIN: PIN_TEST, **(extra or {})})


def test_reordered_builder_with_unmoved_pin_is_mismatch(mod, capsys, tmp_path):
    # catches: copy search that misses literal lists in test files
    repo, base = abi_repo(tmp_path)
    head = commit(repo, {BUILDER: BUILD_REORDERED})
    data = report(mod, capsys, repo, base, head)
    (row,) = rows_of(data, "kernargs", "mismatch")
    assert row["path"] == BUILDER
    assert [(c["path"], c["moved"]) for c in row["counterparts"]] == [(PIN, False)]
    assert data["rollup"] == "Runtime impact: BREAKS"


def test_builder_and_copies_updated_together_is_changed(mod, capsys, tmp_path):
    # catches: any list edit reported as a break
    repo, base = abi_repo(tmp_path)
    head = commit(repo, {BUILDER: BUILD_REORDERED, PIN: PIN_TEST_NEW})
    data = report(mod, capsys, repo, base, head)
    assert not rows_of(data, status="mismatch")
    (row,) = rows_of(data, "kernargs")
    assert row["status"] == "changed" and row["counterparts"][0]["moved"] is True


def test_comment_only_touch_of_pin_is_not_moved(mod, capsys, tmp_path):
    # catches: a comment edit of a counterpart counted as the counterpart following the producer
    repo, base = abi_repo(tmp_path)
    head = commit(repo, {BUILDER: BUILD_REORDERED, PIN: "# touched\n" + PIN_TEST})
    data = report(mod, capsys, repo, base, head)
    assert [r["path"] for r in rows_of(data, "kernargs", "mismatch")] == [BUILDER]


@needs_merge_tree
def test_pin_on_target_tip_only_is_mismatch_in_merged_view_only(mod, capsys, tmp_path):
    # catches: merged view not computed, or computed against the merge base
    repo, base = make_repo(tmp_path, {BUILDER: BUILD})
    head = branch_commit(repo, base, {BUILDER: BUILD_REORDERED}, "feature")
    tip = branch_commit(repo, base, {PIN: PIN_TEST}, "target")
    data = report(mod, capsys, repo, base, head, "--target-tip", tip)
    (bad,) = rows_of(data, "kernargs", "mismatch")
    assert bad["merged_only"] and bad["view"] == "merged"
    assert [r["status"] for r in rows_of(data, "kernargs") if not r["merged_only"]] == [
        "changed"
    ]
    assert data["rollup"] == "Runtime impact: BREAKS"


@needs_merge_tree
def test_merge_conflict_on_a_surface_file_marks_the_merged_view_changed(
    mod, capsys, tmp_path
):
    # catches: a crash on conflict, a clean NONE when the race cannot be excluded, or rows
    # read from a file full of conflict markers
    repo, base = make_repo(tmp_path, {BUILDER: BUILD})
    head = branch_commit(
        repo, base, {BUILDER: BUILD.replace("scale", "scale_a")}, "feature"
    )
    tip = branch_commit(
        repo, base, {BUILDER: BUILD.replace("scale", "scale_b")}, "target"
    )
    data = report(mod, capsys, repo, base, head, "--target-tip", tip)
    merged = next(v for v in data["views"] if v["label"] == "merged")
    assert (
        merged["status"] == "conflicted"
        and "conflict" in merged["reason"]
        and BUILDER in merged["reason"]
    )
    assert data["rollup"] != "Runtime impact: NONE (1 files inspected)"
    merged_rows = [r for r in data["rows"] if r["view"] == "merged"]
    assert [(r["path"], r["status"]) for r in merged_rows] == [
        ("(merged view)", "changed")
    ]


@needs_merge_tree
def test_conflict_elsewhere_still_finds_the_merged_view_race(mod, capsys, tmp_path):
    # catches: one conflicted file, even one no runtime reads, discarding the whole merged
    # view and with it a pin race on files that merged cleanly
    doc = "AGENTS.md"
    repo, base = make_repo(tmp_path, {BUILDER: BUILD, doc: "a\n"})
    head = branch_commit(repo, base, {BUILDER: BUILD_REORDERED, doc: "b\n"}, "feature")
    tip = branch_commit(repo, base, {PIN: PIN_TEST, doc: "c\n"}, "target")
    data = report(mod, capsys, repo, base, head, "--target-tip", tip)
    merged = next(v for v in data["views"] if v["label"] == "merged")
    assert merged["status"] == "conflicted" and doc in merged["reason"]
    (bad,) = rows_of(data, "kernargs", "mismatch")
    assert bad["merged_only"] and bad["view"] == "merged"
    (stand_in,) = [r for r in data["rows"] if r["path"] == "(merged view)"]
    assert stand_in["status"] == "outside"
    assert data["rollup"] == "Runtime impact: BREAKS"


def test_static_cpp_list_disagreeing_with_builder_is_mismatch(mod, capsys, tmp_path):
    # catches: static KernelArgument lists not parsed
    repo, base = abi_repo(tmp_path, {PACK: PACK_STATIC})
    head = commit(repo, {BUILDER: BUILD_REORDERED})
    data = report(mod, capsys, repo, base, head)
    paths = {
        c["path"]
        for r in rows_of(data, "kernargs", "mismatch")
        for c in r["counterparts"]
    }
    assert paths == {PACK, PIN}


def test_declared_pair_checks_static_list_and_flags_dynamic(mod, capsys, tmp_path):
    # catches: declared launch_surface pairs unused; a dynamic signature read as agreeing
    repo, base = abi_repo(tmp_path, {PACK: PACK_STATIC, MANIFEST: MANIFEST_YAML})
    head = commit(
        repo,
        {PACK: PACK_STATIC.replace("PTR, 0", "PTR, 0 ").replace('"k_ptr"', '"k_ptr2"')},
    )
    data = report(mod, capsys, repo, base, head)
    (row,) = rows_of(data, "kernargs", "mismatch")
    assert row["path"] == PACK and "disagrees" in row["reason"]
    repo2, base2 = abi_repo(
        tmp_path / "dyn", {PACK: PACK_DYNAMIC, MANIFEST: MANIFEST_YAML}
    )
    head2 = commit(repo2, {PACK: PACK_DYNAMIC + "// edit\nint x = 1;\n"})
    data2 = report(mod, capsys, repo2, base2, head2)
    dynamic = [r for r in rows_of(data2, "kernargs") if "dynamic" in r["reason"]]
    assert dynamic and not rows_of(data2, status="mismatch")
    assert data2["rollup"].startswith("Runtime impact: NEEDS-DEVICE gfx950")


def test_cpp_string_literal_edit_is_code_not_whitespace(mod, capsys, tmp_path):
    # catches: whitespace runs inside a literal collapsed like code ("attn  fwd" == "attn fwd")
    repo, base = make_repo(
        tmp_path, {PACK: 'const char* kName = "attn  fwd";\nint f() { return 1; }\n'}
    )
    head = commit(
        repo, {PACK: 'const char* kName = "attn fwd";\nint f() { return 1; }\n'}
    )
    assert (
        file_class(report(mod, capsys, repo, base, head, cmd="files"), PACK) == "code"
    )
    spaced = commit(
        repo, {PACK: 'const char* kName = "attn fwd";\nint   f()  {  return 1;   }\n'}
    )
    assert (
        file_class(report(mod, capsys, repo, head, spaced, cmd="files"), PACK)
        == "whitespace-only"
    )


def test_json_type_change_is_code_and_key_reorder_is_data_equal(mod, capsys, tmp_path):
    # catches: JSON compared without types (3 == 3.0); key order read as change
    repo, base = make_repo(tmp_path, {KDP: '{"a": 3, "b": [1, 2]}\n'})
    typed = commit(repo, {KDP: '{"a": 3.0, "b": [1, 2]}\n'})
    data = report(mod, capsys, repo, base, typed, cmd="data")
    assert (
        file_class(report(mod, capsys, repo, base, typed, cmd="files"), KDP) == "code"
    )
    assert [r["status"] for r in data["rows"]] == ["changed"]
    reordered = commit(repo, {KDP: '{"b": [1, 2], "a": 3.0}\n'})
    assert (
        file_class(report(mod, capsys, repo, typed, reordered, cmd="files"), KDP)
        == "data-equal"
    )
    assert [
        r["status"]
        for r in report(mod, capsys, repo, typed, reordered, cmd="data")["rows"]
    ] == ["inert"]


def test_removed_function_with_reader_is_mismatch_docstring_mention_is_not(
    mod, capsys, tmp_path
):
    # catches: word-match readers (docstrings) and removals with a live importer missed
    util = "def helper():\n    return 1\n\n\ndef keep():\n    return 2\n"
    used = "from hkp_pack.util import helper\n\n\ndef test_it():\n    assert helper() == 1\n"
    repo, base = make_repo(tmp_path, {UTIL: util, READER: used})
    head = commit(repo, {UTIL: "def keep():\n    return 2\n"})
    data = report(mod, capsys, repo, base, head)
    (row,) = rows_of(data, "symbols", "mismatch")
    assert row["name"] == "helper" and {c["path"] for c in row["counterparts"]} == {
        READER
    }
    docs_only = 'def test_it():\n    """No longer calls helper()."""\n'
    repo2, base2 = make_repo(tmp_path / "doc", {UTIL: util, READER: docs_only})
    head2 = commit(repo2, {UTIL: "def keep():\n    return 2\n"})
    assert not rows_of(report(mod, capsys, repo2, base2, head2), "symbols")


def test_removed_override_is_not_removed_while_a_base_defines_it(mod, capsys, tmp_path):
    # catches: a method dropped from a subclass reported removed although a base still provides it
    pkg = HKP + "descriptor-packaging/python/hkp_pack/"
    base_py = "class Base:\n    def helper(self):\n        return 1\n"
    sub_py = "from .base import Base\n\n\nclass Sub(Base):\n    def helper(self):\n        return 2\n"
    bare_sub = "from .base import Base\n\n\nclass Sub(Base):\n    pass\n"
    used = (
        "from hkp_pack.sub import Sub\n\n\ndef test_it():\n    assert Sub().helper()\n"
    )
    files = {pkg + "base.py": base_py, pkg + "sub.py": sub_py, READER: used}
    repo, base = make_repo(tmp_path / "a", files)
    head = commit(repo, {pkg + "sub.py": bare_sub})
    assert not rows_of(report(mod, capsys, repo, base, head), "symbols")
    repo, base = make_repo(tmp_path / "b", files)
    head = commit(
        repo, {pkg + "sub.py": bare_sub, pkg + "base.py": "class Base:\n    pass\n"}
    )
    mismatched = rows_of(report(mod, capsys, repo, base, head), "symbols", "mismatch")
    assert "Sub.helper" in {r["name"] for r in mismatched}
    unknown = sub_py.replace(
        "from .base import Base", "from vendor import Mystery"
    ).replace("(Base)", "(Mystery)")
    repo, base = make_repo(tmp_path / "c", {**files, pkg + "sub.py": unknown})
    head = commit(
        repo,
        {
            pkg
            + "sub.py": unknown.replace(
                "    def helper(self):\n        return 2\n", "    pass\n"
            )
        },
    )
    (row,) = rows_of(report(mod, capsys, repo, base, head), "symbols")
    assert row["status"] == "changed" and row["name"] == "Sub.helper"


def test_generic_target_member_removed_names_target_and_member(mod, capsys, tmp_path):
    # catches: membership diff absent; a data-equal call on a changed table
    table = {"schemaVersion": 1, "generics": {"gfx11-generic": ["gfx1100", "gfx1151"]}}
    repo, base = make_repo(tmp_path, {GENERIC: json.dumps(table)})
    table["generics"]["gfx11-generic"] = ["gfx1100"]
    head = commit(repo, {GENERIC: json.dumps(table)})
    (row,) = rows_of(report(mod, capsys, repo, base, head, cmd="data"))
    assert (
        row["name"] == "gfx11-generic:gfx1151"
        and "gfx11-generic" in row["reason"]
        and "gfx1151" in row["reason"]
    )
    assert row["status"] == "changed"


def test_empty_diff_is_an_error_never_none(mod, capsys, tmp_path):
    # catches: an empty diff reported as NONE
    repo, base = abi_repo(tmp_path)
    head = commit(repo, {}, "empty")
    assert (
        mod.main(["report", "--repo", str(repo), "--base", base, "--head", head]) == 1
    )
    captured = capsys.readouterr()
    assert captured.err.startswith("impact: ") and len(captured.err.splitlines()) == 1
    assert "NONE" not in captured.out


def test_user_git_config_does_not_change_results(mod, capsys, tmp_path):
    # catches: parsing that breaks under diff.noprefix, mnemonicPrefix or grep.column
    repo, base = abi_repo(tmp_path)
    set_config(
        repo,
        diff__noprefix="true",
        diff__mnemonicPrefix="true",
        grep__column="true",
        grep__lineNumber="true",
    )
    head = commit(repo, {BUILDER: BUILD_REORDERED})
    data = report(mod, capsys, repo, base, head)
    assert [r["path"] for r in rows_of(data, "kernargs", "mismatch")] == [BUILDER]
    assert rows_of(data, "kernargs", "mismatch")[0]["line"] == 1


def test_surface_code_not_understood_is_changed_and_comment_edits_are_inert(
    mod, capsys, tmp_path
):
    # catches: path-only inertness; a surface file that cannot be read reported inert
    repo, base = make_repo(tmp_path, {HEADER: "// a\nint f();\n", PACK: "int g();\n"})
    head = commit(repo, {HEADER: "// b\nint f();\n", PACK: b"\xff\xfe\x00bin"})
    data = report(mod, capsys, repo, base, head)
    assert {r["path"]: r["status"] for r in data["rows"]} == {
        HEADER: "inert",
        PACK: "changed",
    }
    comment = commit(repo, {HEADER: "// c\nint f();\n"})
    data = report(mod, capsys, repo, head, comment)
    assert data["rollup"] == "Runtime impact: NONE (1 files inspected)"


def test_no_surface_file_is_na(mod, capsys, tmp_path):
    # catches: docs and test-only diffs reported as a runtime impact
    repo, base = make_repo(tmp_path, {"projects/hipdnn/docs/x.md": "a\n", PIN: "# a\n"})
    head = commit(repo, {"projects/hipdnn/docs/x.md": "b\n", PIN: "# b\n"})
    data = report(mod, capsys, repo, base, head)
    assert {r["status"] for r in data["rows"]} == {"outside"}
    assert data["rollup"] == "Runtime impact: N/A (no surface file)"


def test_ancestor_init_of_a_consumed_module_is_consumed(mod, capsys, tmp_path):
    # catches: import_module running a package __init__ that no descriptor names
    base_files = {
        BUILDER: BUILD,
        KDP: KDP_JSON,
        KERNELS_INIT: "VERSION = 1\n",
        OTHER_KERNEL: "def f():\n    return 1\n",
    }
    repo, base = make_repo(tmp_path, base_files)
    head = commit(
        repo, {KERNELS_INIT: "VERSION = 2\n", OTHER_KERNEL: "def f():\n    return 2\n"}
    )
    data = report(mod, capsys, repo, base, head)
    status = {r["path"]: r["status"] for r in rows_of(data, "file")}
    assert status[KERNELS_INIT] == "changed"
    assert status[OTHER_KERNEL] == "inert"


def tree_of(repo, rev) -> str:
    return git(repo, "rev-parse", f"{rev}^{{tree}}")


def family(**fields) -> dict:
    """One emitted family of the builder, every variant equal unless `fields` say otherwise;
    `source` is relative to the rocKE library, as descriptors name it."""
    fam = dict(arch="gfx950", source="kernels/gfx950/attn.py", builder="build_attn", kdp=KDP,
               spec_origin="kdp-in-git", variants={"base": 1, "head": 1}, only_in_base=[],
               only_in_head=[], params_changed=[], ir_changed=[], comgr_changed=[],
               params={"base": None, "head": None}, companions={"base": None, "head": None},
               failures={"base": {}, "head": {}})  # fmt: skip
    fam.update(fields)
    return fam


def write_emit(path, repo, base, head, families=None, tables=(), **fields):
    """An impact_emit document made for base..head, holding `families` (default: one family
    built from `fields`) and the predicate `tables`."""
    doc = {"schema": 6, "tool": "impact_emit", "flavor": "llvm23", "base": base, "head": head,
           "base_tree": tree_of(repo, base), "head_tree": tree_of(repo, head),
           "families": [family(**fields)] if families is None else families,
           "predicate_tables": list(tables), "not_inspected": [], "seconds": 1.0}  # fmt: skip
    Path(path).write_text(json.dumps(doc), encoding="utf-8")
    return str(path)


def table(findings=(), **fields) -> dict:
    """One predicate table of the builder, tabled at base too, holding `findings`."""
    t = dict(arch="gfx950", source="kernels/gfx950/attn.py", builder="build_attn", inner="",
             predicate="supports_attn", rows=12, skipped="", truncated=False, at_base=True,
             findings=list(findings))  # fmt: skip
    t.update(fields)
    return t


def finding(check="builder", field="tile", at_base=False, **fields) -> dict:
    f = dict(check=check, field=field, values=[24], seed="tile=16", at_base=at_base,
             detail="supports_attn accepts it; build_attn raises AssertionError: tile")  # fmt: skip
    f.update(fields)
    return f


def test_predicate_tables_are_listed_new_first_and_never_move_a_row_or_the_rollup(
    mod, capsys, tmp_path
):
    # catches: a pack-time table finding turned into a row (changing the rollup), a
    # pre-existing finding, or an older one on a builder that first ships now, counted as new,
    # a finding on a builder the change edits counted as an older one, or the tables dropped
    repo, base = make_repo(tmp_path, {BUILDER: BUILD, KDP: KDP_JSON})
    head = commit(repo, {BUILDER: BODY_EDIT})  # edits build_attn
    plain = write_emit(tmp_path / "plain.json", repo, base, head)
    tables = [table([finding(at_base=True, field="n", check="sign", values=[0, -1])]),
              table([finding(field="block")], inner="build_new", at_base=False),
              table([finding(field="k")], at_base=False),
              table([finding()], inner="build_reduce", predicate="supports_reduce")]  # fmt: skip
    with_tables = write_emit(tmp_path / "t.json", repo, base, head, tables=tables)
    a = report(mod, capsys, repo, base, head, "--emit", plain)
    b = report(mod, capsys, repo, base, head, "--emit", with_tables)
    assert (a["rows"], a["rollup"]) == (b["rows"], b["rollup"])
    assert b["predicate_tables"] == tables and a["predicate_tables"] == []
    argv = [
        "report",
        "--repo",
        str(repo),
        "--base",
        base,
        "--head",
        head,
        "--emit",
        with_tables,
    ]
    assert mod.main(argv) == 0
    text = capsys.readouterr().out
    assert "2 new, 1 first shipped, 1 at base" in text
    new_tabled = text.index("| tile | 24 | new |")
    new_edited = text.index("| k | 24 | new |")
    first_ship = text.index("| block | 24 | first shipped |")
    old = text.index("| sign | n | 0, -1 | at base |")
    assert (
        max(new_tabled, new_edited) < first_ship < old < text.index("Runtime impact:")
    )
    # the pack-time line sits right above the runtime verdict, which stays the last line
    assert text.rstrip().splitlines()[-2:] == [
        "Pack-time: NEW 2, FIRST-SHIPPED 1",
        b["rollup"],
    ]
    assert b["pack_time"] == "Pack-time: NEW 2, FIRST-SHIPPED 1"
    assert a["pack_time"] == "Pack-time: NOT RUN (no shipped rocKE builder to table)"
    static = report(mod, capsys, repo, base, head)
    assert static["pack_time"] == "Pack-time: NOT RUN (emitter not run)"


@pytest.mark.parametrize(
    "tables, line",
    [
        ([table([finding(at_base=True)])], "Pack-time: CLEAN (1 tables)"),
        ([table([finding(at_base=False)], at_base=False)], "Pack-time: FIRST-SHIPPED 1"),
        ([table([finding()]), table(skipped="no support predicate takes its spec")],
         "Pack-time: NEW 1; not run for 1 of 2 tables (no support predicate takes its spec)"),
        ([table(), table(truncated=True)],
         "Pack-time: NOT RUN for 1 of 2 tables (truncated); no finding in the rest"),
    ],
    ids=["pre-existing-only-is-clean", "first-shipped", "new-with-a-skipped-table",
         "truncated-is-never-clean"],
)  # fmt: skip
def test_pack_time_line_counts_only_what_the_change_ships_and_never_reads_clean_unrun(
    mod, tables, line
):
    # catches: a pre-existing finding counted as new, a newly shipped older defect hidden,
    # or a skipped or truncated table reported as CLEAN
    assert mod.pack_time(tables) == line


def test_emit_fold_equal_variants_make_shipped_module_edits_inert(
    mod, capsys, tmp_path
):
    # catches: a body edit of a shipped module always NEEDS-DEVICE even with proof of equal IR
    repo, base = make_repo(tmp_path, {BUILDER: BUILD, KDP: KDP_JSON})
    head = commit(repo, {BUILDER: BUILD.replace("return b", "x = 1\n    return b")})
    plain = report(mod, capsys, repo, base, head)
    assert plain["rollup"] == "Runtime impact: NEEDS-DEVICE gfx950"
    equal = report(
        mod,
        capsys,
        repo,
        base,
        head,
        "--emit",
        write_emit(tmp_path / "eq.json", repo, base, head),
    )
    assert equal["rollup"] == "Runtime impact: NONE (1 files inspected)"
    changed = report(
        mod,
        capsys,
        repo,
        base,
        head,
        "--emit",
        write_emit(tmp_path / "ir.json", repo, base, head, ir_changed=["v"]),
    )
    assert changed["rollup"] == "Runtime impact: NEEDS-DEVICE gfx950"


def test_emit_params_changed_vs_unchanged_static_list_is_mismatch(
    mod, capsys, tmp_path
):
    # catches: emitted params never compared with the native pack's static list; mismatch downgraded
    repo, base = make_repo(tmp_path, {BUILDER: BUILD, KDP: KDP_JSON, PACK: PACK_STATIC})
    head = commit(repo, {BUILDER: BUILD.replace("return b", "x = 1\n    return b")})
    wider = [["q_ptr", "ptr"], ["k_ptr", "ptr"], ["batch", "i32"], ["scale", "float"]]
    data = report(mod, capsys, repo, base, head, "--emit",
                  write_emit(tmp_path / "p.json", repo, base, head, params_changed=["v"], params={"base": None, "head": wider}))  # fmt: skip
    (row,) = rows_of(data, "kernargs", "mismatch")
    assert row["path"] == PACK and "batch" in row["reason"]
    assert data["rollup"] == "Runtime impact: BREAKS"
    # the same params as the static list: consistent, so changed rather than mismatch
    same = [["q_ptr", "ptr"], ["k_ptr", "ptr"], ["scale", "float"]]
    data = report(mod, capsys, repo, base, head, "--emit",
                  write_emit(tmp_path / "s.json", repo, base, head, params_changed=["v"], params={"base": None, "head": same}))  # fmt: skip
    assert not rows_of(data, status="mismatch")
    assert data["rollup"] == "Runtime impact: NEEDS-DEVICE gfx950"
    # a static mismatch is never folded away by an otherwise equal emit
    repo2, base2 = make_repo(
        tmp_path / "keep", {BUILDER: BUILD, PIN: PIN_TEST, KDP: KDP_JSON}
    )
    head2 = commit(repo2, {BUILDER: BUILD_REORDERED})
    data = report(
        mod,
        capsys,
        repo2,
        base2,
        head2,
        "--emit",
        write_emit(tmp_path / "e2.json", repo2, base2, head2),
    )
    assert data["rollup"] == "Runtime impact: BREAKS"


BODY_EDIT = BUILD.replace("return b", "x = 1\n    return b")
GT_HEADER = "projects/hipdnn/plugin_sdk/include/hipdnn_plugin_sdk/GpuGenericTargets.hpp"
HKP_PACK = HKP + "descriptor-packaging/python/hkp_pack/"


def sig(name, names):
    """A static `KernelArgument` list function holding `names`, all 4-byte by-value."""
    items = ",\n            ".join(f'KernelArgument{{"by_value", F32, {8 * i}, "{n}"}}' for i, n in enumerate(names))  # fmt: skip
    return f"std::vector<KernelArgument> {name}()\n{{\n    return {{{items}}};\n}}\n"


def test_removed_function_keeps_its_importer_when_another_file_defines_the_name(
    mod, capsys, tmp_path
):
    # catches: any same-named def elsewhere read as "moved", dropping every live importer
    util = "def helper():\n    return 1\n\n\ndef keep():\n    return 2\n"
    used = "from hkp_pack.util import helper\n\n\ndef test_it():\n    assert helper() == 1\n"
    other = HKP_PACK + "other_util.py"
    files = {UTIL: util, READER: used, other: "def helper():\n    return 3\n"}
    repo, base = make_repo(tmp_path / "a", files)
    head = commit(repo, {UTIL: "def keep():\n    return 2\n"})
    data = report(mod, capsys, repo, base, head)
    (row,) = rows_of(data, "symbols", "mismatch")
    assert row["name"] == "helper" and {c["path"] for c in row["counterparts"]} == {
        READER
    }
    # a real move: the reader now imports the new home, so nothing reads the old one
    repo, base = make_repo(tmp_path / "b", {UTIL: util, READER: used})
    moved = {UTIL: "def keep():\n    return 2\n", other: "def helper():\n    return 1\n",
             READER: used.replace("hkp_pack.util", "hkp_pack.other_util")}  # fmt: skip
    head = commit(repo, moved)
    assert not rows_of(report(mod, capsys, repo, base, head), "symbols", "mismatch")


def test_generic_targets_header_code_edit_is_changed_not_na(mod, capsys, tmp_path):
    # catches: the header tagged a surface but dropped as if it were the JSON table
    text = "inline bool isGeneric(int a) { return a > 3; }\n"
    repo, base = make_repo(tmp_path, {GT_HEADER: text})
    head = commit(repo, {GT_HEADER: text.replace("> 3", "> 4")})
    data = report(mod, capsys, repo, base, head)
    assert [r["status"] for r in data["rows"] if r["path"] == GT_HEADER] == ["changed"]
    assert data["rollup"].startswith("Runtime impact: NEEDS-DEVICE")


def test_emit_made_for_another_base_or_head_is_refused(mod, capsys, tmp_path):
    # catches: a previous round's emit.json folded into this round's report
    repo, base = make_repo(tmp_path, {BUILDER: BUILD, KDP: KDP_JSON})
    old = commit(repo, {BUILDER: BODY_EDIT})
    head = commit(repo, {BUILDER: BODY_EDIT.replace("x = 1", "x = 2")})
    stale = write_emit(tmp_path / "stale.json", repo, base, old)
    argv = [
        "report",
        "--repo",
        str(repo),
        "--base",
        base,
        "--head",
        head,
        "--emit",
        stale,
    ]
    assert mod.main(argv) == 1
    captured = capsys.readouterr()
    assert captured.err.startswith("impact: ") and "Runtime impact" not in captured.out


@pytest.mark.parametrize(
    "spoil",
    [
        lambda d: d.update(schema=4),
        lambda d: d.update(not_inspected={}),
        lambda d: d["families"][0].update(failures=[]),
        lambda d: d["families"][0].pop("variants"),
        lambda d: d["families"][0].update(params={"base": None, "head": "q_ptr"}),
        lambda d: d["families"][0].pop("companions"),
        lambda d: d["families"][0].update(
            companions={"base": None, "head": {"reduce": None}}
        ),
        lambda d: d.pop("predicate_tables"),
        lambda d: d.update(predicate_tables=[table([finding(check="maybe")])]),
        lambda d: d.update(predicate_tables=[table([finding(values=["24"])])]),
        lambda d: d.update(predicate_tables=[table(rows=None)]),
        lambda d: d.update(
            predicate_tables=[{k: v for k, v in table().items() if k != "at_base"}]
        ),
    ],
    ids=[
        "schema-4-without-tables",
        "not-inspected-dict",
        "failures-list",
        "no-variants",
        "params-str",
        "no-companions",
        "companion-without-params",
        "no-predicate-tables",
        "table-finding-unknown-check",
        "table-finding-str-value",
        "table-without-rows",
        "table-without-at-base",
    ],
)
def test_malformed_emit_exits_one_instead_of_folding_or_crashing(
    mod, capsys, tmp_path, spoil
):
    # catches: a malformed emit crashing with a traceback, or folding on missing fields
    repo, base = make_repo(tmp_path, {BUILDER: BUILD, KDP: KDP_JSON})
    head = commit(repo, {BUILDER: BODY_EDIT})
    path = Path(write_emit(tmp_path / "e.json", repo, base, head))
    doc = json.loads(path.read_text(encoding="utf-8"))
    spoil(doc)
    path.write_text(json.dumps(doc), encoding="utf-8")
    argv = [
        "report",
        "--repo",
        str(repo),
        "--base",
        base,
        "--head",
        head,
        "--emit",
        str(path),
    ]
    assert mod.main(argv) == 1
    assert capsys.readouterr().err.startswith("impact: ")


def test_emit_with_no_families_proves_nothing(mod, capsys, tmp_path):
    # catches: an empty family list read as "every shipped variant equal"
    repo, base = make_repo(tmp_path, {BUILDER: BUILD, KDP: KDP_JSON})
    head = commit(repo, {BUILDER: BODY_EDIT})
    emit = write_emit(tmp_path / "none.json", repo, base, head, families=[])
    data = report(mod, capsys, repo, base, head, "--emit", emit)
    assert data["rollup"] == "Runtime impact: NEEDS-DEVICE gfx950"


@pytest.mark.parametrize("key", ["only_in_base", "only_in_head"])
def test_emit_with_an_added_or_removed_variant_does_not_fold(
    mod, capsys, tmp_path, key
):
    # catches: a variant-set change ignored when deciding every shipped variant is equal
    repo, base = make_repo(tmp_path, {BUILDER: BUILD, KDP: KDP_JSON})
    head = commit(repo, {BUILDER: BODY_EDIT})
    emit = write_emit(tmp_path / "e.json", repo, base, head, **{key: ["v2"]})
    data = report(mod, capsys, repo, base, head, "--emit", emit)
    assert data["rollup"] == "Runtime impact: NEEDS-DEVICE gfx950"


@pytest.mark.parametrize(
    "fam",
    [
        family(arch="gfx942", source="kernels/gfx942/other.py", builder="build_other"),
        family(variants={"base": 0, "head": 0}),
    ],
    ids=["unrelated-source", "no-variants-built"],
)
def test_emit_folds_only_rows_a_built_family_imports(mod, capsys, tmp_path, fam):
    # catches: one quiet family, or an empty one, folding every shipped-module row
    other = "def build_other(b, spec):\n    return b\n"
    repo, base = make_repo(
        tmp_path, {BUILDER: BUILD, KDP: KDP_JSON, OTHER_KERNEL: other}
    )
    head = commit(repo, {BUILDER: BODY_EDIT})
    emit = write_emit(tmp_path / "e.json", repo, base, head, families=[fam])
    data = report(mod, capsys, repo, base, head, "--emit", emit)
    assert data["rollup"] == "Runtime impact: NEEDS-DEVICE gfx950"


def test_declared_static_list_reordered_against_builder_is_mismatch(
    mod, capsys, tmp_path
):
    # catches: the declared-pair check comparing names as a set rather than in order
    repo, base = make_repo(
        tmp_path, {BUILDER: BUILD, PACK: PACK_STATIC, MANIFEST: MANIFEST_YAML}
    )
    swapped = PACK_STATIC.replace('"q_ptr"', "@@").replace('"k_ptr"', '"q_ptr"').replace("@@", '"k_ptr"')  # fmt: skip
    head = commit(repo, {PACK: swapped})
    data = report(mod, capsys, repo, base, head)
    assert [r["path"] for r in rows_of(data, "kernargs", "mismatch")] == [PACK]


@pytest.mark.parametrize(
    "names", [["scale", "stride"], ["q_ptr", "k_ptr", "a", "b", "c", "d"]]
)
def test_unrelated_static_list_in_the_same_pack_is_not_a_mismatch(
    mod, capsys, tmp_path, names
):
    # catches: `related` loosened to one shared name, or without its half-overlap rule
    pack = PACK_STATIC + "\n" + sig("otherSignature", names)
    repo, base = make_repo(
        tmp_path, {BUILDER: BUILD, PACK: pack, MANIFEST: MANIFEST_YAML}
    )
    head = commit(repo, {BUILDER: BODY_EDIT})
    data = report(mod, capsys, repo, base, head)
    assert not rows_of(data, status="mismatch")
    assert data["rollup"] == "Runtime impact: NEEDS-DEVICE gfx950"


def test_type_only_builder_change_against_declared_static_list_is_mismatch(
    mod, capsys, tmp_path
):
    # catches: a declared pair compared by names only and reported as agreeing
    repo, base = abi_repo(tmp_path, {PACK: PACK_STATIC, MANIFEST: MANIFEST_YAML})
    head = commit(repo, {BUILDER: BUILD.replace('"scale", F32', '"scale", I64')})
    data = report(mod, capsys, repo, base, head)
    (row,) = rows_of(data, "kernargs", "mismatch")
    assert row["path"] == PACK and "scale" in row["reason"]
    assert data["rollup"] == "Runtime impact: BREAKS"


@pytest.mark.parametrize(
    "before, after",
    [
        ("SC = F32\n\n\n" + BUILD.replace('"scale", F32', '"scale", SC'),
         "SC = I64\n\n\n" + BUILD.replace('"scale", F32', '"scale", SC')),
        (BUILD, BUILD.replace('    b.param("scale", F32)\n',
                              '    if spec.scaled:\n        b.param("scale", F32)\n')),
    ],
    ids=["type-in-a-variable", "parameter-made-conditional"],
)  # fmt: skip
def test_builder_list_change_with_the_same_names_is_a_kernargs_row(
    mod, capsys, tmp_path, before, after
):
    # catches: a type held in a variable, or a change in which params are conditional, unseen
    repo, base = make_repo(tmp_path, {BUILDER: before})
    head = commit(repo, {BUILDER: after})
    rows = rows_of(report(mod, capsys, repo, base, head), "kernargs")
    assert [(r["name"], r["status"]) for r in rows] == [("build_attn", "changed")]


def test_declared_mirror_with_no_comparable_list_stays_visible(mod, capsys, tmp_path):
    # catches: a declared C++ list sharing fewer than two names skipped without a row
    pack = sig("staleSignature", ["scale", "stride"])
    repo, base = make_repo(
        tmp_path, {BUILDER: BUILD, PACK: pack, MANIFEST: MANIFEST_YAML}
    )
    head = commit(repo, {BUILDER: BODY_EDIT})
    rows = [r for r in rows_of(report(mod, capsys, repo, base, head), "kernargs") if r["path"] == PACK]  # fmt: skip
    assert [r["status"] for r in rows] == ["changed"]


def manifest(*surfaces, source=None) -> str:
    """An engine manifest with `(name, python_source, cpp_mirror)` surfaces and, when given, the
    `(source, builder)` the packer compiles."""
    lines = ["arch: gfx950", f"provider_root: {HKP.rstrip('/')}"]
    if source:
        lines += [f"source: {source[0]}", f"builder: {source[1]}"]
    lines.append("launch_surface:")
    for name, locator, mirror in surfaces:
        lines += [f"  - name: {name}", f"    python_source: {locator}", f"    cpp_mirror: {mirror}",
                  "    kmd_fields: []", "    guard: none", "    test: none"]  # fmt: skip
    return "\n".join(lines) + "\n"


def ptr_sig(name, names):
    """A static `KernelArgument` list function holding `names`, all pointers."""
    items = ",\n            ".join(f'KernelArgument{{"global_buffer", PTR, {8 * i}, "{n}"}}' for i, n in enumerate(names))  # fmt: skip
    return f"std::vector<KernelArgument> {name}()\n{{\n    return {{{items}}};\n}}\n"


GEOM = HKP + "src/engines/kernel_ingestor_engine/packs/Gfx950Geometry.hpp"
WITH_METHOD = (
    BUILD
    + "\n\nclass Tuning:\n    def launch_block(self):\n        return (64, 1, 1)\n"
)
TWO_METHODS = (
    WITH_METHOD
    + "\n\nclass Other:\n    def launch_block(self):\n        return (32, 1, 1)\n"
)
UNDER_TRY = (
    BUILD
    + "\n\ntry:\n    def launch_block():\n        return (64, 1, 1)\nexcept ImportError:\n    pass\n"
)


@pytest.mark.parametrize(
    "before, after, status",
    [(WITH_METHOD, WITH_METHOD.replace("(64, 1, 1)", "(128, 1, 1)"), "changed"),
     (WITH_METHOD, WITH_METHOD.replace("def launch_block", "def launch_blk"), "mismatch"),
     (TWO_METHODS, TWO_METHODS.replace("(32, 1, 1)", "(16, 1, 1)"), "changed"),
     (UNDER_TRY, UNDER_TRY.replace("(64, 1, 1)", "(128, 1, 1)"), "changed")],
    ids=["method-edited", "method-renamed", "second-same-named-method-edited",
         "def-under-module-level-try-edited"],
)  # fmt: skip
def test_launch_surface_naming_a_method_resolves_like_launch_surface_check(
    mod, capsys, tmp_path, before, after, status
):
    # catches: a python_source symbol looked up only at module level or only through def and
    # class bodies, so a method or a def under `try:` reads "missing" or goes unseen; only the
    # first of several same-named defs compared; or a renamed method no longer reported missing
    block = manifest(("block", "kernels/gfx950/attn.py:launch_block", GEOM))
    repo, base = make_repo(
        tmp_path, {BUILDER: before, GEOM: "int block();\n", MANIFEST: block}
    )
    head = commit(repo, {BUILDER: after})
    rows = rows_of(report(mod, capsys, repo, base, head), "surfaces")
    assert [(r["name"], r["status"]) for r in rows] == [("block:launch_block", status)]


SIG_FACTORY = HKP + "rocke/library/kernels/common/sig.py"
FACTORY = 'def attn_signature(dtype):\n    return SignatureBuilder().ptr("q_ptr", dtype).build()\n'
FACTORY_MANIFEST = manifest(
    ("kernargs", "kernels/common/sig.py:attn_signature", PACK),
    source=("kernels/gfx950/attn.py", "build_attn"),
)


@pytest.mark.parametrize(
    "edit, status, says",
    [({PACK: PACK_STATIC + "int unrelated = 1;\n"}, "changed", "the manifest declares attn_signature"),
     ({PACK: PACK_STATIC.replace('"q_ptr"', "@@").replace('"k_ptr"', '"q_ptr"').replace("@@", '"k_ptr"')},
      "mismatch", "disagrees with builder build_attn"),
     ({SIG_FACTORY: FACTORY.replace("def attn_signature", "def attn_sig")},
      "mismatch", "function attn_signature"),
     ({BUILDER: BODY_EDIT}, "changed", "the manifest declares attn_signature"),
     ({BUILDER: BUILD.replace('"scale", F32', '"scale", F64')}, "mismatch", "sizes do not")],
    ids=["mirror-edited", "mirror-reordered", "factory-renamed", "source-builder-edited",
         "source-builder-type-changed"],
)  # fmt: skip
def test_kernargs_pair_declaring_a_signature_factory_compares_the_manifest_builder(
    mod, capsys, tmp_path, edit, status, says
):
    # catches: a declared function with no `b.param` list reported as a missing builder, so a
    # SignatureBuilder factory reads BREAKS; the fallback hiding a real disagreement; or an edit
    # to the manifest's `source` builder alone not checking the pair
    repo, base = make_repo(tmp_path, {BUILDER: BUILD, SIG_FACTORY: FACTORY, PACK: PACK_STATIC,
                                      MANIFEST: FACTORY_MANIFEST})  # fmt: skip
    head = commit(repo, edit)
    rows = [r for r in rows_of(report(mod, capsys, repo, base, head), "kernargs") if r["path"] == PACK]  # fmt: skip
    assert [r["status"] for r in rows] == [status]
    assert says in rows[0]["reason"]


TWO_LAUNCHES = """\
def build_seg(b, spec):
    b.param("part_ptr", PTR)
    b.param("q_ptr", PTR)
    b.param("lens_ptr", PTR)
    b.param("scale", F32)
    return b


def build_reduce(b, spec):
    b.param("out_ptr", PTR)
    b.param("part_ptr", PTR)
    b.param("lens_ptr", PTR)
    return b
"""
SEG_SIG = ptr_sig("segSignature", ["part_ptr", "q_ptr", "lens_ptr"]).replace(
    '"lens_ptr"}',
    '"lens_ptr"},\n            KernelArgument{"by_value", F32, 24, "scale"}',
)


@pytest.mark.parametrize(
    "reduce_names, status",
    [(["out_ptr", "part_ptr", "lens_ptr"], "changed"), (["out_ptr", "lens_ptr"], "mismatch")],
    ids=["reduce-list-agrees", "reduce-list-drops-a-param"],
)  # fmt: skip
def test_multi_launch_pack_compares_each_list_with_its_own_builder(
    mod, capsys, tmp_path, reduce_names, status
):
    # catches: every static list of a multi-launch pack compared with the one declared builder,
    # so the reduce list reads as disagreeing with the segment builder; or a stale reduce list
    # no longer caught
    seg = manifest(("kernargs", "kernels/gfx950/attn.py:build_seg", PACK))
    pack = SEG_SIG + "\n" + ptr_sig("reduceSignature", reduce_names)
    repo, base = make_repo(tmp_path, {BUILDER: TWO_LAUNCHES, PACK: pack, MANIFEST: seg})
    head = commit(
        repo, {BUILDER: TWO_LAUNCHES.replace("return b", "x = 1\n    return b")}
    )
    rows = rows_of(report(mod, capsys, repo, base, head), "kernargs")
    by_func = {r["name"]: r for r in rows if r["path"] == PACK}
    assert by_func["declared:segSignature"]["status"] == "changed"
    reduce = by_func["declared:reduceSignature"]
    assert reduce["status"] == status and "build_reduce" in reduce["reason"]


@pytest.mark.parametrize(
    "added, status",
    [('    if spec.lse:\n        b.param("lse_ptr", PTR)\n', "changed"),
     ('    b.param("lse_ptr", PTR)\n', "mismatch"),
     ('    with b.scope():\n        b.param("lse_ptr", PTR)\n', "mismatch"),
     ('    try:\n        b.param("lse_ptr", PTR)\n    finally:\n        pass\n', "mismatch"),
     ('    if True:\n        b.param("lse_ptr", PTR)\n', "mismatch")],
    ids=["conditional-param-added", "unconditional-param-added", "under-with",
         "under-try-body", "under-if-true"],
)  # fmt: skip
def test_copy_without_a_newly_added_conditional_param_is_not_a_mismatch(
    mod, capsys, tmp_path, added, status
):
    # catches: a copy of the list without an optional param, which variants that do not enable
    # it still pass, read as a break; or a copy missing a required new param read as fine,
    # including one under a `with`, a `try` body or `if True:`, which always run
    repo, base = abi_repo(tmp_path)
    head = commit(
        repo, {BUILDER: BUILD.replace("    return b", added + "    return b")}
    )
    (row,) = rows_of(report(mod, capsys, repo, base, head), "kernargs")
    assert row["status"] == status and row["counterparts"][0]["path"] == PIN


@pytest.mark.parametrize(
    "reduce_params, status",
    [([["out_ptr", "ptr"], ["part_ptr", "ptr"], ["lens_ptr", "ptr"]], None),
     ([["out_ptr", "ptr"], ["part_ptr", "ptr"], ["lens_ptr", "ptr"], ["lse_ptr", "ptr"]], "mismatch")],
    ids=["companion-agrees", "companion-gains-a-param"],
)  # fmt: skip
def test_emit_fold_compares_each_companion_launch_with_its_static_list(
    mod, capsys, tmp_path, reduce_params, status
):
    # catches: only a KernelModule's primary launch compared with the pack, so a companion's
    # changed kernargs read as consistent; or a pack named for no arch, which only the
    # manifest's `source` builder can pair, left unpaired
    pack = HKP + "src/engines/kernel_ingestor_engine/packs/AttnNative.cpp"
    lists = (
        PACK_STATIC
        + "\n"
        + ptr_sig("reduceSignature", ["out_ptr", "part_ptr", "lens_ptr"])
    )
    declared = FACTORY_MANIFEST.replace(PACK, pack)
    repo, base = make_repo(tmp_path, {BUILDER: BUILD, KDP: KDP_JSON, SIG_FACTORY: FACTORY,
                                      pack: lists, MANIFEST: declared})  # fmt: skip
    head = commit(repo, {BUILDER: BODY_EDIT})
    primary = [["q_ptr", "ptr"], ["k_ptr", "ptr"], ["scale", "float"]]
    emit = write_emit(tmp_path / "m.json", repo, base, head, params_changed=["v"],
                      params={"base": None, "head": primary},
                      companions={"base": None, "head": {"reduce": reduce_params}})  # fmt: skip
    data = report(mod, capsys, repo, base, head, "--emit", emit)
    bad = rows_of(data, "kernargs", "mismatch")
    assert [r["status"] for r in bad] == ([status] if status else [])
    if status:
        assert "build_attn[reduce]" in bad[0]["reason"] and bad[0]["path"] == pack


@pytest.mark.parametrize(
    "before, after",
    [
        ("// note\nint x = 1;\n", "// note \\\nint x = 1;\n"),
        ('auto s = u8R"(a"b // c)";\n', 'auto s = u8R"(a"b // d)";\n'),
        ('auto s = R"(a\n  b)";\n', 'auto s = R"(a\n b)";\n'),
    ],
    ids=["comment-splices-next-line", "prefixed-raw-string", "multi-line-raw-string"],
)
def test_cpp_edits_behind_splices_and_raw_strings_are_code(
    mod, capsys, tmp_path, before, after
):
    # catches: a `//` comment ended before a `\`-newline, or raw strings read as plain strings
    repo, base = make_repo(tmp_path, {PACK: before})
    head = commit(repo, {PACK: after})
    data = report(mod, capsys, repo, base, head, cmd="files")
    assert file_class(data, PACK) == "code"


def test_dependency_pin_is_left_to_deps_and_named_in_the_rollup(mod, capsys, tmp_path):
    # catches: requirements.txt read as documentation, so a pin bump reads as plain N/A
    req = HKP + "rocke/platform/requirements.txt"
    repo, base = make_repo(tmp_path, {req: "numpy==1.26\n"})
    head = commit(repo, {req: "numpy==2.0\n"})
    data = report(mod, capsys, repo, base, head)
    (row,) = data["rows"]
    assert row["status"] == "outside" and "DEPS" in row["reason"]
    assert data["rollup"].startswith("Runtime impact: N/A") and "DEPS" in data["rollup"]


def test_method_removed_from_a_base_read_only_through_a_subclass_is_changed(
    mod, capsys, tmp_path
):
    # catches: a removed method whose readers never name its class reported as no impact, or
    # any same-named attribute read anywhere (a dict's `.helper`) taken for a reader
    files = {
        HKP_PACK + "base.py": "class Base:\n    def helper(self):\n        return 1\n",
        HKP_PACK + "sub.py": "from .base import Base\n\n\nclass Sub(Base):\n    pass\n",
        HKP_PACK + "cfg.py": "def pick(d):\n    return d.helper()\n",
        READER: "from hkp_pack.sub import Sub\n\n\ndef test_it():\n    assert Sub().helper()\n",
        HKP
        + "descriptor-packaging/tests/test_dotted.py": (
            "import hkp_pack.sub\n\n\ndef test_it():\n    assert hkp_pack.sub.Sub().helper()\n"
        ),
    }
    repo, base = make_repo(tmp_path, files)
    head = commit(repo, {HKP_PACK + "base.py": "class Base:\n    pass\n"})
    (row,) = rows_of(report(mod, capsys, repo, base, head), "symbols")
    assert (row["name"], row["status"]) == ("Base.helper", "changed")
    assert {c["path"] for c in row["counterparts"]} == {
        READER,
        HKP + "descriptor-packaging/tests/test_dotted.py",
    }


@needs_merge_tree
def test_conflict_only_in_a_test_still_marks_the_merged_view_changed(
    mod, capsys, tmp_path
):
    # catches: a conflicted test counted as outside, though it is a searched copy
    repo, base = make_repo(tmp_path / "a", {BUILDER: BUILD, PIN: PIN_TEST})
    head = branch_commit(repo, base, {BUILDER: BODY_EDIT, PIN: PIN_TEST + "# head\n"}, "feature")  # fmt: skip
    tip = branch_commit(repo, base, {PIN: PIN_TEST + "# tip\n"}, "target")
    data = report(mod, capsys, repo, base, head, "--target-tip", tip)
    assert (
        next(v for v in data["views"] if v["label"] == "merged")["status"]
        == "conflicted"
    )
    assert any(r["view"] == "merged" and r["status"] == "changed" for r in data["rows"])
    assert data["rollup"] == "Runtime impact: NEEDS-DEVICE all-ingestor-archs"
    # a docs-only change conflicting in docs still has no surface file
    doc = "projects/hipdnn/docs/x.md"
    repo, base = make_repo(tmp_path / "b", {doc: "a\n"})
    head = branch_commit(repo, base, {doc: "b\n"}, "feature")
    tip = branch_commit(repo, base, {doc: "c\n"}, "target")
    data = report(mod, capsys, repo, base, head, "--target-tip", tip)
    assert data["rollup"] == "Runtime impact: N/A (no surface file)"


@needs_merge_tree
def test_unrelated_target_history_skips_the_merged_view_as_changed(
    mod, capsys, tmp_path
):
    # catches: a merge failure other than a conflict downgraded to outside
    repo, base = make_repo(tmp_path, {BUILDER: BUILD})
    head = commit(repo, {BUILDER: BODY_EDIT})
    _COUNTER.pop(repo, None)
    tip = commit(repo, {"README.md": "orphan\n"}, parent=None)
    data = report(mod, capsys, repo, base, head, "--target-tip", tip)
    assert (
        next(v for v in data["views"] if v["label"] == "merged")["status"] == "skipped"
    )
    assert any(r["view"] == "merged" and r["status"] == "changed" for r in data["rows"])
    assert data["rollup"] == "Runtime impact: NEEDS-DEVICE all-ingestor-archs"


def test_non_ascii_path_is_reported_under_its_real_name(mod, capsys, tmp_path):
    # catches: git quoting non-ASCII paths (core.quotepath) so rows name a mangled path
    odd = HKP + "rocke/library/kernels/gfx950/attn_\u00e9.py"
    repo, base = make_repo(tmp_path, {odd: "def f():\n    return 1\n", KDP: KDP_JSON})
    head = commit(repo, {odd: "def f():\n    return 2\n"})
    data = report(mod, capsys, repo, base, head)
    assert odd in {r["path"] for r in data["rows"]}


ROCKE_PY = HKP + "rocke/platform/python/rocke/"
PACKER_PY = HKP_PACK + "rocke_compile.py"


def test_module_the_packer_reaches_ships_on_every_arch(mod, capsys, tmp_path):
    # catches: a module the packer compiles every variant through, imported by name from its
    # package (`from rocke.core import K`), reported only for the arch whose builder also
    # imports it, so the device run named misses the others
    shared = ROCKE_PY + "core/ir.py"
    files = {
        BUILDER: "from rocke.core.ir import K\n" + BUILD,
        KDP: KDP_JSON,
        shared: "K = 1\n",
        ROCKE_PY + "core/__init__.py": "from .ir import K\n",
        PACKER_PY: "def load():\n    from rocke.core import K\n    return K\n",
    }
    repo, base = make_repo(tmp_path, files)
    head = commit(repo, {shared: "K = 2\n"})
    data = report(mod, capsys, repo, base, head)
    (row,) = [r for r in rows_of(data, "file") if r["path"] == shared]
    assert (row["status"], row["arch"]) == ("changed", "all-ingestor-archs")
    assert data["rollup"] == "Runtime impact: NEEDS-DEVICE all-ingestor-archs"


def test_body_edit_of_a_helper_a_builder_imports_from_its_package_is_changed(
    mod, capsys, tmp_path
):
    # catches: `from rocke.helpers import f` resolved to the package __init__ only, so a body
    # edit of the module that defines f, which the shipped builder runs, reads inert
    helper = ROCKE_PY + "helpers/x.py"
    files = {
        BUILDER: "from rocke.helpers import f\n" + BUILD,
        KDP: KDP_JSON,
        ROCKE_PY + "helpers/__init__.py": "from .x import f\n",
        helper: "def f():\n    return 1\n",
    }
    repo, base = make_repo(tmp_path, files)
    head = commit(repo, {helper: "def f():\n    return 2\n"})
    data = report(mod, capsys, repo, base, head)
    (row,) = [r for r in rows_of(data, "file") if r["path"] == helper]
    assert (row["status"], row["arch"]) == ("changed", "gfx950")


def test_compile_step_edit_never_folds_on_equal_ir(mod, capsys, tmp_path):
    # catches: a COMGR option change (-O3 to -O2) folded inert because the IR is equal
    step = ROCKE_PY + "helpers/compile.py"
    opts = 'def _comgr_options_for_kernel(k):\n    return ["-O3"]\n'
    files = {
        BUILDER: "from rocke.helpers.compile import _comgr_options_for_kernel\n"
        + BUILD,
        KDP: KDP_JSON,
        step: opts,
    }
    repo, base = make_repo(tmp_path, files)
    head = commit(repo, {step: opts.replace("-O3", "-O2")})
    emit = write_emit(tmp_path / "eq.json", repo, base, head)
    data = report(mod, capsys, repo, base, head, "--emit", emit)
    (row,) = [r for r in rows_of(data, "file") if r["path"] == step]
    assert row["status"] == "changed" and "after lowering" in row["reason"]
    assert data["rollup"] == "Runtime impact: NEEDS-DEVICE gfx950"


def test_emit_comgr_inputs_changed_keep_shipped_rows_changed(mod, capsys, tmp_path):
    # catches: a builder attribute that changes only the COMGR options or the fresh-process
    # compile (the IR is equal) folded inert
    repo, base = make_repo(tmp_path, {BUILDER: BUILD, KDP: KDP_JSON})
    head = commit(repo, {BUILDER: BODY_EDIT})
    emit = write_emit(tmp_path / "c.json", repo, base, head, comgr_changed=["v"])
    data = report(mod, capsys, repo, base, head, "--emit", emit)
    assert data["rollup"] == "Runtime impact: NEEDS-DEVICE gfx950"
    assert [r["name"] for r in rows_of(data, "kernargs")] == [
        "emit-comgr:gfx950:build_attn"
    ]
    assert [r["status"] for r in rows_of(data, "file")] == ["changed"]


def test_reexport_chain_past_three_packages_still_ships_the_defining_module(
    mod, capsys, tmp_path
):
    # catches: a depth cap or a memoised dead end in the re-export walk, so `from rocke.a
    # import f` stops short of the module defining f and a body edit of it reads inert
    chain = "abcd"
    files = {
        ROCKE_PY + f"{p}/__init__.py": f"from rocke.{q} import f\n"
        for p, q in zip(chain, chain[1:])
    }
    files[ROCKE_PY + "d/__init__.py"] = "from rocke.d.e import f\n"
    defining = ROCKE_PY + "d/e.py"
    files[defining] = "def f():\n    return 1\n"
    files[HKP_PACK + "a1.py"] = "from rocke.a import f\n"
    files[HKP_PACK + "a2.py"] = "from rocke.d import f\n"
    repo, base = make_repo(tmp_path, files)
    head = commit(repo, {defining: "def f():\n    return 2\n"})
    data = report(mod, capsys, repo, base, head)
    assert [(r["path"], r["status"]) for r in rows_of(data, "file")] == [
        (defining, "changed")
    ]


ENGINE_SRC = HKP + "rocke/platform/cpp/core/a.cpp"
PROVIDER_CMAKE = HKP + "src/CMakeLists.txt"


@pytest.mark.parametrize(
    "cmake, pin, status",
    [
        ("add_library(p x.cpp)\n# rocke_core is not linked\n", '_BACKEND = "python"\n', "inert"),
        ("target_link_libraries(p PRIVATE rocke_core)\n", '_BACKEND = "python"\n', "changed"),
        ("add_library(p SHARED $<TARGET_OBJECTS:rocke_core_objects>)\n", '_BACKEND = "python"\n', "changed"),
        ("add_library(p x.cpp)\n", '_BACKEND = "cpp"\n', "changed"),
    ],
    ids=["unlinked-python-pin", "linked", "engine-objects", "cpp-pin"],
)  # fmt: skip
def test_rocke_cpp_engine_source_is_inert_only_while_nothing_ships_it(
    mod, capsys, tmp_path, cmake, pin, status
):
    # catches: every rocKE C++ engine edit read as NEEDS-DEVICE on every arch though no shipped
    # kernel is built by the engine; and the reverse, an engine the provider links or the
    # packer lowers with read as inert
    files = {
        ENGINE_SRC: "int f() { return 1; }\n",
        PROVIDER_CMAKE: cmake,
        PACKER_PY: pin,
    }
    repo, base = make_repo(tmp_path, files)
    head = commit(repo, {ENGINE_SRC: "int f() { return 2; }\n"})
    data = report(mod, capsys, repo, base, head)
    assert {r["path"]: r["status"] for r in rows_of(data, "file")} == {
        ENGINE_SRC: status
    }


def test_ci_test_category_list_is_left_to_build(mod, capsys, tmp_path):
    # catches: a CI test-category list read as provider code, so enrolling a test in a CI
    # tier reads as NEEDS-DEVICE on every arch
    cats = HKP + "ROCKE_ENGINE_test_categories_external.yaml"
    repo, base = make_repo(tmp_path, {cats: "quick:\n  - a\n"})
    head = commit(repo, {cats: "quick:\n  - a\n  - b\n"})
    data = report(mod, capsys, repo, base, head)
    (row,) = data["rows"]
    assert row["status"] == "outside" and "BUILD" in row["reason"]
    assert (
        data["rollup"].startswith("Runtime impact: N/A") and "BUILD" in data["rollup"]
    )


def test_changed_dvc_pointer_is_not_folded_by_a_regenerated_catalog(
    mod, capsys, tmp_path
):
    # catches: a new DVC-held catalog read as equal because the enumerator regenerates the
    # same variant list from source, while the file's other fields went unread
    ptr = KDP.rsplit("/", 1)[0] + "/artifacts.dvc"
    pointer = "outs:\n- md5: {}.dir\n  path: artifacts\n"
    repo, base = make_repo(tmp_path, {BUILDER: BUILD, ptr: pointer.format("a" * 32)})
    head = commit(repo, {ptr: pointer.format("b" * 32)})
    emit = write_emit(
        tmp_path / "e.json", repo, base, head, spec_origin="registry_enumerator"
    )
    data = report(mod, capsys, repo, base, head, "--emit", emit)
    assert [(r["path"], r["status"]) for r in rows_of(data, "data")] == [
        (ptr, "changed")
    ]
    assert data["rollup"] == "Runtime impact: NEEDS-DEVICE gfx950"


DECODE = HKP + "rocke/library/kernels/gfx1151/decode.py"
DESCRIPTORS = HKP + "src/engines/kernel_ingestor_engine/descriptors/rocKE/"
DECODE_KDP = DESCRIPTORS + "gfx1151_decode/gfx1151_decode.kdp.json"
GFX11_TABLE = json.dumps(
    {"schemaVersion": 1, "generics": {"gfx11-generic": ["gfx1100", "gfx1151"]}}
)


def test_multi_launch_ukd_roots_its_module_on_the_kdp_arch_list(mod, capsys, tmp_path):
    # catches: `sources` launches skipped by the shipped closure, so a decode body edit reads
    # "reached by no shipped variant"; or the device list read from the path (gfx1151 alone)
    # instead of the KDP's arch array, generic targets expanded
    launch = {
        "kind": "rocke",
        "source": "kernels/gfx1151/decode.py",
        "builder": "build_decode",
    }
    kdp = {"arch": ["gfx11-generic", "gfx1200"], "kernelDescriptors": [
        {"name": "d", "sources": {"decode": launch, "merge": {**launch, "role": "merge"}}}]}  # fmt: skip
    body = "def build_decode(spec):\n    return {}\n"
    files = {DECODE: body.format(1), DECODE_KDP: json.dumps(kdp), GENERIC: GFX11_TABLE}
    repo, base = make_repo(tmp_path, files)
    head = commit(repo, {DECODE: body.format(2)})
    data = report(mod, capsys, repo, base, head)
    (row,) = rows_of(data, "file")
    assert row["status"] == "changed"
    assert data["rollup"] == "Runtime impact: NEEDS-DEVICE gfx1100, gfx1151, gfx1200"


def test_pack_named_for_an_arch_needs_every_arch_its_kdp_ships(mod, capsys, tmp_path):
    # catches: a NEEDS-DEVICE list read from the first gfx name in the path, naming one arch of
    # the several the KDP named for it ships (UKD-level arrays included)
    pack = HKP + "src/engines/kernel_ingestor_engine/packs/Gfx1151Wmma.cpp"
    kdp = {"arch": ["gfx1100", "gfx1151"], "kernelDescriptors": [
        {"name": "a", "arch": ["gfx1200", "gfx1201"], "kernel_source": {"source": "x.py"}}]}  # fmt: skip
    files = {pack: "int f() { return 1; }\n", DECODE_KDP: json.dumps(kdp)}
    repo, base = make_repo(tmp_path, files)
    head = commit(repo, {pack: "int f() { return 2; }\n"})
    data = report(mod, capsys, repo, base, head)
    assert (
        data["rollup"]
        == "Runtime impact: NEEDS-DEVICE gfx1100, gfx1151, gfx1200, gfx1201"
    )


def test_grid_surface_handing_off_to_another_module_is_not_folded_by_equal_ir(
    mod, capsys, tmp_path
):
    # catches: a host-side surface compared as its named def alone, so an edit of the class it
    # hands off to (`NONPERSIST_DECODES[...].grid`) folds to NONE on equal IR
    decode = HKP + "rocke/library/kernels/common/decode.py"
    cls = 'class Qb:\n    def grid(self, spec):\n        return (1, 2, 3)\n\n\nDECODES = {"a": Qb()}\n'
    builder = ("from kernels.common.decode import DECODES\n\n\ndef attn_grid(spec):\n"
               "    return DECODES[spec.kind].grid(spec)\n\n\n" + BUILD)  # fmt: skip
    grid = manifest(("grid", "kernels/gfx950/attn.py:attn_grid", GEOM))
    files = {
        BUILDER: builder,
        decode: cls,
        KDP: KDP_JSON,
        GEOM: "int grid();\n",
        MANIFEST: grid,
    }
    repo, base = make_repo(tmp_path, files)
    head = commit(repo, {decode: cls.replace("(1, 2, 3)", "(2, 1, 3)")})
    emit = write_emit(tmp_path / "eq.json", repo, base, head)
    data = report(mod, capsys, repo, base, head, "--emit", emit)
    (row,) = rows_of(data, "surfaces")
    assert (row["name"], row["status"]) == ("grid:attn_grid", "changed")
    assert data["rollup"] == "Runtime impact: NEEDS-DEVICE gfx950"


SERIALIZATION = HKP + "src/engines/kernel_ingestor_engine/serialization/"
PLAN_H = SERIALIZATION + "ingestor_plan_generated.h"
PLAN_HEADER = "struct P { int VT_OFFSET = 4; int VT_NAME = 6; };\n"


@pytest.mark.parametrize(
    "extra, status",
    [({}, "changed"),
     ({"projects/hipdnn/tools/IngestorGenerator/tests/helpers.py": "x = 2\n"}, "changed"),
     ({SERIALIZATION + "ingestor_plan.fbs": "table P { b: int; }\n"}, "inert"),
     ({SERIALIZATION + "flatc_flags.txt": "--scoped-enums\n"}, "inert")],
    ids=["header-alone", "beside-a-generator-test", "beside-its-schema", "beside-its-flags"],
)  # fmt: skip
def test_generated_header_is_regenerated_only_with_its_own_schema_or_flags(
    mod, capsys, tmp_path, extra, status
):
    # catches: a hand edit of a flatc header read as regenerated because any file under the
    # generator or the flatbuffers SDK moved, a test included; a header changed alone read
    # inert; or flatc_flags.txt read as documentation, so a flag change regenerates nothing
    files = {PLAN_H: PLAN_HEADER, SERIALIZATION + "ingestor_plan.fbs": "table P { a: int; }\n",
             SERIALIZATION + "flatc_flags.txt": "--gen-mutable\n",
             "projects/hipdnn/tools/IngestorGenerator/tests/helpers.py": "x = 1\n"}  # fmt: skip
    repo, base = make_repo(tmp_path, files)
    swapped = (
        PLAN_HEADER.replace("= 4", "= @").replace("= 6", "= 4").replace("= @", "= 6")
    )
    head = commit(repo, {PLAN_H: swapped, **extra})
    data = report(mod, capsys, repo, base, head)
    (row,) = [r for r in rows_of(data, "file") if r["path"] == PLAN_H]
    assert row["status"] == status


SDK_INC = "projects/hipdnn/plugin_sdk/include/hipdnn_plugin_sdk/"


def test_sdk_header_the_loader_includes_is_on_the_surface(mod, capsys, tmp_path):
    # catches: SDK headers outside ingestor/ that the loader compiles in (ArchMatch.hpp) or
    # the generic-target table's CMake template tagged `other`, so an edit reads N/A
    loader = SDK_INC + "ingestor/DescriptorLoader.hpp"
    arch_match, other = SDK_INC + "ArchMatch.hpp", SDK_INC + "Unrelated.hpp"
    template = "projects/hipdnn/plugin_sdk/cmake/GpuGenericTargetsTable.hpp.in"
    body = "inline bool f(int a) {{ return a > {}; }}\n"
    files = {loader: "#include <hipdnn_plugin_sdk/ArchMatch.hpp>\n", arch_match: body.format(3),
             other: body.format(3), template: "constexpr int k = 1;\n"}  # fmt: skip
    repo, base = make_repo(tmp_path, files)
    head = commit(repo, {arch_match: body.format(4), other: body.format(4),
                         template: "constexpr int k = 2;\n"})  # fmt: skip
    data = report(mod, capsys, repo, base, head)
    status = {r["path"]: r["status"] for r in rows_of(data, "file")}
    assert status == {arch_match: "changed", other: "outside", template: "changed"}


def test_member_read_of_a_moved_class_is_not_a_removal_reader(mod, capsys, tmp_path):
    # catches: a member reader matched by its class's name alone, so a class moved to another
    # module under the same name reads `Space.outer_knob is removed but still referenced`
    old, new, user = HKP_PACK + "tuning.py", HKP_PACK + "waves.py", HKP_PACK + "user.py"
    cls = "class Space:\n    def outer_knob(self):\n        return 1\n"
    reader = "from hkp_pack.tuning import Space\n\n\ndef f():\n    return Space().outer_knob()\n"
    repo, base = make_repo(tmp_path, {old: cls, user: reader})
    moved = {old: "X = 1\n", new: cls}
    head = commit(
        repo, {**moved, user: reader.replace("hkp_pack.tuning", "hkp_pack.waves")}
    )
    assert not rows_of(report(mod, capsys, repo, base, head), "symbols", "mismatch")
    # a reader still importing the class from its old module does read the removed one
    stale = commit(repo, moved, parent=base)
    rows = rows_of(report(mod, capsys, repo, base, stale), "symbols", "mismatch")
    assert "Space.outer_knob" in {r["name"] for r in rows}


@needs_merge_tree
def test_target_tip_keeps_the_emit_fold_for_modules_the_head_owns(
    mod, capsys, tmp_path
):
    # catches: the emit fold applied to base..head only, so the merged view re-adds the
    # shipped module's row as changed and merged-only, and no run with a tip reaches NONE
    repo, base = make_repo(
        tmp_path, {BUILDER: BUILD, KDP: KDP_JSON, "README.md": "a\n"}
    )
    head = branch_commit(repo, base, {BUILDER: BODY_EDIT}, "feature")
    tip = branch_commit(repo, base, {"README.md": "b\n"}, "target")
    emit = write_emit(tmp_path / "eq.json", repo, base, head)
    data = report(mod, capsys, repo, base, head, "--target-tip", tip, "--emit", emit)
    assert data["rollup"] == "Runtime impact: NONE (1 files inspected)"
    assert not [r for r in data["rows"] if r["merged_only"]]
    # the target edits the module too: the merged content is not what the emitter built
    extra = "def extra():\n    return 1\n\n\n" + BUILD
    tip = branch_commit(repo, base, {BUILDER: extra}, "target2")
    data = report(mod, capsys, repo, base, head, "--target-tip", tip, "--emit", emit)
    assert data["rollup"] == "Runtime impact: NEEDS-DEVICE gfx950"


def test_emit_params_reordered_against_the_static_list_is_mismatch(
    mod, capsys, tmp_path
):
    # catches: emitted params compared with the static C++ list as sorted names
    repo, base = make_repo(tmp_path, {BUILDER: BUILD, KDP: KDP_JSON, PACK: PACK_STATIC})
    head = commit(repo, {BUILDER: BODY_EDIT})
    swapped = [["k_ptr", "ptr"], ["q_ptr", "ptr"], ["scale", "float"]]
    emit = write_emit(tmp_path / "p.json", repo, base, head, params_changed=["v"],
                      params={"base": None, "head": swapped})  # fmt: skip
    (row,) = rows_of(report(mod, capsys, repo, base, head, "--emit", emit), "kernargs", "mismatch")  # fmt: skip
    assert row["path"] == PACK and "reordered" in row["reason"]


def test_global_buffer_declared_four_bytes_disagrees_with_a_pointer_param(
    mod, capsys, tmp_path
):
    # catches: every global_buffer read as a pointer whatever its declared size, so an I32
    # q_ptr reads as agreeing although requireSignatureMatch refuses it
    files = {BUILDER: BUILD, PACK: PACK_STATIC, MANIFEST: MANIFEST_YAML}
    repo, base = make_repo(tmp_path, files)
    head = commit(repo, {PACK: PACK_STATIC.replace("PTR, 0,", "I32, 0,")})
    (row,) = rows_of(report(mod, capsys, repo, base, head), "kernargs", "mismatch")
    assert "q_ptr: builder pointer, C++ 4-byte" in row["reason"]


def test_path_only_python_source_still_checks_the_declared_pair(mod, capsys, tmp_path):
    # catches: a `python_source` with no `:symbol` dropped, though launch_surface.py --check
    # accepts it, so a type-only builder change reads NEEDS-DEVICE instead of BREAKS
    path_only = MANIFEST_YAML.replace("attn.py:build_attn", "attn.py")
    repo, base = abi_repo(tmp_path, {PACK: PACK_STATIC, MANIFEST: path_only})
    head = commit(repo, {BUILDER: BUILD.replace('"scale", F32', '"scale", I64')})
    data = report(mod, capsys, repo, base, head)
    (row,) = rows_of(data, "kernargs", "mismatch")
    assert row["path"] == PACK and "scale" in row["reason"]
    assert data["rollup"] == "Runtime impact: BREAKS"


def test_static_list_cut_short_of_the_declared_builder_is_mismatch(
    mod, capsys, tmp_path
):
    # catches: a cut-down C++ list paired with a smaller builder it happens to fit (a five-entry
    # cut of the dense signature matches the persistent builder), so it reads changed
    small = '\n\ndef build_small(b, spec):\n    b.param("q_ptr", PTR)\n    b.param("k_ptr", PTR)\n    return b\n'
    files = {BUILDER: BUILD + small, PACK: PACK_STATIC, MANIFEST: MANIFEST_YAML}
    repo, base = make_repo(tmp_path, files)
    head = commit(repo, {PACK: ptr_sig("attnSignature", ["q_ptr", "k_ptr"])})
    (row,) = rows_of(report(mod, capsys, repo, base, head), "kernargs", "mismatch")
    assert "builder build_attn" in row["reason"]


@pytest.mark.parametrize(
    "locator",
    [
        '"kernels/gfx950/attn.py: (the launch builder)"',
        "kernels/gfx950/attn.py:launch_block",
    ],
    ids=["prose-locator", "named-function"],
)
def test_surface_module_that_stops_parsing_says_so(mod, capsys, tmp_path, locator):
    # catches: an unparsable surface module reported as "a missing function None" (prose
    # locator) or as a missing function that is still in the text
    surface = manifest(("block", locator, GEOM))
    files = {BUILDER: WITH_METHOD, GEOM: "int block();\n", MANIFEST: surface}
    repo, base = make_repo(tmp_path, files)
    head = commit(repo, {BUILDER: WITH_METHOD + "\ndef broken(b:\n"})
    (row,) = rows_of(report(mod, capsys, repo, base, head), "surfaces")
    assert row["status"] == "mismatch" and "does not parse" in row["reason"]
    assert "missing" not in row["reason"]


def test_comment_inside_a_kernel_argument_literal_is_not_an_argument(mod):
    # catches: a literal's arguments split from the unmasked text, so a comment in the braces
    # makes the list unnamed and it is never compared with its builder
    text = """std::vector<KernelArgument> sig()
{
    return {KernelArgument{"global_buffer", PTR, 0,  // kind, size, offset
                           "q_ptr"},
            KernelArgument{"by_value", F32, 8, /* a, b */ "scale"}};
}
"""
    (entry,) = mod.cpp_kernel_lists(text)
    assert (entry["names"], entry["sizes"]) == (["q_ptr", "scale"], ["ptr", 4])


def emit_doc() -> dict:
    """A well-formed impact_emit document with one quiet family and no tables."""
    return {"schema": 6, "tool": "impact_emit", "base_tree": "a" * 40, "head_tree": "b" * 40,
            "families": [family()], "predicate_tables": [], "not_inspected": []}  # fmt: skip


@pytest.mark.parametrize(
    "spoil",
    [lambda d: d["families"][0].update(params={}),
     lambda d: d["families"][0].update(companions={}),
     lambda d: d.update(predicate_tables=[{k: v for k, v in table().items() if k != "truncated"}]),
     lambda d: d.update(predicate_tables=[{k: v for k, v in table().items() if k != "at_base"}])],
    ids=["params-without-sides", "companions-without-sides", "table-without-truncated",
         "table-without-at-base"],
)  # fmt: skip
def test_emit_shape_guard_refuses_a_missing_side_or_table_flag(mod, spoil):
    # catches: a family without base and head params or companions passing the guard, so the
    # fold dies on a KeyError instead of the one-line refusal; or a table flag left unchecked
    doc = emit_doc()
    assert mod.emit_shape_problem(doc) is None
    spoil(doc)
    assert mod.emit_shape_problem(doc) is not None


def test_emit_shape_guard_accepts_a_bool_valued_finding(mod):
    # catches: finding values narrowed to int, so a real emit file whose probe varied a bool
    # field is refused
    doc = emit_doc()
    doc["predicate_tables"] = [table([finding(values=[True, False])])]
    assert mod.emit_shape_problem(doc) is None


def test_predicate_tables_text_lists_skipped_tables_and_escapes_cells(mod):
    # catches: the skipped-table lines dropped from the text report, or a `|` in a builder
    # name or detail breaking the Markdown table
    tables = [table([finding(detail="raises at a|b")], builder="build|x"),
              table(skipped="no predicate takes its spec", builder="build_y"),
              table(truncated=True)]  # fmt: skip
    text = mod.render_tables(tables)
    assert "1 skipped, 1 truncated" in text
    assert "skipped (1): no predicate takes its spec: build_y" in text
    row = next(line for line in text.splitlines() if "raises at" in line)
    assert "build\\|x" in row and "a\\|b" in row


PREDICATE = "def supports_attn(spec):\n    def ok(v):\n        return v > 0\n\n    return ok(spec.tile)\n"


@pytest.mark.parametrize(
    "edited",
    [PREDICATE.replace("return ok(spec.tile)", "return ok(spec.tile) and True"),
     PREDICATE.replace("v > 0", "v >= 0")],
    ids=["predicate-body", "def-nested-in-the-predicate"],
)  # fmt: skip
def test_finding_on_a_predicate_the_change_edits_is_new(mod, capsys, tmp_path, edited):
    # catches: only the builder's name checked against the edited functions, or a function
    # nested in the predicate not counted as the predicate, so a finding the change writes
    # reads as an older one shipping for the first time
    repo, base = make_repo(
        tmp_path, {BUILDER: BUILD + "\n\n" + PREDICATE, KDP: KDP_JSON}
    )
    head = commit(repo, {BUILDER: BUILD + "\n\n" + edited})
    emit = write_emit(tmp_path / "t.json", repo, base, head,
                      tables=[table([finding()], at_base=False)])  # fmt: skip
    data = report(mod, capsys, repo, base, head, "--emit", emit)
    assert data["pack_time"] == "Pack-time: NEW 1"


LAUNCH_SURFACE = (
    Path(__file__).resolve().parent.parent.parent
    / "IngestorGenerator"
    / "tools"
    / "launch_surface.py"
)


@pytest.fixture(scope="module")
def launch_surface() -> ModuleType:
    spec = importlib.util.spec_from_file_location("launch_surface_rule", LAUNCH_SURFACE)
    assert spec and spec.loader, f"could not load {LAUNCH_SURFACE}"
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "locator",
    ["kernels/a.py:build_attn", "kernels/a.py:Handler::prepare", "kernels/a.py:prepare -- note",
     "kernels/a.py: prepare() trusts the KMD", "kernels/a.py", "kernels/a.py:"],
)  # fmt: skip
def test_locator_symbol_rule_is_launch_surface_checks(mod, launch_surface, locator):
    # catches: impact.py's restatement of launch_surface.py's locator rule drifting from it,
    # although reference.md says the two resolve a python_source alike
    assert mod.leading_symbol(locator) == launch_surface._leading_symbol(locator)


@pytest.mark.parametrize(
    "source",
    ["def f():\n    pass\n", "class C:\n    def f(self):\n        pass\n",
     "def g():\n    def f():\n        pass\n", "try:\n    def f():\n        pass\nexcept E:\n    pass\n",
     "with x:\n    def f():\n        pass\n", "async def f():\n    pass\n", "f = 1\n# def f():\n"],
    ids=["top-level", "method", "nested", "under-try", "under-with", "async", "absent"],
)  # fmt: skip
def test_python_symbol_lookup_is_launch_surface_checks(mod, launch_surface, source):
    # catches: impact.py's restatement of launch_surface.py's symbol lookup drifting from it
    # (an async def, a def under `with` or a nested def found by one and not the other)
    found = bool(mod.defs_named(ast.parse(source), "f"))
    assert found == launch_surface.python_symbol_exists(source, "f")


@pytest.mark.parametrize(
    "catalog, status",
    [
        ("FlyDSL/rmsnorm/gfx942.dvc", "inert"),
        ("rocKE/gfx942_attn/artifacts.dvc", "changed"),
    ],
    ids=["another-producer", "rocke"],
)
def test_only_a_rocke_catalog_ships_the_rocke_kernels_of_its_arch(
    mod, capsys, tmp_path, catalog, status
):
    # catches: another producer's DVC-held catalog (FlyDSL keeps one per arch) taken to ship
    # every rocKE kernel of that arch, so an unshipped kernel edit reads NEEDS-DEVICE
    pointer = HKP + "src/engines/kernel_ingestor_engine/descriptors/" + catalog
    body = "def f():\n    return {}\n"
    files = {
        OTHER_KERNEL: body.format(1),
        pointer: "outs:\n- md5: a.dir\n  path: artifacts\n",
    }
    repo, base = make_repo(tmp_path, files)
    head = commit(repo, {OTHER_KERNEL: body.format(2)})
    (row,) = [
        r
        for r in rows_of(report(mod, capsys, repo, base, head), "file")
        if r["path"] == OTHER_KERNEL
    ]
    assert row["status"] == status


MERGE_HELPER = ROCKE_PY + "helpers/w.py"


@needs_merge_tree
@pytest.mark.parametrize(
    "target",
    [{MERGE_HELPER: "W = 64\n"},
     {KDP: KDP_JSON.replace('"name": "v"', '"name": "v2"')}],
    ids=["imported-module", "descriptor"],
)  # fmt: skip
def test_merged_view_does_not_fold_when_the_target_moved_what_the_change_imports(
    mod, capsys, tmp_path, target
):
    # catches: a merged-view row folded because its own file equals the head's, although the
    # target changed a module that file imports, or a descriptor (the variant set the emitter
    # built), so the emitter's base-vs-head proof says nothing about the merged program
    use = "from rocke.helpers.w import W\n"
    files = {BUILDER: use + BUILD, KDP: KDP_JSON, MERGE_HELPER: "W = 32\n"}
    repo, base = make_repo(tmp_path, files)
    head = branch_commit(repo, base, {BUILDER: use + BODY_EDIT}, "feature")
    tip = branch_commit(repo, base, target, "target")
    emit = write_emit(tmp_path / "eq.json", repo, base, head)
    data = report(mod, capsys, repo, base, head, "--target-tip", tip, "--emit", emit)
    assert data["rollup"] == "Runtime impact: NEEDS-DEVICE gfx950"
    assert all(r["merged_only"] for r in rows_of(data, status="changed"))


@pytest.mark.parametrize(
    "export",
    ["from .waves import Space\n", "from . import waves\n\nSpace = waves.Space\n"],
    ids=["re-export", "unresolved-alias"],
)
def test_member_removed_from_a_class_read_through_its_package_is_mismatch(
    mod, capsys, tmp_path, export
):
    # catches: a reader importing the class from its package (`from hkp_pack.tuning import
    # Space`, re-exported by the package __init__) taken for another module's class, so the
    # removal of a member it still reads is not a break; also when the package's export is
    # one the resolver cannot follow (`Space = waves.Space`), which is still a repository
    # import and so not proof of another class
    pkg = HKP_PACK + "tuning/"
    cls = "class Space:\n    def keep(self):\n        return 0\n\n    def probe_knob(self):\n        return 1\n"
    reader = "from hkp_pack.tuning import Space\n\n\ndef f():\n    return Space().probe_knob()\n"
    files = {pkg + "__init__.py": export, pkg + "waves.py": cls,
             HKP_PACK + "user.py": reader}  # fmt: skip
    repo, base = make_repo(tmp_path, files)
    head = commit(
        repo, {pkg + "waves.py": cls.split("\n\n    def probe_knob")[0] + "\n"}
    )
    rows = rows_of(report(mod, capsys, repo, base, head), "symbols", "mismatch")
    assert "Space.probe_knob" in {r["name"] for r in rows}


@pytest.mark.parametrize(
    "imports, call",
    [("import kernels.common.decode as dec\n", "dec.grid_of(spec)"),
     ("from kernels.common import decode as dec\n", "dec.grid_of(spec)")],
    ids=["import-as", "from-import-module"],
)  # fmt: skip
def test_grid_surface_reaching_a_module_alias_is_not_folded_by_equal_ir(
    mod, capsys, tmp_path, imports, call
):
    # catches: a host-side surface's reach following bare names and `from m import f` only,
    # so a helper called through a module alias (`m.f(spec)`) changes unseen and folds to NONE
    decode = HKP + "rocke/library/kernels/common/decode.py"
    helper = "def grid_of(spec):\n    return (1, 2, 3)\n"
    builder = imports + f"\n\ndef attn_grid(spec):\n    return {call}\n\n\n" + BUILD
    grid = manifest(("grid", "kernels/gfx950/attn.py:attn_grid", GEOM))
    files = {
        BUILDER: builder,
        decode: helper,
        KDP: KDP_JSON,
        GEOM: "int grid();\n",
        MANIFEST: grid,
    }
    repo, base = make_repo(tmp_path, files)
    head = commit(repo, {decode: helper.replace("(1, 2, 3)", "(2, 1, 3)")})
    emit = write_emit(tmp_path / "eq.json", repo, base, head)
    data = report(mod, capsys, repo, base, head, "--emit", emit)
    (row,) = rows_of(data, "surfaces")
    assert (row["name"], row["status"]) == ("grid:attn_grid", "changed")


@pytest.mark.parametrize(
    "include, included",
    [('#include "adapters/B.hpp"\n', "heuristics/uhd/adapters/B.hpp"),
     ('#include "hipdnn_plugin_sdk/ArchMatch.hpp"\n', "ArchMatch.hpp")],
    ids=["beside-the-header", "from-the-sdk-root"],
)  # fmt: skip
def test_sdk_header_a_loader_header_includes_by_quoted_path_is_on_the_surface(
    mod, capsys, tmp_path, include, included
):
    # catches: only `<hipdnn_plugin_sdk/...>` includes followed, so a header a loader header
    # pulls in by a quoted path beside it (`#include "IUhdAdapter.hpp"`) reads N/A; or a quoted
    # include that is not beside the header no longer resolved from the SDK's include root
    uhd = SDK_INC + "heuristics/uhd/"
    body = "inline int f() {{ return {}; }}\n"
    files = {SDK_INC + "ingestor/DescriptorLoader.hpp": "#include <hipdnn_plugin_sdk/heuristics/uhd/A.hpp>\n",
             uhd + "A.hpp": include, SDK_INC + included: body.format(1)}  # fmt: skip
    repo, base = make_repo(tmp_path, files)
    head = commit(repo, {SDK_INC + included: body.format(2)})
    data = report(mod, capsys, repo, base, head)
    assert [r["status"] for r in rows_of(data, "file")] == ["changed"]


@pytest.mark.parametrize(
    "members, arch",
    [(["gfx1151", "gfx1100"], "gfx1100, gfx1151"), (None, "gfx11-generic"),
     ([], "gfx11-generic"), (["gfx1100", 3], "gfx11-generic")],
    ids=["members", "no-members", "empty-members", "non-string-member"],
)  # fmt: skip
def test_emit_row_of_a_generic_target_family_names_its_member_archs(
    mod, capsys, tmp_path, members, arch
):
    # catches: an emit row naming the generic compile target (gfx11-generic), which is no
    # device a NEEDS-DEVICE run can be asked for, on any emit row kind; or a family whose
    # `members` is missing or malformed losing its arch instead of keeping the generic one
    repo, base = make_repo(tmp_path, {BUILDER: BUILD, KDP: KDP_JSON})
    head = commit(repo, {BUILDER: BODY_EDIT})
    fields = dict(arch="gfx11-generic", ir_changed=["v"], comgr_changed=["v"],
                  failures={"base": {}, "head": {"v": "boom"}})  # fmt: skip
    if members is not None:
        fields["members"] = members
    data = report(mod, capsys, repo, base, head, "--emit",
                  write_emit(tmp_path / "g.json", repo, base, head, families=[family(**fields)]))  # fmt: skip
    rows = {r["name"].split(":")[0]: r["arch"] for r in rows_of(data, "kernargs")}
    assert rows == {"emit-ir": arch, "emit-comgr": arch, "emit-fail": arch}


@pytest.mark.parametrize(
    "reader",
    ["from external_pkg import Space\n\n\ndef f():\n    return Space().probe_knob()\n",
     "def f():\n    class Space:\n        def probe_knob(self):\n            return 2\n\n    return Space().probe_knob()\n",
     "def Space():\n    return object()\n\n\ndef f():\n    return Space().probe_knob()\n",
     "class Space:\n    def probe_knob(self):\n        return 2\n\n\ndef f():\n    return Space().probe_knob()\n"],
    ids=["external-import", "nested-class", "same-named-def", "own-class"],
)  # fmt: skip
def test_member_read_of_another_class_of_the_same_name_is_not_a_removal_reader(
    mod, capsys, tmp_path, reader
):
    # catches: only a repository class the import chain resolves to counted as "another
    # class", so a reader whose `Space` comes from an external package, a nested class or a
    # same-named def reads `Space.probe_knob is removed but still referenced` (false BREAKS)
    cls = "class Space:\n    def keep(self):\n        return 0\n\n    def probe_knob(self):\n        return 1\n"
    files = {HKP_PACK + "tuning.py": cls, HKP_PACK + "user.py": reader}
    repo, base = make_repo(tmp_path, files)
    head = commit(
        repo, {HKP_PACK + "tuning.py": cls.split("\n\n    def probe_knob")[0] + "\n"}
    )
    rows = rows_of(report(mod, capsys, repo, base, head), "symbols", "mismatch")
    assert not [r for r in rows if r["name"] == "Space.probe_knob"]


ENGINE_TREE = HKP + "src/engines/kernel_ingestor_engine/"
DESC_TREE = ENGINE_TREE + "descriptors/"
L1, L2 = "predict_engine", "sort_kernel_catalog"
SPLIT, SOLO, ROCKE_ENGINE = "FlyDSL/sdpa_bwd_split", "FlyDSL/solo", "rocKE/gfx950_attn"
ROCKE_942 = "rocKE/gfx942_attn"
EVERY_ENGINE = {SPLIT, SOLO, ROCKE_ENGINE, ROCKE_942}
SPLIT_ID = "00000000-0000-0000-0000-000000000001"
DQ_ID = "00000000-0000-0000-0000-000000000002"
SOLO_ID = "00000000-0000-0000-0000-000000000003"
ROCKE_ID = "00000000-0000-0000-0000-000000000004"
ROCKE_942_ID = "00000000-0000-0000-0000-000000000005"
DQ_DIR = DESC_TREE + "FlyDSL/sdpa_bwd_dq/"
DQ_DVC = DQ_DIR + "gfx950.dvc"
SHARED_PACK = ENGINE_TREE + "packs/PackFeatures.hpp"
#: A plugin SDK header outside `ingestor/` that the descriptor loader includes.
LOADER_INCLUDED = SDK_INC + "heuristics/uhd/Model.hpp"
SPLIT_MODELS = [(L1, "gfx950"), (L1, "gfx942"), (L2, "gfx950"), (L2, "gfx942")]


def census(arch) -> str:
    return f"ctest -R '^hip-kernel-provider-hkp-census-{arch}-' --no-tests=error"


def dvc(digit) -> str:
    return f"outs:\n- md5: {digit * 32}.dir\n  path: objects\n"


def model_path(engine, uid, role, arch, metric="tflops") -> str:
    return f"{DESC_TREE}{engine}/heuristics/{uid}/{role}/{arch}/{metric}/heuristic.uhd.json"


def model_doc(path, revision="r0") -> str:
    return json.dumps({"id": path, "trained_against": {"selector_revision": revision}})


def engine_files(engine, uid, name, refs=(), models=()) -> dict:
    """An engine's UED, naming the descriptors `refs` by id, and one model file for each
    (role, arch[, metric]) of `models`."""
    ued = f"{DESC_TREE}{engine}/{engine.rsplit('/', 1)[1]}.ued.json"
    ued_doc = {"id": uid, "name": name, "slots": [{"metadata": r} for r in refs]}
    files = {ued: json.dumps(ued_doc)}
    for role, arch, *metric in models:
        path = model_path(engine, uid, role, arch, *metric)
        files[path] = model_doc(path)
    return files


def heuristic_files(split_models=SPLIT_MODELS) -> dict:
    """The split engine, which reaches the `dq` directory (a sibling, with `.dvc` pointers) by
    UUID, an unrelated FlyDSL engine and two rocKE engines (gfx950, gfx942), each with its
    models; and the descriptor loader with the SDK header it includes."""
    return {
        DQ_DIR + "dq.kmd.json": json.dumps({"id": DQ_ID, "name": "dq"}),
        DQ_DVC: dvc("a"),
        DQ_DIR + "gfx942.dvc": dvc("a"),
        SHARED_PACK: "int shared;\n",
        SDK_INC + "ingestor/DescriptorLoader.hpp": "#include <hipdnn_plugin_sdk/heuristics/uhd/Model.hpp>\n",
        LOADER_INCLUDED: "int model;\n",
        **engine_files(SPLIT, SPLIT_ID, "hipkernel:flydsl_sdpa_bwd_split", [DQ_ID], split_models),
        **engine_files(SOLO, SOLO_ID, "hipkernel:flydsl_solo", models=[(L1, "gfx950")]),
        **engine_files(ROCKE_ENGINE, ROCKE_ID, "hipkernel:rocke_attn", models=[(L1, "gfx950")]),
        **engine_files(ROCKE_942, ROCKE_942_ID, "hipkernel:rocke_attn_942", models=[(L1, "gfx942")]),
    }  # fmt: skip


def models_in(files) -> set:
    return {p for p in files if p.endswith("/heuristic.uhd.json")}


def heuristic_models(data) -> set:
    return {r["path"] for r in rows_of(data, "heuristic")}


def engine_of(model) -> str:
    return model.removeprefix(DESC_TREE).split("/heuristics/")[0]


SPLIT_L1 = model_path(SPLIT, SPLIT_ID, L1, "gfx950")


def test_sibling_dvc_edit_flags_the_bound_models_of_that_arch_only(
    mod, capsys, tmp_path
):
    # catches: a `.dvc` edit in a directory an engine reaches by UUID (the #15769 shape) not
    # reaching its models; an L1 of another arch, or of an engine outside the closure, flagged;
    # the census handoff, the arch or the trigger missing from the row
    repo, base = make_repo(tmp_path, heuristic_files())
    head = commit(repo, {DQ_DVC: dvc("b")})
    data = report(mod, capsys, repo, base, head)
    l1 = model_path(SPLIT, SPLIT_ID, L1, "gfx950")
    l2 = model_path(SPLIT, SPLIT_ID, L2, "gfx950")
    assert heuristic_models(data) == {l1, l2}
    (row,) = [r for r in rows_of(data, "heuristic") if r["path"] == l1]
    assert row["arch"] == "gfx950" and not row["merged_only"]
    assert row["counterparts"] == [{"path": DQ_DVC, "line": 0, "moved": True}]
    assert "L1 predict_engine" in row["reason"]
    assert "hipkernel:flydsl_sdpa_bwd_split" in row["reason"]
    assert row["reason"].endswith(census("gfx950"))
    assert data["rollup"] == (
        "Runtime impact: NEEDS-DEVICE gfx950; NEEDS-HOST-CENSUS gfx950"
    )
    only = report(mod, capsys, repo, base, head, cmd="heuristics")
    assert only["rows"] == rows_of(data, "heuristic")


@needs_merge_tree
@pytest.mark.parametrize(
    "conflict", [False, True], ids=["clean-merge", "conflicted-trigger"]
)
def test_model_landing_on_the_target_after_the_branch_point_is_merged_only(
    mod, capsys, tmp_path, conflict
):
    # catches: the race of #15769: the target adds the gfx950 L1 after the branch edited the
    # sibling `.dvc`, so no diff of the branch holds a row, and only the merged view can; and
    # the conflict filter dropping that row because the target also edits the same `.dvc`
    # differently (a conflicted trigger is still a changed selector input)
    repo, base = make_repo(tmp_path, heuristic_files([(L1, "gfx942")]))
    head = branch_commit(repo, base, {DQ_DVC: dvc("b")}, "feature")
    landed = model_path(SPLIT, SPLIT_ID, L1, "gfx950")
    target = {landed: model_doc(landed), **({DQ_DVC: dvc("c")} if conflict else {})}
    tip = branch_commit(repo, base, target, "target")
    data = report(mod, capsys, repo, base, head, "--target-tip", tip)
    merged = next(v for v in data["views"] if v["label"] == "merged")
    assert merged["status"] == ("conflicted" if conflict else "ok")
    assert conflict == (DQ_DVC in merged["reason"])
    (row,) = rows_of(data, "heuristic")
    assert row["path"] == landed and row["status"] == "changed"
    assert row["merged_only"] and row["view"] == "merged"
    assert row["reason"].endswith(census("gfx950"))
    assert [c["path"] for c in row["counterparts"]] == [DQ_DVC]
    without = report(mod, capsys, repo, base, head)
    assert not rows_of(without, "heuristic")


@pytest.mark.parametrize(
    "split_models, content, flagged",
    [(SPLIT_MODELS, model_doc(SPLIT_L1, "r1"), False),
     (SPLIT_MODELS[1:], model_doc(SPLIT_L1), False),
     (SPLIT_MODELS, model_doc(SPLIT_L1) + "\n", True),
     (SPLIT_MODELS, json.dumps({**json.loads(model_doc(SPLIT_L1)), "notes": "retouched"}), True),
     (SPLIT_MODELS, "{ not json\n", True)],
    ids=["restamped", "added", "whitespace-touch", "metadata-touch", "unparseable"],
)  # fmt: skip
def test_only_a_model_the_diff_restamps_or_adds_gets_no_row(
    mod, capsys, tmp_path, split_models, content, flagged
):
    # catches: any touch of a model file (whitespace, metadata, a file that no longer parses)
    # read as the diff updating it, which drops the census request while the model still
    # records the old selector revision; or a restamped or new model flagged as unverified
    files = heuristic_files(split_models)
    repo, base = make_repo(tmp_path, files)
    head = commit(repo, {SHARED_PACK: "int changed;\n", SPLIT_L1: content})
    data = report(mod, capsys, repo, base, head)
    assert (SPLIT_L1 in heuristic_models(data)) == flagged
    assert heuristic_models(data) - {SPLIT_L1} == models_in(files) - {SPLIT_L1}


def test_l2_model_change_reaches_the_l1_models_of_its_engine_and_arch_only(
    mod, capsys, tmp_path
):
    # catches: an L2 change treated as a general descriptor change (every arch, every role),
    # or reaching the L2 itself or its sibling L2 models; or reaching no L1 at all
    models = [*SPLIT_MODELS, (L2, "gfx950", "bytes")]
    repo, base = make_repo(tmp_path, heuristic_files(models))
    l2 = model_path(SPLIT, SPLIT_ID, L2, "gfx950")
    head = commit(repo, {l2: model_doc(l2, "r1")})
    data = report(mod, capsys, repo, base, head)
    assert heuristic_models(data) == {model_path(SPLIT, SPLIT_ID, L1, "gfx950")}
    (row,) = rows_of(data, "heuristic")
    assert row["counterparts"] == [{"path": l2, "line": 0, "moved": True}]


@pytest.mark.parametrize(
    "path, engines",
    [(SHARED_PACK, EVERY_ENGINE),
     (ENGINE_TREE + "packs/FlydslSdpaShared.hpp", {SPLIT, SOLO}),
     (ENGINE_TREE + "packs/Gfx950AttentionDenseGeometry.hpp", {ROCKE_ENGINE}),
     (ENGINE_TREE + "IngestorPacks.hpp", EVERY_ENGINE),
     (ENGINE_TREE + "Gfx950Dispatch.cpp", EVERY_ENGINE),
     (HKP + "rocke/library/builders/attn.py", {ROCKE_ENGINE, ROCKE_942}),
     (HKP + "rocke/library/kernels/gfx942/attn.py", {ROCKE_942}),
     (HEADER, EVERY_ENGINE),
     (LOADER_INCLUDED, EVERY_ENGINE),
     (UTIL, EVERY_ENGINE),
     (HKP + "descriptor-packaging/tools/pack_all.py", EVERY_ENGINE),
     (DESC_TREE + "orphan/orphan.kdp.json", EVERY_ENGINE)],
    ids=["shared-pack", "flydsl-pack", "gfx-pack", "engine-source", "engine-source-naming-an-arch",
         "rocke-source", "rocke-source-naming-an-arch", "sdk-ingestor-header", "sdk-loader-header",
         "packer", "packer-tools", "unattributed-descriptor"],
)  # fmt: skip
def test_change_that_cannot_be_attributed_reaches_every_engine_it_may(
    mod, capsys, tmp_path, path, engines
):
    # catches: a fallback that reaches no engine (a pack of no producer prefix, an SDK header,
    # a header the loader includes, the packer's Python or tools, or a descriptor no UED
    # reaches); a producer-named pack, or a rocKE source, reaching another producer's engines;
    # a `packs/` or rocKE file that names an arch reaching the models of other archs, or an
    # engine source that names one reaching only that arch's models
    files = heuristic_files()
    repo, base = make_repo(tmp_path, files)
    head = commit(repo, {path: "{}\n" if path.endswith(".json") else "CHANGED = 1\n"})
    data = report(mod, capsys, repo, base, head)
    assert heuristic_models(data) == {
        m for m in models_in(files) if engine_of(m) in engines
    }
    assert {
        tuple(c["path"] for c in r["counterparts"]) for r in rows_of(data, "heuristic")
    } == {(path,)}


@pytest.mark.parametrize(
    "path",
    [DQ_DIR + "gfx950.SOURCE.md", DESC_TREE + "FlyDSL/solo/.gitignore",
     ENGINE_TREE + "packs/README.md", ENGINE_TREE + "test_descriptors/case.json",
     HKP + "rocke/library/tests/test_attn.py", SPLIT_L1],
    ids=["source-md", "gitignore", "packs-readme", "test-descriptor", "rocke-test",
         "l1-model-itself"],
)  # fmt: skip
def test_documentation_tests_and_l1_models_reach_no_engine(mod, capsys, tmp_path, path):
    # catches: a documentation or test edit, or the model a change edits, read as a change to
    # the engine's selector inputs
    repo, base = make_repo(tmp_path, heuristic_files())
    head = commit(
        repo, {path: "# changed\n" if path.endswith((".md", ".gitignore")) else "{}\n"}
    )
    data = report(mod, capsys, repo, base, head)
    assert not rows_of(data, "heuristic")


@pytest.mark.parametrize(
    "path",
    [HKP + "rocke/library/tests/CMakeLists.txt", HKP + "rocke/library/tests/deps.cmake",
     HKP + "rocke/library/tests/requirements.txt",
     ENGINE_TREE + "test_descriptors/CMakeLists.txt",
     ENGINE_TREE + "test_descriptors/unit/requirements.txt"],
    ids=["rocke-test-cmakelists", "rocke-test-cmake", "rocke-test-requirements",
         "engine-test-cmakelists", "engine-test-requirements"],
)  # fmt: skip
def test_build_and_dependency_files_in_test_directories_reach_no_engine(
    mod, capsys, tmp_path, path
):
    # catches: a test-directory CMake or requirements file, tagged `cmake` or `deps` ahead of
    # the test surface, read as a change to the engine's selector inputs
    repo, base = make_repo(tmp_path, heuristic_files())
    head = commit(repo, {path: "# changed\n"})
    data = report(mod, capsys, repo, base, head)
    assert not rows_of(data, "heuristic")


def test_rocke_build_file_outside_a_test_directory_still_reaches_rocke_engines(
    mod, capsys, tmp_path
):
    # catches: the test-path exclusion widened to every rocKE CMake or requirements file
    repo, base = make_repo(tmp_path, heuristic_files())
    head = commit(repo, {HKP + "rocke/library/requirements.txt": "# changed\n"})
    data = report(mod, capsys, repo, base, head)
    assert {engine_of(m) for m in heuristic_models(data)} == {ROCKE_ENGINE, ROCKE_942}


def test_descriptor_directory_without_a_descriptor_reaches_its_family_only(
    mod, capsys, tmp_path
):
    # catches: a `.dvc` in a FlyDSL directory that holds no `.json` file (no engine's closure
    # contains it) reaching the rocKE engines too, instead of the FlyDSL engines only
    files = {
        **heuristic_files(),
        DESC_TREE + "FlyDSL/pointer_only/gfx950.dvc": dvc("a"),
    }
    repo, base = make_repo(tmp_path, files)
    head = commit(repo, {DESC_TREE + "FlyDSL/pointer_only/gfx950.dvc": dvc("b")})
    data = report(mod, capsys, repo, base, head)
    assert {engine_of(m) for m in heuristic_models(data)} == {SPLIT, SOLO}


def test_several_triggers_fold_into_one_row_per_model(mod, capsys, tmp_path):
    # catches: one row per (model, trigger) instead of one per model, or a trigger dropped
    repo, base = make_repo(tmp_path, heuristic_files())
    head = commit(repo, {DQ_DVC: dvc("b"), SHARED_PACK: "int changed;\n"})
    data = report(mod, capsys, repo, base, head)
    rows = rows_of(data, "heuristic")
    assert len(rows) == len({r["path"] for r in rows})
    (row,) = [r for r in rows if r["path"] == model_path(SPLIT, SPLIT_ID, L1, "gfx950")]
    assert [c["path"] for c in row["counterparts"]] == sorted([DQ_DVC, SHARED_PACK])


@pytest.mark.parametrize(
    "arch, flagged",
    [("gfx11-generic", {"gfx1100", "gfx1151", "gfx11-generic"}),
     ("gfx1151", {"gfx1151", "gfx11-generic"}),
     ("gfx950", {"gfx950"})],
)  # fmt: skip
def test_generic_target_pointer_and_member_models_are_compared_after_expansion(
    mod, capsys, tmp_path, arch, flagged
):
    # catches: an arch compared by name, so a generic pointer misses its members' models, or a
    # member's pointer misses the model filed under the generic target
    archs = ["gfx950", "gfx1100", "gfx1151", "gfx11-generic"]
    files = {
        GENERIC: GFX11_TABLE,
        **{f"{DESC_TREE}{SOLO}/{a}.dvc": dvc("a") for a in archs},
        **engine_files(SOLO, SOLO_ID, "hipkernel:flydsl_solo", models=[(L1, a) for a in archs]),
    }  # fmt: skip
    repo, base = make_repo(tmp_path, files)
    head = commit(repo, {f"{DESC_TREE}{SOLO}/{arch}.dvc": dvc("b")})
    data = report(mod, capsys, repo, base, head)
    assert {r["arch"] for r in rows_of(data, "heuristic")} == flagged


def test_emit_fold_leaves_heuristic_rows_changed(mod, capsys, tmp_path):
    # catches: a heuristic row folded to inert by an emit that proves a rocKE module's IR
    # equal: that proof says nothing about a descriptor pointer the same change restamps
    roc_dvc = f"{DESC_TREE}{ROCKE_ENGINE}/gfx950.dvc"
    files = {BUILDER: BUILD, KDP: KDP_JSON, roc_dvc: dvc("a"),
             **engine_files(ROCKE_ENGINE, ROCKE_ID, "hipkernel:rocke_attn", models=[(L1, "gfx950")])}  # fmt: skip
    repo, base = make_repo(tmp_path, files)
    head = commit(repo, {BUILDER: BODY_EDIT, roc_dvc: dvc("b")})
    plain = report(mod, capsys, repo, base, head)
    emit = write_emit(tmp_path / "eq.json", repo, base, head)
    folded = report(mod, capsys, repo, base, head, "--emit", emit)
    assert {r["path"]: r["status"] for r in rows_of(plain, "file")} == {
        BUILDER: "changed"
    }
    assert {r["path"]: r["status"] for r in rows_of(folded, "file")} == {
        BUILDER: "inert"
    }
    (row,) = rows_of(folded, "heuristic")
    assert row["status"] == "changed" and row == rows_of(plain, "heuristic")[0]
    assert folded["rollup"] == (
        "Runtime impact: NEEDS-DEVICE gfx950; NEEDS-HOST-CENSUS gfx950"
    )


CHAIN, CHAIN_ID = "FlyDSL/chain", "00000000-0000-0000-0000-000000000006"
CHAIN_A_ID, CHAIN_B_ID = (
    "00000000-0000-0000-0000-000000000007",
    "00000000-0000-0000-0000-000000000008",
)
CHAIN_B_DIR = DESC_TREE + "FlyDSL/chain_b/"


@pytest.mark.parametrize(
    "back", [None, CHAIN_ID, CHAIN_A_ID], ids=["chain", "cycle-to-ued", "cycle-to-a"]
)
def test_descriptor_closure_follows_uuid_references_transitively(
    mod, capsys, tmp_path, back
):
    # catches: a closure that stops at the UED's own references, so a `.dvc` edit two hops
    # away (UED -> A -> B) reaches every engine instead of the one whose chain names it; or a
    # reference cycle back to the UED or to A that never terminates
    b_doc = {"id": CHAIN_B_ID, "name": "b", **({"back": back} if back else {})}
    files = {
        **heuristic_files(),
        DESC_TREE + "FlyDSL/chain_a/a.kmd.json": json.dumps({"id": CHAIN_A_ID, "name": "a", "next": CHAIN_B_ID}),
        CHAIN_B_DIR + "b.kmd.json": json.dumps(b_doc),
        CHAIN_B_DIR + "gfx950.dvc": dvc("a"),
        **engine_files(CHAIN, CHAIN_ID, "hipkernel:flydsl_chain", [CHAIN_A_ID], [(L1, "gfx950")]),
    }  # fmt: skip
    repo, base = make_repo(tmp_path, files)
    head = commit(repo, {CHAIN_B_DIR + "gfx950.dvc": dvc("b")})
    data = report(mod, capsys, repo, base, head)
    assert heuristic_models(data) == {model_path(CHAIN, CHAIN_ID, L1, "gfx950")}


HIP_ENGINE, HIP_ID = (
    "HipMlops/batchnorm_backward",
    "00000000-0000-0000-0000-000000000009",
)
HIP_SIBLING, HIP_SIBLING_ID = (
    "HipMlops/batchnorm_forward",
    "00000000-0000-0000-0000-00000000000b",
)
HIP_SHARED_ID = "00000000-0000-0000-0000-00000000000a"


@pytest.mark.parametrize(
    "path, engines",
    [(DESC_TREE + HIP_ENGINE + "/kernels/bn.hip", {HIP_ENGINE}),
     (DESC_TREE + "HipMlops/include/common.hpp", {HIP_ENGINE, HIP_SIBLING})],
    ids=["engine-kernel-source", "producer-root-header"],
)  # fmt: skip
def test_descriptor_tree_file_reaches_the_engine_whose_directory_holds_it(
    mod, capsys, tmp_path, path, engines
):
    # catches: a file below an engine's directory (the HIP engines keep kernel sources in
    # `kernels/`) matched only against the closure directories themselves, so it reaches
    # every engine; a producer's root, here the directory of a descriptor the engine reaches,
    # counted as an engine directory, so a header shared by the producer reaches only the
    # engine whose closure contains that root; or a header no closure holds falling back to
    # every engine, so it reaches the engines of other families, not just the producer's
    files = {
        **heuristic_files(),
        DESC_TREE + "HipMlops/shared.kmd.json": json.dumps({"id": HIP_SHARED_ID, "name": "shared"}),
        DESC_TREE + HIP_ENGINE + "/kernels/bn.hip": "int bn;\n",
        DESC_TREE + "HipMlops/include/common.hpp": "int common;\n",
        **engine_files(HIP_ENGINE, HIP_ID, "hipkernel:hip_bn", [HIP_SHARED_ID], [(L1, "gfx950")]),
        **engine_files(HIP_SIBLING, HIP_SIBLING_ID, "hipkernel:hip_bn_fwd", models=[(L1, "gfx950")]),
    }  # fmt: skip
    repo, base = make_repo(tmp_path, files)
    head = commit(repo, {path: "int changed;\n"})
    data = report(mod, capsys, repo, base, head)
    assert heuristic_models(data) == {
        m for m in models_in(files) if engine_of(m) in engines
    }


def test_l2_model_under_a_generic_target_reaches_the_l1_models_of_its_members(
    mod, capsys, tmp_path
):
    # catches: an L2's arch compared by name, so an L2 filed under a generic target reaches
    # no L1 of a member arch
    models = [(L2, "gfx11-generic"), (L1, "gfx1100"), (L1, "gfx1151"), (L1, "gfx950")]
    files = {
        GENERIC: GFX11_TABLE,
        **engine_files(SOLO, SOLO_ID, "hipkernel:flydsl_solo", models=models),
    }
    repo, base = make_repo(tmp_path, files)
    l2 = model_path(SOLO, SOLO_ID, L2, "gfx11-generic")
    head = commit(repo, {l2: model_doc(l2, "r1")})
    data = report(mod, capsys, repo, base, head)
    assert heuristic_models(data) == {
        model_path(SOLO, SOLO_ID, L1, a) for a in ("gfx1100", "gfx1151")
    }


@pytest.mark.parametrize(
    "broken", ["{ not json\n", "[1, 2]\n"], ids=["not-json", "not-an-object"]
)
def test_unreadable_descriptor_and_model_of_no_engine_leave_the_other_rows(
    mod, capsys, tmp_path, broken
):
    # catches: a descriptor that is not a JSON object beside an engine aborting the engine
    # index (no row, or a failed report); or a model whose directory names no UED `id`
    # flagged
    orphan = model_path(SOLO, "00000000-0000-0000-0000-0000000000ff", L1, "gfx950")
    files = {
        **heuristic_files(),
        DESC_TREE + SOLO + "/broken.json": broken,
        orphan: model_doc(orphan),
    }
    repo, base = make_repo(tmp_path, files)
    head = commit(repo, {SHARED_PACK: "int changed;\n"})
    data = report(mod, capsys, repo, base, head)
    assert heuristic_models(data) == models_in(files) - {orphan}


def test_more_than_three_triggers_are_counted_not_listed_in_the_reason(
    mod, capsys, tmp_path
):
    # catches: a reason that lists every trigger, or that drops the ones it does not show
    # without counting them
    repo, base = make_repo(tmp_path, heuristic_files())
    changed = {DQ_DVC: dvc("b"), SHARED_PACK: "int changed;\n", HEADER: "CHANGED = 1\n",
               UTIL: "CHANGED = 1\n"}  # fmt: skip
    head = commit(repo, changed)
    data = report(mod, capsys, repo, base, head)
    (row,) = [r for r in rows_of(data, "heuristic") if r["path"] == SPLIT_L1]
    assert [c["path"] for c in row["counterparts"]] == sorted(changed)
    assert ", +1 more)" in row["reason"] and sorted(changed)[-1] not in row["reason"]


@needs_merge_tree
def test_model_file_written_on_both_sides_is_conflicted_and_gets_no_merged_row(
    mod, capsys, tmp_path
):
    # catches: a heuristic row kept for a model file that conflicts in the merged view: the
    # file holds conflict markers there, so it no longer reads as updated, and the branch's
    # `.dvc` edit would flag it
    repo, base = make_repo(tmp_path, heuristic_files())
    head = branch_commit(
        repo, base, {SPLIT_L1: model_doc(SPLIT_L1, "r1"), DQ_DVC: dvc("b")}, "feature"
    )
    tip = branch_commit(repo, base, {SPLIT_L1: model_doc(SPLIT_L1, "r2")}, "target")
    data = report(mod, capsys, repo, base, head, "--target-tip", tip)
    merged = next(v for v in data["views"] if v["label"] == "merged")
    assert merged["status"] == "conflicted" and SPLIT_L1 in merged["reason"]
    assert SPLIT_L1 not in heuristic_models(data)


@needs_merge_tree
@pytest.mark.parametrize(
    "branch, flagged",
    [({SPLIT_L1: model_doc(SPLIT_L1, "r1")}, {SPLIT_L1}),
     ({DQ_DIR + "gfx950.SOURCE.md": "# notes\n"}, set())],
    ids=["branch-retrains-the-model", "branch-leaves-the-model"],
)  # fmt: skip
def test_target_moving_the_engine_of_a_model_the_branch_retrained_is_merged_only(
    mod, capsys, tmp_path, branch, flagged
):
    # catches: the reverse race: the branch retrains the gfx950 L1 while the target edits the
    # `.dvc` its engine reaches, so neither diff holds a row; or the target's own changes
    # flagging a model the branch left alone (that is the target's state, not this change's)
    repo, base = make_repo(tmp_path, heuristic_files())
    head = branch_commit(repo, base, branch, "feature")
    tip = branch_commit(repo, base, {DQ_DVC: dvc("c")}, "target")
    data = report(mod, capsys, repo, base, head, "--target-tip", tip)
    rows = rows_of(data, "heuristic")
    assert heuristic_models(data) == flagged
    for row in rows:
        assert row["merged_only"] and row["view"] == "merged"
        assert [c["path"] for c in row["counterparts"]] == [DQ_DVC]
        assert row["reason"].endswith(census("gfx950"))


@pytest.mark.parametrize(
    "rows, rollup",
    [([("heuristic", "changed", "gfx950")], "NEEDS-HOST-CENSUS gfx950"),
     ([("data", "changed", "gfx942")], "NEEDS-DEVICE gfx942"),
     ([("heuristic", "changed", "gfx950"), ("data", "changed", "gfx942")],
      "NEEDS-DEVICE gfx942; NEEDS-HOST-CENSUS gfx950"),
     ([("heuristic", "changed", "gfx950"), ("symbols", "mismatch", "gfx942")], "BREAKS")],
    ids=["heuristic-only", "device-only", "mixed", "breaks-first"],
)  # fmt: skip
def test_rollup_names_host_census_archs_apart_from_device_archs(mod, rows, rollup):
    # catches: a heuristic row, whose check is a host census with no device, read as a
    # device run; or a census or device token taking precedence over BREAKS
    made = [mod.make_row(kind, f"{kind}.json", 0, kind, status, "", arch=arch)
            for kind, status, arch in rows]  # fmt: skip
    assert mod.rollup(made) == f"Runtime impact: {rollup}"
