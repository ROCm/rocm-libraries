# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Exercise shipped Equality files with the CPU planners, the generator and origami-score."""

import json
import os
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

pytest.importorskip("tensilelite.Kintsugi", reason="requires the TensileLite Python environment")
pytest.importorskip("rocisa", reason="requires the TensileLite rocisa module")

from tensilelite.Kintsugi import check_patched, structural_parameters
from tensilelite.Kintsugi.parameters import tunable_parameters

from .. import structure
from ..graph_structure import value_text
from ..logic_patch import LogicText, parse, unified_diff
from ..schema import decode, encode, sha256

HIPBLASLT = Path(__file__).resolve().parents[3]
SHIPPED = HIPBLASLT / "library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full"
LOGIC = (
    SHIPPED / "aquavanjaram/gfx942/Equality/aquavanjaram_Cijk_Ailk_Bljk_BBS_BH_Bias_UserArgs.yaml"
)
# The list layout, which TensileLite's own writer does not reproduce byte for byte.
LISTED = SHIPPED / "gfx1201/Equality/gfx1201_Cijk_Ailk_Bljk_HHS_BH_HAS_UserArgs.yaml"


@pytest.fixture(scope="module", autouse=True)
def prerequisites():
    if not shutil.which(os.environ.get("KINTSUGI_SCORER", "origami-score")):
        pytest.skip("set KINTSUGI_SCORER or put origami-score on PATH")
    if not LOGIC.is_file():
        pytest.skip("requires the shipped gfx942 Equality logic")


def cli(*args, seed="13"):
    return subprocess.run(
        [sys.executable, "-B", "-m", "kintsugi", *args, "--json"],
        cwd=HIPBLASLT / "utilities",
        env=dict(
            os.environ,
            HIP_VISIBLE_DEVICES="-1",
            ROCR_VISIBLE_DEVICES="-1",
            CUDA_VISIBLE_DEVICES="-1",
            PYTHONHASHSEED=seed,
        ),
        capture_output=True,
        timeout=120,
    )


def embedded(page):
    data = re.search(rb'<script type="application/json" id="graph-data">(.*?)</script>', page, re.S)
    return json.loads(data.group(1))[0]


def test_gfx942_planner_scorer_and_cli(tmp_path):
    cache = tmp_path / "never.csv"
    saved = tmp_path / "report.json"
    html = tmp_path / "report.html"
    args = [
        "run",
        "--logic",
        LOGIC,
        "--dry-run",
        "--output",
        saved,
        "--overlay",
        cache,
        "--html",
        html,
    ]
    pages = []
    for seed in ("13", "37"):
        pages.append((cli(*args, seed=seed), html.read_bytes()))
    (first, page), (second, again) = pages
    assert first.returncode == second.returncode == 0, (first.stdout, first.stderr)
    report = decode(first.stdout)
    assert first.stdout == second.stdout == saved.read_bytes() == encode(report)
    assert page == again and page.lower().startswith(b"<!doctype html>")
    graph = embedded(page)
    assert graph["summary_index"]["counts"]["tiers"]["edits"]["runtime"] == 4
    assert graph["summary_index"]["counts"]["tiers"]["edits"]["compile_time"] > 4
    assert not [
        edit for edit in report["candidates"] if edit["edit"]["param"] not in tunable_parameters()
    ]
    provenance = report["prediction_provenance"]
    assert (
        report["source"]["logic_sha256"] == provenance["logic_sha256"] == sha256(LOGIC.read_bytes())
    )
    assert report["arch"] == provenance["hardware"]["arch"] == "gfx942"
    assert report["source"]["tensilelite_git"] == provenance["tensilelite_git"]
    assert report["source"]["edit_id_scheme"] == provenance["edit_id_scheme"] == "logic-row-v1"
    assert len(report["candidates"]) == 4
    assert [record["edit_id"] for record in report["measurements"]] == report["queue"]
    assert len(report["queue"]) == 3
    for row in report["candidates"]:
        assert row["expected_backend"] == "formocast"
        assert {result["backend"] for result in row["predictions"]} == {
            "origami-analytical",
            "formocast",
        }
    assert report["exported"] == []
    assert all(record["verifier"] == "fixture" for record in report["measurements"])
    replay = cli("export", "--report", saved, "--overlay", cache)
    assert replay.returncode == 3 and decode(replay.stdout)["exported"] == []
    assert not cache.exists()


@pytest.mark.parametrize("name", ["nonlogic.yaml", "wrong.yml"])
def test_invalid_logic_reports_bad_input(name, tmp_path):
    path = tmp_path / name
    path.write_text("---\nNotLogic: true\n")
    process = cli("candidates", "--logic", path)
    assert process.returncode == 2
    result = decode(process.stdout)
    assert result["exit_code"] == 2 and result["error"]
    assert b"Traceback" not in process.stderr


@pytest.fixture(scope="module")
def planned(tmp_path_factory):
    """The structure plan of the gfx942 file, replayed and forecast once."""
    path = tmp_path_factory.mktemp("structure") / "structure.json"
    process = cli("structure", "--logic", LOGIC, "--output", path)
    assert process.returncode == 0, process.stderr
    assert process.stdout == path.read_bytes()
    return path, decode(process.stdout)


def values_of(kernel, name):
    return next(item for item in kernel["parameters"] if item["name"] == name)["candidates"]


def chosen(plan, test):
    """The first candidate that passes ``test``, with its kernel and parameter."""
    return next(found for found in structure.candidates(plan) if test(*found))


def setting(parameter, candidate):
    return f"{parameter['name']}={value_text(candidate['to'])}"


def test_gfx942_structure_is_what_the_generator_derives(planned):
    path, plan = planned
    again = cli("structure", "--logic", LOGIC, seed="37")
    assert again.stdout == path.read_bytes()
    structure.validate(plan)
    assert plan["arch"] == "gfx942" and plan["source"]["logic_format"] == "dict"
    assert plan["source"]["logic_sha256"] == sha256(LOGIC.read_bytes())
    names = [entry["name"] for entry in plan["parameters"]]
    assert names == list(structural_parameters()) and not set(names) & set(tunable_parameters())

    kernel = plan["solutions"][0]
    usage = kernel["lds"]
    assert kernel["reason"] is None and 0 < usage["used"] <= usage["limit"]
    assert kernel["quantities"]["LdsNumBytes"] == usage["used"]
    assert [parameter["name"] for parameter in kernel["parameters"]] == names

    # A wave tile the device cannot hold, even with its companions released, is refused
    # with the generator's own sentence.
    _, _, wide = chosen(
        plan,
        lambda _, parameter, value: parameter["name"] == "MIWaveTile"
        and not value["legal"]
        and value["lds"] is not None,
    )
    assert wide["lds"]["used"] > wide["lds"]["limit"] == usage["limit"]
    assert wide["reject_reasons"] == [
        f"Kernel Uses {wide['lds']['used']} > {wide['lds']['limit']} bytes of LDS"
    ]
    assert not wide["changes"] and wide["kernel_changed"] is None
    # One that fits once the generator re-derives a smaller DepthU is a released move.
    _, _, released = chosen(
        plan,
        lambda _, parameter, value: parameter["name"] == "MIWaveTile" and value["to"] == [8, 8],
    )
    assert released["legal"] and released["closure"]["DepthU"] == [64, 32]
    assert released["lds"]["used"] <= usage["limit"]

    # A legal one resizes the macro tile and compiles to another kernel.
    _, _, narrow = chosen(
        plan, lambda _, parameter, value: parameter["name"] == "MIWaveTile" and value["legal"]
    )
    assert narrow["kernel_changed"] and {"MacroTile0", "MacroTile1"} & set(narrow["quantities"])
    assert "MIWaveTile" in narrow["changes"] and narrow["lds"]["used"] <= usage["limit"]

    # A launch argument stored in the logic changes no kernel binary.
    mapping = values_of(kernel, "WorkGroupMappingXCC")
    assert mapping and all(value["legal"] and not value["kernel_changed"] for value in mapping)

    forecasts = structure.forecasts(plan)
    scored = {
        parameter["name"]
        for _, parameter, value in structure.candidates(plan)
        if any(entry["expected_backend"] for entry in forecasts.get(value["id"], ()))
    }
    assert {"MIWaveTile", "DepthU"} <= scored and "PrefetchLocalRead" not in scored
    unread = forecasts[values_of(kernel, "PrefetchLocalRead")[0]["id"]][0]
    assert unread["expected_backend"] is None and unread["detail"]
    assert plan["predictions"]["provenance"]["hardware"]["arch"] == "gfx942"


def patch_and_read_back(logic, plan, found, directory):
    """Patch one planned value, apply its diff with git and replay the patched file."""
    kernel, parameter, value = found
    slot = kernel["solution_index"]
    patched, diff = directory / "patched.yaml", directory / "edit.patch"
    process = cli(
        "patch",
        "--logic",
        logic,
        "--solution",
        str(slot),
        "--set",
        setting(parameter, value),
        "--output",
        patched,
        "--diff",
        diff,
    )
    assert process.returncode == 0, (process.stdout, process.stderr)
    verdict = decode(process.stdout)
    assert verdict["legal"] and verdict["solution_index"] == slot
    assert verdict["changes"] == value["changes"] and verdict["closure"] == value["closure"]
    assert verdict["kernel_changed"] == value["kernel_changed"]
    assert verdict["patch"]["patched_sha256"] == sha256(patched.read_bytes())
    assert verdict["patch"]["diff"] == diff.read_text()

    # Only this solution changes, in the fields of the edit and a new UID for the new kernel.
    before, after = parse(logic.read_bytes()), parse(patched.read_bytes())
    listed = isinstance(before, list)
    old, new = (before[5], after[5]) if listed else (before["Solutions"], after["Solutions"])
    defaults = LogicText(logic.read_bytes()).defaults
    wanted = {**defaults, **old[slot], **{key: pair[1] for key, pair in value["changes"].items()}}
    for key in value["removed"]:
        wanted.pop(key)
        wanted.update({key: defaults[key]} if key in defaults else {})
    uid = wanted["SolutionUID"] = verdict["patch"]["solution_uid"]
    assert {**defaults, **new[slot]} == wanted and uid != old[slot]["SolutionUID"]
    old[slot] = new[slot] = None
    assert after == before

    # The diff applies to a checkout, and git writes the bytes the command wrote.
    target = directory / "checkout" / verdict["source"]["logic_file"]
    target.parent.mkdir(parents=True)
    target.write_bytes(logic.read_bytes())
    subprocess.run(["git", "init", "-q"], cwd=directory / "checkout", check=True)
    subprocess.run(["git", "apply", str(diff)], cwd=directory / "checkout", check=True)
    assert target.read_bytes() == patched.read_bytes()

    # TensileLite loads the patched file and derives what the plan said it would.
    expected = {parameter["name"]: value["to"], **value["quantities"]}
    expected.update({key: pair[1] for key, pair in value["closure"].items()})
    check_patched(patched.read_bytes(), slot, expected)
    with pytest.raises(ValueError, match="TensileLite derives"):
        check_patched(logic.read_bytes(), slot, expected)
    return verdict


def test_gfx942_patch_is_checked_and_read_back_by_the_generator(planned, tmp_path):
    _, plan = planned
    found = chosen(
        plan, lambda _, parameter, value: parameter["name"] == "MIWaveTile" and value["legal"]
    )
    verdict = patch_and_read_back(LOGIC, plan, found, tmp_path)
    assert verdict["source"]["logic_format"] == "dict"

    kernel, parameter, wide = chosen(
        plan, lambda _, parameter, value: parameter["name"] == "MIWaveTile" and not value["legal"]
    )
    slot = str(kernel["solution_index"])
    target = tmp_path / "refused.yaml"
    refused = cli(
        "patch",
        "--logic",
        LOGIC,
        "--solution",
        slot,
        "--set",
        setting(parameter, wide),
        "--output",
        target,
    )
    assert refused.returncode == 3 and not target.exists()
    answer = decode(refused.stdout)
    assert answer["reject_reasons"] == wide["reject_reasons"] and answer["patch"] is None

    for request, message in (
        ("GlobalSplitU=2", "runtime-tunable, not structural"),
        ("MIWaveTile=[4]", "two positive integers"),
        ("NoSuchParameter=1", "not a structural parameter"),
    ):
        process = cli("patch", "--logic", LOGIC, "--solution", slot, "--set", request)
        assert process.returncode == 2 and message in decode(process.stdout)["error"], request
    assert sha256(LOGIC.read_bytes()) == plan["source"]["logic_sha256"]


@pytest.mark.resource
def test_gfx1201_list_layout_patches_by_line(tmp_path):
    if not LISTED.is_file():
        pytest.skip("requires the shipped gfx1201 Equality logic")
    process = cli("structure", "--logic", LISTED, "--no-forecast")
    assert process.returncode == 0, process.stderr
    plan = decode(process.stdout)
    assert plan["arch"] == "gfx1201" and plan["source"]["logic_format"] == "list"
    assert "predictions" not in plan
    # An edit that is legal only with a companion value TensileLite derives again.
    found = chosen(plan, lambda _, parameter, value: value["legal"] and value["closure"])
    verdict = patch_and_read_back(LISTED, plan, found, tmp_path)
    assert verdict["source"]["logic_format"] == "list" and verdict["closure"]
    assert verdict["pinned_reject_reasons"]


def test_gfx942_graph_joins_both_tiers_and_keeps_them_apart(planned, tmp_path):
    path, plan = planned
    report, data = tmp_path / "report.json", tmp_path / "graph.json"
    run = cli("run", "--logic", LOGIC, "--dry-run", "--output", report, "--no-structure")
    assert run.returncode == 0, run.stderr
    process = cli(
        "graph", "--report", report, "--logic", LOGIC, "--structure", path, "--output", data
    )
    assert process.returncode == 0, process.stderr
    graph = decode(process.stdout)
    assert graph["schema"] == "kintsugi.graph/2" and process.stdout == data.read_bytes()
    for item in [*graph["nodes"], *graph["edges"], *graph["edits"]]:
        assert item["tier"] in ("runtime", "compile_time"), item
        assert item["provenance"] in ("static_oracle", "analytical", "measured", "unmeasured"), item
    planned_values = list(structure.candidates(plan))
    tiers = Counter(edit["tier"] for edit in graph["edits"])
    assert tiers == dict(runtime=4, compile_time=len(planned_values))
    assert {edit["param"] for edit in graph["edits"] if edit["tier"] == "runtime"} <= set(
        tunable_parameters()
    )

    structural = [edit for edit in graph["edits"] if edit["tier"] == "compile_time"]
    assert {edit["id"] for edit in structural} == {value["id"] for _, _, value in planned_values}
    assert not {edit["id"] for edit in structural} & set(decode(report.read_bytes())["queue"])
    classes = Counter(edit["evidence"]["class"] for edit in structural)
    assert set(classes) == {"analytical", "unmeasured", "blocked"}
    assert all(not edit["measurable"] and edit["measurement"] is None for edit in structural)
    assert all((edit["recipe"] is None) == (edit["status"] == "illegal") for edit in structural)
    shells = " ".join(command["shell"] for command in graph["runnable_commands"])
    assert not [edit for edit in structural if edit["id"] in shells or edit["selector"] in shells]

    # The graph's patch lines are the diff the patch command writes for the same value.
    text = LogicText(LOGIC.read_bytes())
    edit = next(edit for edit in structural if edit["param"] == "DepthU" and edit["recipe"])
    slot = edit["solution_index"]
    start = text.blocks[slot].start
    operations = [(start + first, count, added) for first, count, added in edit["recipe"]["patch"]]
    written = cli("patch", "--logic", LOGIC, "--keep-uid", *edit["recipe"]["arguments"])
    assert written.returncode == 0, written.stderr
    assert decode(written.stdout)["patch"]["diff"] == unified_diff(
        graph["source"]["logic_file"], text.lines, operations
    )
    block = next(node for node in graph["nodes"] if node["id"] == edit["solution"])["logic_text"]
    assert block["line"] == start + 1 and block["text"] == text.lines[start : text.blocks[slot].end]
    rebuild = graph["command_template"]["structural"]["rebuild"]
    assert rebuild["argv"] == ["invoke", "build", "-ca", "gfx942", "-f", "gfx942/Equality/*"]
