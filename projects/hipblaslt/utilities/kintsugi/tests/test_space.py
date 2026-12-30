# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The parameter space on the command line and as one offline page."""

import base64
import hashlib
import json
import re
import shutil
import subprocess
import sys
import zlib
from copy import deepcopy
from pathlib import Path

import pytest

from .. import bench_runner, scoring, space_html, structure
from ..cli import main
from ..schema import SchemaError, decode, encode
from ..space import reader
from ..space_html import page_payload, render_space
from .space_cases import (
    BYPASS,
    BYPASS_SLOT,
    FIXTURE,
    FIXTURES,
    GRID,
    HOSTILE,
    RANGE,
    activated,
    exported,
    kintsugi,
    requires_generator,
    shipped,
)
from .test_launcher import PLACEHOLDER

DATA = re.compile(
    r'<script type="([^"]+)" id="space-data" data-encoding="([^"]+)">(.*?)</script>', re.S
)


@pytest.fixture(scope="module")
def document(tmp_path_factory):
    requires_generator()
    return activated(FIXTURE, tmp_path_factory.mktemp("space"))


def embedded(page):
    kind, encoding, body = DATA.search(page).groups()
    if encoding == "json":
        assert kind == "application/json"
        return json.loads(body)
    assert (kind, encoding) == ("application/octet-stream", "deflate-base64")
    return json.loads(zlib.decompress(base64.b64decode(body)))


def cli(capsys, *args):
    code = main([str(arg) for arg in args])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_reader_checks_a_document_without_the_generator(document):
    again = reader.load(encode(document))
    assert again == document and again["schema"] == reader.SCHEMA == "kintsugi.space/1"
    rows = reader.rows(again)
    assert len(rows) == 2 and rows[0]["profile"] == "logic-load"
    section = again["witnesses"][0]
    pins = [("solution/DepthU", "effective", 64)]
    found = reader.support(rows, pins, profile="logic-load", context=section["context"]["id"])
    assert [row["slot"] for row in found] == [0, 1]
    assert reader.light(again, 0)["witness"]["id"] == section["ids"][0]
    for change, message in (
        (lambda d: d.update(schema="kintsugi.graph/2"), "not a kintsugi.space/1"),
        (lambda d: d.update(edges=[]), "expected the sections"),
        (lambda d: d["witnesses"][0].update(outcome={}), "'outcome' is not part of the space"),
        (lambda d: d["witnesses"][0].update(scope="sampled"), "names its scope"),
        (
            lambda d: d["witnesses"][0]["columns"].update({"solution/NotAField": {}}),
            "solution/NotAField has no field in the catalog",
        ),
        # A witness is a complete assignment, so a document without its columns is refused.
        (
            lambda d: d["witnesses"][0].update(columns={}),
            "every witness requests a field that has a default",
        ),
        (
            lambda d: d["witnesses"][0]["columns"].pop("derived/MacroTile0"),
            "the witness identifiers do not match the columns",
        ),
        (lambda d: d["witnesses"][0]["rows"].update(slot=""), "one slot per row"),
        (
            lambda d: d["witnesses"][0]["attestation"].update(type_mismatches=3),
            "the type-mismatch count names its slots",
        ),
    ):
        broken = deepcopy(document)
        change(broken)
        with pytest.raises(SchemaError, match=message):
            reader.load(encode(broken))
    with pytest.raises(SchemaError, match="duplicate"):
        reader.load(b'{"schema": 1, "schema": 2}')


def test_space_holds_no_workflow_objects(document):
    """Only fields and witnesses. No outcome, guard or edit node and no pairwise edge."""
    text = encode(document).decode()
    for word in ('"edges"', '"nodes"', '"outcome"', '"guard"', '"edit"', '"candidates"', "graph/2"):
        assert word not in text
    assert set(document) == {"schema", "catalog", "witnesses", "queries", "evidence"}
    assert document["queries"] == [] and document["evidence"] == []
    section = document["witnesses"][0]
    assert set(section) == {
        "profile",
        "scope",
        "context",
        "source",
        "attestation",
        "slots",
        "ids",
        "states",
        "unchecked",
        "refused",
        "mismatched",
        "fields",
        "unclassified",
        "columns",
        "rows",
    }
    assert all(
        set(column) <= {"values", "e", "r", "o", "d", "same"}
        for column in section["columns"].values()
    )


def test_catalog_command(capsys, tmp_path):
    requires_generator()
    from tensilelite.Kintsugi.space.catalog import build_catalog

    saved = tmp_path / "catalog.json"
    code, out, _ = cli(capsys, "space", "catalog", "--arch", "gfx942", "--json", "--output", saved)
    assert code == 0 and out.encode() == saved.read_bytes()
    catalog = decode(saved.read_bytes())
    assert catalog == json.loads(json.dumps(build_catalog("gfx942")))
    code, out, _ = cli(capsys, "space", "catalog", "--arch", "gfx942")
    assert code == 0 and re.fullmatch(r"gfx942: \d+ fields in \d+ lanes, \d+ rules\n", out)
    code, _, err = cli(capsys, "space", "catalog", "--arch", "gfx000")
    assert code == 2 and "does not support" in err


def test_light_command(capsys, document):
    requires_generator()
    code, out, _ = cli(
        capsys, "space", "light", "--logic", FIXTURE, "--slot", 0, "--row", 0, "--json"
    )
    assert code == 0
    record = decode(out.encode())
    assert record == json.loads(json.dumps(reader.light(document, 0, 0)))
    assert record["witness"]["state"] == "accepted" and record["witness"]["scope"] == "full"
    assert record["row"]["launch"] == {
        "launch/M": 4096,
        "launch/N": 1024,
        "launch/Batch": 1,
        "launch/K": 16384,
    }
    code, out, _ = cli(capsys, "space", "light", "--logic", FIXTURE, "--slot", 1)
    assert code == 0 and out.startswith("slot 1: accepted, ") and "1 row" in out
    code, _, err = cli(capsys, "space", "light", "--logic", FIXTURE, "--slot", 7)
    assert code == 2 and "no slot 7" in err
    code, _, err = cli(capsys, "space", "light", "--logic", FIXTURE, "--slot", 0, "--row", 1)
    assert code == 2 and "selects slot 1" in err


def test_export_command_writes_the_page_and_the_documents(capsys, tmp_path, document):
    requires_generator()
    page, saved = tmp_path / "space.html", tmp_path / "space.json"
    code, out, _ = cli(
        capsys,
        "space",
        "export",
        "--logic",
        FIXTURE,
        "--output",
        page,
        "--space-json",
        saved,
        "--slot",
        1,
    )
    assert code == 0 and out.startswith(f"wrote {page} (")
    assert "gfx942.yaml: 2 kernels, 0 unchecked, 2 rows (accepted)" in out
    assert decode(saved.read_bytes()) == [document]
    text = page.read_text(encoding="utf-8")
    assert text == render_space(document, select=1)
    payload = embedded(text)
    assert payload == json.loads(json.dumps(page_payload(document, select=1)))
    assert payload["select"] == 1 and payload["schema"] == "kintsugi.space-page/1"
    code, out, _ = cli(capsys, "space", "export", "--logic", FIXTURE, "--output", page, "--json")
    summary = decode(out.encode())
    assert code == 0 and summary["bytes"] == page.stat().st_size < summary["target_bytes"]
    assert summary["files"][0]["kernels"] == 2 and summary["rows_embedded"] is True
    code, _, err = cli(capsys, "space", "export", "--logic", FIXTURE, "--output", FIXTURE)
    assert code == 2 and "cannot overwrite" in err
    code, _, err = cli(capsys, "space", "export", "--logic", FIXTURE, "--output", page, "--slot", 9)
    assert code == 5 and "no slot 9" in err


def test_page_is_self_contained_and_repeatable(document):
    page = render_space(document)
    assert page == render_space(deepcopy(document)) == render_space([document])
    assert page.lower().startswith("<!doctype html>")
    assert not re.findall(r"https?://", page)
    for pattern in (
        r"\bsrc\s*=",
        r"\bhref\s*=",
        r"url\(",
        r"@import",
        r"<link",
        r"<iframe",
        r"\bfetch\(",
        r"XMLHttpRequest",
        r"\bimport\(",
        r"WebSocket",
        r"webgl",
        r"\beval\(",
        r"innerHTML",
    ):
        assert not re.search(pattern, page, re.I), pattern
    assert page.count("<script") == 2 and page.count("<style") == 1
    policy = re.search(r'Content-Security-Policy" content="([^"]+)"', page).group(1)
    assert policy.startswith("default-src 'none'")
    for tag, directive in (("script", "script-src"), ("style", "style-src")):
        body = re.search(rf"<{tag}>(.*?)</{tag}>", page, re.S).group(1)
        digest = base64.b64encode(hashlib.sha256(body.encode()).digest()).decode()
        assert f"{directive} 'sha256-{digest}'" in policy
    assert '<canvas id="base">' in page and "<svg" not in page
    assert 'getContext("2d")' in page


def test_large_payloads_are_deflated_and_read_back(document):
    plain = render_space(document, deflate=False)
    packed = render_space(document, deflate=True)
    assert 'data-encoding="json"' in plain and 'data-encoding="deflate-base64"' in packed
    assert embedded(plain) == embedded(packed) == json.loads(json.dumps(page_payload(document)))
    assert packed == render_space(document, deflate=True)
    assert len(packed) < len(plain)
    body = DATA.search(packed).group(3)
    assert re.fullmatch(r"[A-Za-z0-9+/=]+", body)
    assert render_space(document) == plain  # a small payload stays readable


def test_hostile_text_cannot_leave_the_data_block(document):
    hostile = deepcopy(document)
    section = hostile["witnesses"][0]
    section["source"]["logic_file"] = HOSTILE
    section["columns"]["record/SolutionNameMin"]["values"][0] = HOSTILE
    hostile["catalog"]["fields"][0]["description"] = HOSTILE
    hostile["catalog"]["lanes"][1]["label"] = HOSTILE
    for deflate in (False, True):
        page = render_space(hostile, deflate=deflate)
        assert page.count("<script") == 2 and page.count("</script>") == 2
        assert "<img" not in page and "window.pwned=1<" not in page
        assert "\u2028" not in DATA.search(page).group(3)
        payload = embedded(page)
        assert payload["spaces"][0]["source"]["logic_file"] == HOSTILE
        assert payload["spaces"][0]["columns"]["record/SolutionNameMin"]["values"][0] == HOSTILE
        title = re.search(r"<title>(.*?)</title>", page, re.S).group(1)
        assert "<" not in title and "&lt;/script&gt;" in title


def test_page_bytes_do_not_depend_on_the_hash_seed(tmp_path):
    requires_generator()
    pages = []
    for seed in ("1", "2"):
        directory = tmp_path / seed
        directory.mkdir()
        page = directory / "space.html"
        result = kintsugi("space", "export", "--logic", FIXTURE, "--output", page, seed=seed)
        assert result.returncode == 0, result.stderr.decode()
        pages.append(page.read_bytes())
    assert pages[0] == pages[1] and pages[0]


def test_several_files_share_one_page_and_each_catalog_once(tmp_path, document):
    requires_generator()
    other = activated(FIXTURES / "gfx950.yaml", tmp_path)
    twin = deepcopy(document)
    payload = page_payload([document, other, twin])
    assert len(payload["spaces"]) == 3 and len(payload["catalogs"]) == 2
    assert [space["catalog"] for space in payload["spaces"]] == [
        document["catalog"]["id"],
        other["catalog"]["id"],
        document["catalog"]["id"],
    ]
    for catalog in payload["catalogs"].values():
        assert type(catalog["rules"]) is int and catalog["rules"] > 500
        assert len(catalog["fields"]) > 700
    page, summary = exported(tmp_path, FIXTURE, FIXTURES / "gfx950.yaml")
    assert [entry["logic_file"] for entry in summary["files"]] == ["gfx942.yaml", "gfx950.yaml"]
    assert embedded(page.decode()) == json.loads(json.dumps(page_payload([document, other])))
    with pytest.raises(SchemaError, match="at least one"):
        render_space([])
    with pytest.raises(SchemaError, match="kintsugi.space/1"):
        render_space({"schema": "kintsugi.graph/2"})


def test_the_exporter_refuses_above_the_cap_and_names_a_scoped_export(document, monkeypatch):
    whole = len(render_space(document).encode())
    monkeypatch.setattr(space_html, "CAP_BYTES", whole - 1)
    with pytest.raises(SchemaError, match=r"above the 0 MB cap.*--no-rows"):
        render_space(document)
    scoped = page_payload(document, rows=False)
    rows = scoped["spaces"][0]["rows"]
    assert rows["omitted"] and rows["state"] == "indeterminate" and rows["count"] == 2
    assert "--no-rows" in rows["cause"] and rows["sizes"] == []
    assert space_html.TARGET_BYTES == 8_000_000 and whole < space_html.TARGET_BYTES
    monkeypatch.undo()
    assert space_html.CAP_BYTES == 20_000_000


def test_scoped_export_leaves_the_row_index_out(capsys, tmp_path):
    requires_generator()
    page = tmp_path / "space.html"
    code, out, _ = cli(
        capsys, "space", "export", "--logic", FIXTURE, "--output", page, "--no-rows", "--json"
    )
    assert code == 0 and decode(out.encode())["rows_embedded"] is False
    rows = embedded(page.read_text(encoding="utf-8"))["spaces"][0]["rows"]
    assert rows["omitted"] is True and rows["count"] == 2
    # The page is told the rows were left out, not that there are none.
    assert rows["sizes"] == [] and rows["slot"] == "" and "--no-rows" in rows["cause"]


def test_space_builds_and_lights_with_no_report_planner_scorer_or_bench(
    capsys, tmp_path, monkeypatch
):
    """Nothing but the generator's loader stands behind a lit kernel."""
    requires_generator()
    from tensilelite.Kintsugi import planner
    from tensilelite.Kintsugi import structure as oracle

    calls = []

    def forbidden(name):
        def call(*args, **kwargs):
            calls.append(name)
            raise AssertionError(f"{name} must not run when a kernel is selected")

        return call

    monkeypatch.setattr(planner, "plan_candidates", forbidden("planner"))
    monkeypatch.setattr(oracle, "plan_structure", forbidden("planner"))
    monkeypatch.setattr(oracle.Incumbent, "evaluate", forbidden("oracle"))
    monkeypatch.setattr(structure, "plan", forbidden("planner"))
    monkeypatch.setattr(structure, "score", forbidden("scorer"))
    monkeypatch.setattr(scoring.OrigamiScorer, "__init__", forbidden("scorer"))
    monkeypatch.setattr(scoring, "scorer", forbidden("scorer"))
    monkeypatch.setattr(bench_runner, "run", forbidden("bench"))
    monkeypatch.chdir(tmp_path)  # no report, plan or receipt anywhere near
    page = tmp_path / "space.html"
    assert cli(capsys, "space", "export", "--logic", FIXTURE, "--output", page)[0] == 0
    for slot in (0, 1):
        code, out, _ = cli(capsys, "space", "light", "--logic", FIXTURE, "--slot", slot, "--json")
        assert code == 0 and len(decode(out.encode())["fields"]) > 400
    assert calls == [] and list(tmp_path.iterdir()) == [page]


def test_existing_graph_commands_are_untouched():
    """``kintsugi.graph/2`` is the parity reference and keeps its commands and options."""
    from ..cli import arguments
    from ..graph import SCHEMA

    assert SCHEMA == "kintsugi.graph/2"
    args = arguments(["visualize", "--report", "r.json", "--output", "g.html"])
    assert args.command == "visualize" and args.report == [Path("r.json")]
    args = arguments(["graph", "--report", "r.json", "--json"])
    assert args.command == "graph"
    args = arguments(["run", "--logic", "l.yaml", "--html", "g.html", "--dry-run"])
    assert args.html == Path("g.html")
    with pytest.raises(ValueError, match="unrecognized arguments: --legacy-graph"):
        arguments(["run", "--logic", "l.yaml", "--legacy-graph"])
    viewer = Path(space_html.__file__).with_name("viewer")
    assert {path.name for path in viewer.iterdir()} == {
        "graph.css",
        "graph.js",
        "space.css",
        "space.js",
    }


def test_installed_launcher_reports_a_missing_generator(tmp_path):
    package = Path(space_html.__file__).resolve().parent
    share = tmp_path / "share" / "hipblaslt"
    shutil.copytree(
        package, share / "kintsugi", ignore=shutil.ignore_patterns("tests", "__pycache__")
    )
    helpers = package.parents[1] / "tensilelite" / "tensilelite"
    for name in (
        "SolutionIdGen.py",
        "Kintsugi/parameters.py",
        "Kintsugi/schema.py",
        "Kintsugi/tunable_parameters.json",
    ):
        target = share / "tensilelite" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(helpers / name, target)
    launcher = tmp_path / "bin" / "hipblaslt-kintsugi"
    launcher.parent.mkdir()
    # As the install configures it, with the path from its directory to the package's.
    text = (package / launcher.name).read_text(encoding="utf-8")
    assert text.count(PLACEHOLDER) == 1
    launcher.write_text(text.replace(PLACEHOLDER, "../share/hipblaslt"), encoding="utf-8")
    assert not (share / "tensilelite" / "Kintsugi" / "space").exists()
    for args in (
        ("space", "catalog", "--arch", "gfx942"),
        ("space", "light", "--logic", "logic.yaml", "--slot", "0"),
        ("space", "export", "--logic", "logic.yaml", "--output", "space.html"),
    ):
        result = subprocess.run(
            [sys.executable, "-ISB", launcher, *args, "--json"], cwd=tmp_path, capture_output=True
        )
        assert result.returncode == 2, result.stderr
        assert "requires the TensileLite generator" in decode(result.stdout)["error"]


@pytest.mark.parametrize(
    "module, arguments",
    [
        ("catalog", ("catalog", "--arch", "gfx942")),
        ("activate", ("light", "--logic", "logic.yaml", "--slot", 0)),
        ("config", ("region", "--config", "config.yaml", "--arch", "gfx942")),
        ("query", ("why", "--logic", "logic.yaml", "--slot", 0, "--set", "DepthU=32")),
        ("parity", ("parity", "--logic", "logic.yaml")),
    ],
)
def test_every_space_command_names_the_generator_it_lacks(capsys, monkeypatch, module, arguments):
    """Without the generator's part of the space a command is a usage error, never a traceback."""
    monkeypatch.setitem(sys.modules, f"tensilelite.Kintsugi.space.{module}", None)
    code, out, err = cli(capsys, "space", *arguments)
    assert (code, out) == (2, "")
    assert err.startswith(
        "hipblaslt-kintsugi: The parameter space requires the TensileLite generator"
    )


def test_unchecked_and_unreadable_rows_reach_the_page(tmp_path):
    requires_generator()
    page, summary = exported(tmp_path, shipped(BYPASS), shipped(RANGE))
    bypass, ranged = summary["files"]
    assert bypass["unchecked"] == 2 and bypass["row_state"] == "accepted"
    assert (ranged["kernels"], ranged["unchecked"], ranged["row_state"]) == (
        10,
        10,
        "indeterminate",
    )
    spaces = embedded(page.decode())["spaces"]
    assert str(BYPASS_SLOT) in spaces[0]["unchecked"]
    assert "IndexOrder" in spaces[1]["rows"]["cause"]
    assert len({space["context"]["id"] for space in spaces}) == 2
    # An unchecked declaration is a witness of nothing, so 55 of the 57 slots are accepted.
    document = activated(shipped(BYPASS), tmp_path)
    section = document["witnesses"][0]
    accepted = reader.support(
        reader.rows(document), [], profile="logic-load", context=section["context"]["id"]
    )
    assert (len(accepted), section["slots"]) == (55, 57)


@pytest.fixture(scope="module")
def grid_page(tmp_path_factory):
    requires_generator()
    return exported(tmp_path_factory.mktemp("grid"), shipped(GRID))


@pytest.mark.resource
@pytest.mark.slow
def test_grid_page_stays_within_the_size_target(grid_page):
    """All 8,192 witnesses and 374,016 rows fit under the 8 MB target and the 20 MB cap."""
    page, summary = grid_page
    assert summary["files"] == [
        {
            "logic_file": GRID.name,
            "logic_sha256": hashlib.sha256(GRID.read_bytes()).hexdigest(),
            "kernels": 8192,
            "unchecked": 0,
            "rows": 374016,
            "row_state": "accepted",
        }
    ]
    assert len(page) == summary["bytes"] < space_html.TARGET_BYTES < space_html.CAP_BYTES
    payload = embedded(page.decode())
    space = payload["spaces"][0]
    assert space["slots"] == 8192 == len(space["ids"]) and space["rows"]["count"] == 374016
    assert "omitted" not in space["rows"] and len(space["rows"]["sizes"]) == 4
    assert len(space["columns"]["record/SolutionNameMin"]["values"]) == 8192


def installed_files():
    """What the benchmarks component installs beside the package, read from CMakeLists.txt."""
    project = Path(space_html.__file__).resolve().parents[2]
    text = (project / "CMakeLists.txt").read_text(encoding="utf-8")
    found = []
    for block in re.findall(r"rocm_install\(\s*FILES([^)]*?)COMPONENT benchmarks", text, re.S):
        files, _, destination = block.partition("DESTINATION")
        target = re.search(r"\$\{CMAKE_INSTALL_DATADIR\}/hipblaslt/([^\"]+)", destination)
        for source in re.findall(r"\$\{CMAKE_CURRENT_SOURCE_DIR\}/([^\"]+)", files):
            if target:
                found.append((project / source, Path(target[1]) / Path(source).name))
    return found


def test_installed_reader_imports_without_the_generator(tmp_path, document):
    """The benchmarks installation holds everything the reader and the page exporter import."""
    package = Path(space_html.__file__).resolve().parent
    share = tmp_path / "share" / "hipblaslt"
    shutil.copytree(
        package, share / "kintsugi", ignore=shutil.ignore_patterns("tests", "__pycache__")
    )
    files = installed_files()
    assert Path("tensilelite/Kintsugi/space/schema.py") in [target for _, target in files]
    for source, target in files:
        (share / target).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, share / target)
    # Of the generator's space package, only the contract and its evidence validator are
    # installed. The catalog and the loader are not.
    installed = sorted(path.name for path in (share / "tensilelite/Kintsugi/space").iterdir())
    assert installed == ["evidence.py", "schema.py"]
    saved = tmp_path / "space.json"
    saved.write_bytes(encode(document))
    # Evidence is always checked, so a record about no stored witness fails the installed reader.
    broken = tmp_path / "broken.json"
    stray = {"kind": "witness", "witness": "0" * 32, "section": 0, "slot": 0}
    record = {"subject": stray, "scope": {}, "kind": "reads", "payload": {}}
    record.update(producer={"name": "test"}, source_digest=None)
    from tensilelite.Kintsugi.space.evidence import record_id

    record["id"] = record_id(record)
    broken.write_bytes(encode(dict(document, evidence=[record])))
    check = (
        "import sys\n"
        f"sys.path.insert(0, {str(share)!r})\n"
        "from kintsugi.space import reader\n"
        "from kintsugi.schema import SchemaError\n"
        "try:\n"
        f"    reader.load(open({str(broken)!r}, 'rb').read())\n"
        "except SchemaError as error:\n"
        "    print('refused:', error)\n"
    )
    refused = subprocess.run(
        [sys.executable, "-ISB", "-c", check], cwd=tmp_path, capture_output=True, text=True
    )
    assert refused.returncode == 0, refused.stderr
    assert refused.stdout.startswith("refused:") and "stored witness" in refused.stdout
    script = (
        "import json, sys\n"
        f"sys.path.insert(0, {str(share)!r})\n"
        "from kintsugi.space import reader\n"
        "from kintsugi import space, space_html\n"
        f"document = reader.load(open({str(saved)!r}, 'rb').read())\n"
        "rows = reader.rows(document)\n"
        "context = document['witnesses'][0]['context']['id']\n"
        "pins = [('solution/DepthU', 'effective', 64)]\n"
        "found = reader.support(rows, pins, profile='logic-load', context=context)\n"
        "page = space_html.render_space(document)\n"
        "loaded = sorted(name for name in sys.modules if name.startswith('tensilelite'))\n"
        "print(json.dumps({'slots': [row['slot'] for row in found],\n"
        "  'fields': len(space.light(document, 0)['fields']), 'page': len(page),\n"
        "  'modules': loaded, 'schema': reader.SCHEMA}))\n"
    )
    result = subprocess.run(
        [sys.executable, "-ISB", "-c", script], cwd=tmp_path, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    summary = json.loads(result.stdout)
    assert summary["slots"] == [0, 1] and summary["schema"] == "kintsugi.space/1"
    assert summary["fields"] == len(reader.light(document, 0)["fields"]) > 400
    assert summary["page"] == len(render_space(document))
    # Of the generator, only the installed helpers and the contract are imported.
    assert set(summary["modules"]) <= {
        "tensilelite",
        "tensilelite.Kintsugi",
        "tensilelite.Kintsugi.parameters",
        "tensilelite.Kintsugi.schema",
        "tensilelite.Kintsugi.space",
        "tensilelite.Kintsugi.space.evidence",
        "tensilelite.Kintsugi.space.schema",
        "tensilelite.SolutionIdGen",
    }
    assert "tensilelite.Kintsugi.space.schema" in summary["modules"]


def test_every_launch_quantity_the_graph_builder_emits_has_a_field(document):
    """The catalog holds the tile grid, occupancy and workspace the builder computes for a row."""
    from .. import graph

    launch = {
        field["name"]: field
        for field in document["catalog"]["fields"]
        if field["namespace"] == "launch"
    }
    builders = {field["builder"] for field in launch.values() if "builder" in field}
    problem = {"m": 4096, "n": 1024, "batch": 1, "k": 16384}
    config = {"MacroTile0": 256, "MacroTile1": 128, "DepthU": 64}
    geometry = graph._geometry(problem, config, {}, 2, 304)
    assert geometry["tile_grid"] == 128 and geometry["grid_occupancy"] == 128 * 2 / 304
    emitted = set(geometry) - {"split"}  # the resolved split is launch/GlobalSplitU
    assert emitted <= builders, sorted(emitted - builders)
    assert graph._workspace(problem, 4, 2) > 0 and "workspace" in builders
    assert builders == emitted | {"workspace"}
    assert "GlobalSplitU" in launch and {"TileGrid", "GridOccupancy", "WorkspaceBytes"} <= set(
        launch
    )


def test_reader_rows_bind_the_capability_facts_of_the_context(document):
    section = document["witnesses"][0]
    rows = reader.rows(document)
    lit = {cell["field"]: cell for cell in reader.light(document, 0)["fields"]}
    facts = {name for name, cell in lit.items() if cell["origin"] == "context"}
    assert len(facts) > 100 and all(name.startswith("target/") for name in facts)
    assert facts == {name for name in rows[0]["effective"] if name.startswith("target/")}
    assumed = {name for name in facts if lit[name].get("assumed")}
    assert {"target/archCaps.HasTDMMulticast", "target/asmCaps.HasWMMA_f4_32x16"} <= assumed
    context = section["context"]["id"]
    held = [("target/asmCaps.HasMFMA", "effective", lit["target/asmCaps.HasMFMA"]["effective"])]
    assert len(reader.support(rows, held, profile="logic-load", context=context)) == 2
    other = [("target/asmCaps.HasMFMA", "effective", not held[0][2])]
    assert reader.support(rows, other, profile="logic-load", context=context) == []


def test_reader_draws_the_selected_occurrence_of_a_duplicated_witness(document):
    """A file may store one witness in two slots. A stroke names the slot it was drawn for."""
    twin = deepcopy(document)
    section = twin["witnesses"][0]
    for name, column in section["columns"].items():
        if not name.startswith("record/"):  # slot 1 becomes a copy of slot 0, bookkeeping aside
            for part in ("e", "r", "o"):
                if isinstance(column.get(part), str):
                    column[part] = column[part][0] * 2
                elif isinstance(column.get(part), list):
                    column[part] = [column[part][0]] * 2
    section["ids"] = [section["ids"][0]] * 2
    rows = reader.rows(reader.load(encode(twin)))
    assert rows[0]["id"] == rows[1]["id"]
    order = ["record/SolutionIndex", "solution/DepthU", "derived/MacroTile0"]
    index = [row["effective"]["record/SolutionIndex"] for row in rows]
    assert index[0] != index[1]
    for slot in (0, 1):
        drawn = reader.strokes(rows, [(rows[slot]["id"], slot)], order)
        assert [stroke["slot"] for stroke in drawn] == [slot, slot]
        assert drawn[0]["from"]["value"] == index[slot]
    assert len(reader.strokes(rows, [rows[0]["id"]], order)) == 4
