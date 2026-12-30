# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Check the zero-shot pages of the wiki against each other and against the code they describe.

The pages link each other by heading, cite the runbook's steps by number and give command
lines. Each of these goes stale silently. The commands the runbook gives after the build are
run here on a fake frozen job.
"""

import functools
import importlib
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
from kintsugi.advisor.zeroshot import coverage, evaluation
from kintsugi.advisor.zeroshot import methodology as methodology_module
from kintsugi.mcp.tools import TOOLS

from . import zeroshot_fakes as fakes
from .advisor_cases import needs_generator
from .reference import generate
from .test_mechanized import HELP, LABEL, _replay, _rows, _trace, _traced_job, _write, methodology
from .test_scripts import SERVER, calls, launch, stand_ins

PACKAGE = Path(__file__).resolve().parents[1]
DOCS = PACKAGE / "docs"
ZERO_SHOT = DOCS / "zero-shot"
INDEX = DOCS / "index.md"
# In step order. The command tests read the pages joined as one runbook.
RUNBOOK = (ZERO_SHOT / "runbook.md", ZERO_SHOT / "runbook-evaluation.md")
# Pages that must exist. A topic too long for one page adds pages beside its own.
PLANNED = {
    "overview",
    "components",
    "problem-types",
    "legality",
    "kernel-space",
    "shape-sampling",
    "scoring",
    "selection",
    "publishing",
    "shares",
    "statistics",
    "design-decisions",
    "evaluation-methodology",
    "mcp-tools",
    "limitations",
    "runbook",
    "case-study-gfx1201",
}
PAGES = sorted(ZERO_SHOT.glob("*.md"))
GUIDES = [*PAGES, INDEX, PACKAGE / "README.md"]
# The page that says how to build the generated reference, and the two pages a reader starts
# from.
REFERENCE_PAGE = DOCS / "api-reference.md"
ENTRY_POINTS = (PACKAGE / "README.md", ZERO_SHOT / "overview.md")
ZERO_SHOT_PACKAGE = "kintsugi.advisor.zeroshot"

CODE = re.compile(r"`[^`]*`")
FENCE = re.compile(r"\s*(`{3,}|~{3,})(.*)")
INLINE = re.compile(r"\]\(([^)\s]+)\)")
LINKED = re.compile(r"\[([^\]]*)\]\(([^)\s]+)\)")
DEFINITION = re.compile(r"^\[([^\]]+)\]: (\S+)$")
LABELLED = re.compile(r"\[([^\]]*)\]\[([^\]]+)\]")
# A section sign with a number, or with two numbers joined by an en dash.
SIGN = "\u00a7"
SECTION = re.compile(r"\u00a7\u00a7?(\d+(?:\.\d+)?)(?:\u2013(\d+(?:\.\d+)?))?")
NUMBERED = re.compile(r"#+ (?:(\d+)\. |(\d+\.\d+) |Step (\d+)\. )")
# The numbers after "step" or "steps", as in "steps 4 and 5", "steps 6 to 11" or "steps 8, 9, 10".
STEPS = re.compile(r"\bsteps? (\d+(?:(?:, | and | to )\d+)*)", re.IGNORECASE)


def prose(path):
    """A document's lines outside code blocks, without inline code."""
    lines, fence = [], None
    for line in path.read_text(encoding="utf-8").splitlines():
        marker = FENCE.match(line)
        if fence is None and marker:
            fence = marker[1]
        elif fence is not None:
            # A block ends at a fence of its own character that is at least as long.
            closes = marker and marker[1][0] == fence[0] and len(marker[1]) >= len(fence)
            if closes and not marker[2].strip():
                fence = None
        else:
            lines.append(line if line.startswith("#") else CODE.sub("", line))
    return lines


def anchor(heading):
    """The anchor GitHub gives a heading line."""
    plain = re.sub(r"[`*]", "", heading.lstrip("#")).strip().lower()
    return re.sub(r"[^\w\- ]", "", plain).replace(" ", "-")


def headings(path):
    """``{anchor: number}`` of a document's headings. The number is None, "3", "3.1" or "step 9"."""
    found = {}
    for line in prose(path):
        if not line.startswith("#"):
            continue
        name, repeat = anchor(line), 0
        while name in found:  # GitHub numbers a repeated heading
            repeat += 1
            name = f"{anchor(line)}-{repeat}"
        numbered = NUMBERED.match(line)
        chapter, section, step = numbered.groups() if numbered else (None, None, None)
        found[name] = chapter or section or (step and f"step {step}")
    return found


def definitions(path):
    return dict(m.groups() for line in prose(path) if (m := DEFINITION.match(line)))


def resolve(guide, target):
    """The (file, anchor) a relative link of ``guide`` points at, or None outside this package."""
    name, _, fragment = target.partition("#")
    path = (guide.parent / name).resolve() if name else guide
    if "://" in target or not path.is_relative_to(PACKAGE):
        return None
    return path, fragment


def links(guide):
    """``(shown, target)`` of every link of a document, inline or by label. The text shown is
    on one line."""
    text = "\n".join(line for line in prose(guide) if not DEFINITION.match(line))
    defined = definitions(guide)
    labelled = [(shown, defined[label]) for shown, label in LABELLED.findall(text)]
    found = [*LINKED.findall(text), *labelled]
    return [(" ".join(shown.split()), target) for shown, target in found]


def cited_steps(text):
    """The step numbers a text names. "steps 6 to 11" names every step from 6 to 11."""
    found = []
    for numbers in STEPS.findall(text):
        for first, last in re.findall(r"(\d+)(?: to (\d+))?", numbers):
            found += range(int(first), int(last or first) + 1)
    return found


def steps():
    """``{number: (page, anchor)}`` of the runbook's steps, in the order the pages give them."""
    found = {}
    for page in RUNBOOK:
        for name, number in headings(page).items():
            if number and number.startswith("step "):
                assert int(number[5:]) not in found, (page.name, number)
                found[int(number[5:])] = (page, name)
    return found


@functools.lru_cache(maxsize=None)
def reference():
    """``{path: text}`` of the pages of the generated reference, as a build writes them. A
    command line that needs the generator is left out where the generator is not installed."""
    return generate.render(skip_unimportable=True)


def sections(page):
    """``(title, mark)`` of every section title of a reStructuredText page, in order. The mark
    is the character of the line under the title."""
    lines = page.splitlines()
    found = []
    for title, under in zip(lines, lines[1:]):
        if title.strip() and under in {mark * len(title) for mark in "=-~"}:
            found.append((title, under[0]))
    return found


def rendered_tools():
    """The tools the reference's page of MCP tools has a section for, in the page's order."""
    titles = sections(reference()["mcp-tools.rst"])
    assert [title for title, mark in titles if mark == "-"] == ["Tools", "Prompts"]
    first, last = titles.index(("Tools", "-")), titles.index(("Prompts", "-"))
    return [title for title, _ in titles[first + 1 : last]]


def links_the_reference(guide):
    """Whether a page links the page that says how to build the generated reference."""
    found = (resolve(guide, target) for _, target in links(guide))
    return any(linked and linked[0] == REFERENCE_PAGE for linked in found)


def test_the_wiki_holds_the_zero_shot_pages_and_the_index_lists_them():
    assert PLANNED <= {page.stem for page in PAGES}
    # Every runbook page is one the command tests read.
    assert sorted(ZERO_SHOT.glob("runbook*.md")) == sorted(RUNBOOK)
    listed = {found[0] for _, target in links(INDEX) if (found := resolve(INDEX, target))}
    assert not sorted(page.name for page in PAGES if page not in listed)


@pytest.mark.parametrize("guide", GUIDES, ids=lambda path: path.name)
def test_links_between_the_documents_resolve(guide):
    text = "\n".join(prose(guide))
    defined = definitions(guide)
    used = {label for _, label in LABELLED.findall(text)}
    assert used == set(defined)
    for target in [*INLINE.findall(text), *defined.values()]:
        found = resolve(guide, target)
        if found is None:
            continue
        path, fragment = found
        assert path.is_file(), target
        assert not fragment or fragment in headings(path), target


def test_the_runbook_numbers_its_steps_in_order():
    found = steps()
    assert list(found) == list(range(len(found)))
    # The steps the command tests start from.
    assert {5, 6, 9, 10} <= set(found)


@pytest.mark.parametrize("guide", PAGES, ids=lambda path: path.name)
def test_section_references_name_existing_sections(guide):
    """A link whose text cites steps of the runbook lands on the heading of the first of
    them, and the page of that heading holds every step the text cites. A link whose text
    cites a section by number points at that section. A section sign in the text is a section
    of the same page, and a step the runbook names in its own text is one of its steps."""
    numbered = steps()
    for shown, target in links(guide):
        found = resolve(guide, target)
        cited = cited_steps(shown)
        if cited:
            page, heading = numbered.get(cited[0], (None, None))
            assert found == (page, heading), (shown, target)
            assert all(numbered.get(number, (None,))[0] == page for number in cited), shown
        if found is None:
            assert SIGN not in shown, shown
            continue
        path, fragment = found
        section = re.search(rf"{SIGN}{SIGN}?(\d[\d.]*)", shown)
        if section:
            assert headings(path)[fragment] == section[1].rstrip("."), shown
    text = "\n".join(line for line in prose(guide) if not DEFINITION.match(line))
    own = set(headings(guide).values())
    for first, last in SECTION.findall(LABELLED.sub("", LINKED.sub("", text))):
        assert first in own and (not last or last in own), f"section {first} in {guide.name}"
    if guide in RUNBOOK:
        assert set(cited_steps(text)) <= set(numbered), guide.name


def test_the_reference_lists_every_tool_and_module_and_the_pages_name_them():
    """The generated reference a reader builds lists the server's tools and the modules of
    the zero-shot package, each exactly once and nothing else, and both entry points link the
    page that says how to build it. The pages link each module of the zero-shot package and
    name no tool the server lacks."""
    tools = [tool["name"] for tool in TOOLS]
    assert len(set(tools)) == len(tools)
    assert [tool["name"] for tool in generate.mcp_tools()] == tools
    assert rendered_tools() == tools
    package = (PACKAGE / "advisor" / "zeroshot").glob("*.py")
    modules = {path for path in package if path.name != "__init__.py"}
    names = sorted(f"{ZERO_SHOT_PACKAGE}.{path.stem}" for path in modules)
    assert names
    below = f"{ZERO_SHOT_PACKAGE}."
    documented = [name for name in generate.modules()["kintsugi"] if name.startswith(below)]
    assert sorted(documented) == names
    # The page of the Python API names each module in the summary of its package and in its
    # list of module pages, and a build writes one page for each module.
    pages = reference()
    row = re.escape(below) + r"\w+"
    assert sorted(re.findall(rf"^   ({row})$", pages["python-api.rst"], re.MULTILINE)) == names
    assert sorted(re.findall(rf"^   api/({row})$", pages["python-api.rst"], re.MULTILINE)) == names
    written = sorted(name for name in pages if re.fullmatch(rf"api/{row}\.rst", name))
    assert written == sorted(f"api/{name}.rst" for name in names)
    for name in names:
        assert pages[f"api/{name}.rst"].count(f".. automodule:: {name}\n") == 1, name
    # The page the entry points link names Sphinx and the directory of the reference's project.
    explained = REFERENCE_PAGE.read_text(encoding="utf-8")
    project = generate.REFERENCE.relative_to(PACKAGE.parents[3]).as_posix()
    assert "sphinx" in explained and project in explained
    for entry_point in ENTRY_POINTS:
        assert links_the_reference(entry_point), entry_point.name
    linked = set()
    for page in PAGES:
        linked |= {found[0] for _, target in links(page) if (found := resolve(page, target))}
    assert not sorted(path.name for path in modules - linked)
    for page in PAGES:
        named = set(re.findall(r"\bkintsugi_[a-z_]+\b", page.read_text(encoding="utf-8")))
        assert named <= set(tools), (page.name, sorted(named - set(tools)))


# --- the runbook's commands -------------------------------------------------------------------

COMMAND = re.compile(r"python3 (?:-P )?-m (kintsugi[\w.]*)((?:\\\n|[^`\n])*)")
SCRIPT = re.compile(r"kintsugi/scripts/([\w.-]+)((?:\\\n|[^`\n])*)")
# The two scripts the runbook runs. The client starts the server wrapper.
WRAPPER, CLIENT = "mcp-server.sh", "mcp_client.py"
OPTION = re.compile(r"(?<![\w-])--[a-z][a-z0-9-]*")
MAINS = {"kintsugi.mcp": "kintsugi.mcp.server"}
# Options of the ROCm compiler and of the bench, which the runbook names.
EXTERNAL = {"--offload-arch", "--help"}
# Tools that plan or check the evaluation. The runbook runs their command-line forms after the
# session, because a plan is published once and a job cannot be looked up once its server has
# exited.
AFTER_SESSION = {
    "kintsugi_evaluation_sizes",
    "kintsugi_evaluation_plan",
    "kintsugi_record_evaluation",
    "kintsugi_acceptance_check",
}


def runbook(start=None):
    """The runbook's text, its pages joined in order, from the heading ``start`` on."""
    text = "\n".join(page.read_text(encoding="utf-8") for page in RUNBOOK)
    return text if start is None else text[text.index(f"\n## {start}") :]


def commands(start=None):
    """``(module, arguments)`` of every Kintsugi command line in the runbook, in order."""
    found = COMMAND.finditer(runbook(start))
    return [(m[1], m[2].replace("\\\n", " ").strip()) for m in found]


def entry(module):
    return importlib.import_module(MAINS.get(module, module)).main


def usage(module, arguments, capsys):
    """The ``--help`` text of the command, and of the subcommand, a runbook line runs."""
    first = arguments.split()[0]
    text = ""
    for prefix in ([], [first]):
        with pytest.raises(SystemExit):
            entry(module)([*prefix, "--help"])
        text += capsys.readouterr().out
        if not re.search(rf"\{{[\w,]*\b{re.escape(first)}\b[\w,]*\}}", text):
            break  # not a subcommand
    return text


def client_options():
    """The options the client's own ``--help`` lists."""
    command = [sys.executable, str(PACKAGE / "scripts" / CLIENT), "--help"]
    process = subprocess.run(command, capture_output=True, text=True, timeout=120)
    assert process.returncode == 0, process.stderr
    listed = process.stdout[process.stdout.index("\noptions:\n") :]
    return set(re.findall(r"^  (?:-\w, )?(--[a-z][a-z0-9-]*)", listed, re.MULTILINE))


def _launched(tmp_path, given):
    """The wrapper run with ``given``, with stand-ins for the programs it starts."""
    work = tmp_path / f"wrapper-{len(list(tmp_path.iterdir()))}"
    work.mkdir()
    directory, log = stand_ins(work)
    process = launch(work, directory, *given)
    assert process.returncode == 0, process.stderr
    return process, log


def wrapper_options(tmp_path):
    """The options the wrapper's own ``--help`` gives in its usage line. Nothing is started."""
    process, log = _launched(tmp_path, ["--help"])
    assert not log.exists() or not calls(log, "python3")
    (line,) = re.findall(rf"^Usage: {re.escape(WRAPPER)} (.*)$", process.stdout.decode(), re.M)
    return set(OPTION.findall(line))


def wrapped(tmp_path, arguments):
    """``(own, forwarded)`` of a wrapper command line of the runbook, run with stand-ins for
    the programs it starts. ``own`` is the options the wrapper took itself, each with its
    value. ``forwarded`` is the options the server it started received, which are the rest of
    the line, unchanged."""
    given = shlex.split(arguments)
    _, log = _launched(tmp_path, given)
    (server,) = calls(log, "python3")
    argv = server["argv"][server["argv"].index("-m") :]
    assert argv[: len(SERVER)] == SERVER, argv
    forwarded = argv[len(SERVER) :]
    assert forwarded and given[-len(forwarded) :] == forwarded, (given, forwarded)
    own = [word for item in given[: -len(forwarded)] for word in item.split("=", 1)]
    # Each option the wrapper took is followed by its value, which is not an option.
    assert own and len(own) % 2 == 0 and not any(v.startswith("-") for v in own[1::2]), own
    assert all(OPTION.fullmatch(name) for name in own[0::2]), own
    assert OPTION.fullmatch(forwarded[0]), forwarded  # no stray value reaches the server
    return set(own[0::2]), set(OPTION.findall(" ".join(forwarded)))


def test_the_runbook_uses_only_options_its_commands_define(capsys, tmp_path):
    found = commands()
    assert {module.rpartition(".")[2] for module, _ in found} >= {
        "mcp",
        "coverage",
        "driver",
        "attest",
        "freeze",
        "challenge",
        "evaluation",
        "acceptance",
    }
    defined, by_module = set(), {}
    for module, arguments in found:
        options = set(OPTION.findall(usage(module, arguments, capsys)))
        assert set(OPTION.findall(arguments)) <= options, (module, arguments)
        defined |= options
        by_module.setdefault(module, set()).update(options)
    # A script adds the options its own --help gives, and nothing else. Each wrapper line
    # is also run. The wrapper takes only options of its usage line, and the server it
    # starts receives the rest, all of them options of the server.
    server, client = by_module["kintsugi.mcp"], client_options()
    advertised = wrapper_options(tmp_path)
    assert advertised == {"--trace", "--hide-device"}
    assert client == {
        "--help",
        "--out",
        "--request",
        "--request-file",
        "--parse-only",
        "--poll",
        "--then",
    }
    given = {}
    for script, arguments in SCRIPT.findall(runbook()):
        own, _, command = arguments.replace("\\\n", " ").partition(" -- ")
        if script == CLIENT:
            assert set(OPTION.findall(own)) <= client, arguments
            given.setdefault(CLIENT, set()).update(OPTION.findall(own))
            if not command:
                continue  # the script is only named
            started = SCRIPT.fullmatch(command.strip())
            assert started, arguments
            script, own = started[1], started[2]
        assert script == WRAPPER, arguments
        taken, forwarded = wrapped(tmp_path, own)
        assert taken <= advertised and forwarded and forwarded <= server, arguments
        assert not advertised & server
        given.setdefault(WRAPPER, set()).update(taken)
    assert set(given) == {WRAPPER, CLIENT} and all(given.values()), given
    # Every script the runbook names anywhere is one of those, and is a file.
    named = set(re.findall(r"kintsugi/scripts/([\w.-]+)", runbook()))
    assert named == set(given), named
    assert all((PACKAGE / "scripts" / name).is_file() for name in named)
    assert given[WRAPPER] == advertised  # the runbook shows each option the wrapper has
    defined |= client | advertised
    assert set(OPTION.findall(runbook())) <= defined | EXTERNAL


def test_the_session_ends_at_the_freeze_check():
    """The stdio exchange builds, gates and checks the freeze, and plans nothing."""
    (exchange,) = re.findall(r"```jsonc\n(.*?)\n```", runbook(), re.DOTALL)
    called = re.findall(r'"name":"(kintsugi_[a-z_]+)"', exchange)
    assert set(called) <= {tool["name"] for tool in TOOLS}
    assert "kintsugi_build_library" in called and called[-1] == "kintsugi_freeze_check"
    # Everything from the heading of step 5 to the heading of step 6, across the pages.
    step = runbook("Step 5.")
    session = step[: step.index("\n## Step 6.")]
    assert exchange in session
    assert not AFTER_SESSION & set(re.findall(r"kintsugi_[a-z_]+", session))


def test_the_runbook_states_the_limits_of_a_results_directory():
    text = " ".join(runbook("Step 10.").split())
    assert f"at most {evaluation.MAX_RESULT_FILES} files" in text
    assert f"{evaluation.MAX_RESULT_BYTES >> 20} MiB in total" in text


def _finished_job(tmp_path, monkeypatch, bench_help):
    """``(out, values, bar)`` for the runbook's later commands. ``out`` is a fake frozen job
    whose server has exited, ``values`` holds the value of each placeholder the commands use,
    and ``bar`` is the acceptance criteria the runbook shows. ``bench_help`` is the capture
    ``bench-help.txt`` holds."""
    monkeypatch.setattr(evaluation, "scorer_identity", lambda: fakes.SCORER_MODULE)
    monkeypatch.setattr(evaluation, "predict", _replay())
    # Kintsugi has no replay of the baseline's dispatch, as step 11 says. With the fake one
    # the record can reach ``checks_passed``.
    monkeypatch.setattr(evaluation, "predict_baseline", fakes.baseline_replay)
    with fakes.session(tmp_path):  # the server's session ends before any step below runs
        _, _, out = _traced_job(tmp_path, monkeypatch, labels=(LABEL,))
    # The fake gate lacks the fields the coverage command prints besides the verdict.
    gate, printed_only = coverage.report, {"candidates": 0, "notes": [], "incomplete": []}
    monkeypatch.setattr(
        coverage, "report", lambda *args, **kw: {**printed_only, **gate(*args, **kw)}
    )
    dataset = tmp_path / "denied" / "suite.csv"
    dataset.parent.mkdir()
    dataset.write_text("m,n,k\n1,2,3\n")
    (bar,) = re.findall(r"```json\n(.*?)\n```", runbook(), re.DOTALL)
    files = {
        "methodology.json": json.dumps(methodology()),
        "criteria.json": bar,
        "bench-help.txt": bench_help,
    }
    for name, content in files.items():
        (tmp_path / name).write_text(content)
    values = {name: str(tmp_path / name) for name in (*files, "report.json")}
    values.update(
        {
            "<out_dir>": str(out),
            "ARCH": fakes.load(out / "zero-shot-job.json")["arch"],
            "TRACE": _trace(out, label=LABEL),
            "<server cwd>": str(tmp_path),
            "<dataset>": str(dataset),
        }
    )
    return out, values, bar


def _filled(written, values):
    """A runbook command line with its placeholders replaced."""
    for placeholder, value in values.items():
        written = written.replace(placeholder, value)
    assert not re.search(r"<[^>]*>", written), written
    return written


def _named(module, written):
    return " ".join([module.rpartition(".")[2], *re.findall(r"^[a-z]+\b", written)])


# The conditions a default without its condition values cannot state (the run-time
# conditions of docs/evaluation-settings.md).
UNSTATED = {
    "alpha_host_scalar",
    "padded_leading_dimensions",
    "padded_batch_strides",
    "workspace",
    "bias",
}


@needs_generator  # the default names the bench's types from TensileLite's table
def test_the_runbook_plans_with_the_default_methodology_as_written(tmp_path, monkeypatch, capsys):
    """Step 9 exactly as the runbook gives it, with no option added. The plan is made with
    the default methodology, for hipblaslt-bench, checked against a capture of its help."""
    from .test_methodology import BENCH_HELP  # the capture of hipblaslt-bench --help

    out, values, bar = _finished_job(tmp_path, monkeypatch, BENCH_HELP)
    step = commands("Step 9.")[:3]
    assert [_named(*command) for command in step] == [
        "evaluation methodology",
        "challenge",
        "evaluation plan",
    ]
    printed = {}
    for module, written in step:
        assert "--methodology" not in written and "--overrides" not in written, written
        assert entry(module)(shlex.split(_filled(written, values))) == 0, capsys.readouterr()
        printed[_named(module, written)] = capsys.readouterr().out
    shown = json.loads(printed["evaluation methodology"])
    assert shown["source"] == "built-in default" and shown["overridden"] == []
    plan = fakes.load(out / "evaluation/plan.json")
    record = plan["methodology"]
    assert record["source"] == "built-in default" and record["overridden"] == []
    assert record["document"] == methodology_module.default() == shown["document"]
    assert plan["flags_validated"] is True
    assert plan["dataset"]["withheld_from_build"] == "proven" and plan["acceptance_criteria"][
        "document"
    ] == json.loads(bar)
    # The default states every run-time condition of the job, as the step says, so the plan
    # is an acceptance plan and the command prints no reason. The host alpha and the paddings
    # hold the values the default records a source for. The base cases time them, so each
    # condition is excluded with its value.
    assert plan["label"] == "acceptance" and plan["diagnostic_reasons"] == []
    kept = {
        "alpha_host_scalar": {"alpha": 1},
        "padded_leading_dimensions": {"padding": 0},
        "padded_batch_strides": {"padding": 0},
    }
    stated = record["document"]["conditions"]
    for name, parameters in kept.items():
        assert stated[name]["parameters"] == parameters and stated[name]["status"] == "documented"
        assert "product dashboard" in stated[name]["source"], name
    # the workspace is the bench's default, which the dashboard's records do not hold
    assert stated["workspace"]["parameters"] == {"workspace_bytes": 128 << 20}
    assert stated["workspace"]["status"] == "inferred"
    assert "bench's own default" in stated["workspace"]["source"]
    libraries = plan["conditions"]["libraries"]
    assert libraries
    for library in libraries:
        left = {}
        for row in library["conditions"]:
            # no condition a library admits is left without a case or a reason
            timed = (
                row["status"] == "planned" and row["cases"] >= 1 and "not_timed_because" not in row
            )
            assert timed or (row["status"] == "excluded" and row["reason"]), row
            if row["condition"] in kept:
                left[row["condition"]] = (row["status"], row["evidence"])
        # in every library, each of the three is excluded with its value
        assert left == {
            name: ("excluded", {"parameters": parameters}) for name, parameters in kept.items()
        }, library["layout"]
    assert not [entry for entry in plan["steps"]["timing"] if entry.get("condition") in kept]
    lines = printed["evaluation plan"].splitlines()
    assert lines[0] == f"acceptance plan: {len(plan['steps']['timing'])} timing commands"
    assert lines[1] == "methodology: built-in default"
    assert lines[2:-1] == []
    assert re.fullmatch(r"plan_sha256 [0-9a-f]{64}", lines[-1])
    # Without those values (the step's --overrides option) the plan is diagnostic, and the
    # command prints each reason.
    (tmp_path / "removed").mkdir()
    out, values, bar = _finished_job(tmp_path / "removed", monkeypatch, BENCH_HELP)
    removed = {name: {"parameters": None} for name in kept if name != "alpha_host_scalar"}
    overrides = tmp_path / "removed" / "overrides.json"
    overrides.write_text(json.dumps({"conditions": {"alpha_host_scalar": None, **removed}}))
    for module, written in step:
        arguments = _filled(written, values)
        if _named(module, written) != "challenge":
            arguments += f" --overrides {overrides}"
        assert entry(module)(shlex.split(arguments)) == 0, capsys.readouterr()
        printed[_named(module, written)] = capsys.readouterr().out
    plan = fakes.load(out / "evaluation/plan.json")
    assert plan["methodology"]["source"] == "built-in default with overrides"
    reasons = plan["diagnostic_reasons"]
    assert plan["label"] == "diagnostic" and reasons
    assert all(reason.startswith("methodology: ") for reason in reasons), reasons
    named = {reason.split(": ")[1] for reason in reasons}
    always = {"alpha_host_scalar", "padded_leading_dimensions", "padded_batch_strides"}
    assert always <= named <= UNSTATED, reasons
    lines = printed["evaluation plan"].splitlines()
    assert lines[0] == f"diagnostic plan: {len(plan['steps']['timing'])} timing commands"
    assert lines[1] == "methodology: built-in default with overrides"
    assert lines[2:-1] == [f"diagnostic: {reason}" for reason in reasons]
    assert re.fullmatch(r"plan_sha256 [0-9a-f]{64}", lines[-1])


@pytest.mark.generator  # the catalog and the parity replay read the generator's data types
def test_the_runbook_finishes_as_written(tmp_path, monkeypatch, capsys):
    """Every command of steps 6 to 11 as the runbook gives it, after the server has exited.
    They are the offline gate, the trace review, the freeze check, one plan with the criteria
    the runbook shows and a dataset the session was denied, the record and the acceptance
    check. The plan command also gets the methodology of the fake bench, and the results of
    step 10 are rows the test makes."""
    out, values, bar = _finished_job(tmp_path, monkeypatch, HELP)
    ran = []
    for module, written in commands("Step 6."):
        name = _named(module, written)
        if name in ("evaluation record", "acceptance"):
            assert "--plan-sha256 <plan_sha256>" in written, written
        if name == "acceptance":
            assert "--result-set-sha256 <result_set_sha256>" in written, written
        if "<results dir>" in written and "<results dir>" not in values:
            # Step 10, the GPU run, gives one result row per planned step, as arrays in three files.
            values["<results dir>"] = _write(out, _rows(out, values["<plan_sha256>"]), files=3)
        arguments = _filled(written, values)
        if name == "evaluation plan":
            # The runbook plans with the default methodology, which is for hipblaslt-bench
            # (test_the_runbook_plans_with_the_default_methodology_as_written). The fake job
            # has a fake bench, so its methodology replaces the default, as step 9 says.
            arguments += f" --methodology {values['methodology.json']}"
            planned = (module, arguments)
        assert not re.search(r"<[^>]*>", arguments), arguments
        status = entry(module)(shlex.split(arguments))
        printed = capsys.readouterr()
        assert status == 0, (module, arguments, printed)
        if name == "coverage":  # a gate of the job, not a probe of the architecture
            assert "--job" in written and fakes.load(values["report.json"])["kind"] == "gate"
        if name == "evaluation plan":
            values["<plan_sha256>"] = re.search(r"^plan_sha256 ([0-9a-f]{64})$", printed.out, re.M)[
                1
            ]
            # The plan is published once, so the same command again, before any result, is refused.
            assert entry(module)(shlex.split(arguments)) == 1
            assert "a plan exists for this freeze" in capsys.readouterr().err
        if name == "evaluation record":
            values["<result_set_sha256>"] = re.search(
                r"result_set_sha256 ([0-9a-f]{64})$", printed.out, re.M
            )[1]
            # With results recorded, the plan command is refused for that reason.
            assert entry(planned[0])(shlex.split(planned[1])) == 1
            assert "results exist" in capsys.readouterr().err
        ran.append(name)
    assert ran == [
        "coverage",
        "attest",
        "freeze verify",
        "evaluation methodology",
        "challenge",
        "evaluation plan",
        "evaluation record",
        "acceptance",
    ]
    plan = fakes.load(out / "evaluation/plan.json")
    assert plan["label"] == "acceptance" and plan["flags_validated"] is True
    assert plan["dataset"]["withheld_from_build"] == "proven" and plan["acceptance_criteria"][
        "document"
    ] == json.loads(bar)
    results = fakes.load(out / "evaluation/results.json")
    assert results["status"] == "checks_passed" and results["speedup"]["passes"] is True
