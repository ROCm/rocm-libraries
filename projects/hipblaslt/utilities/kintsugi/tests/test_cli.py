# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import argparse
import importlib
import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from .. import bench_runner, structure
from ..cli import _report_summary, arguments, main
from ..logic_patch import LogicText, parse, unified_diff
from ..mcp.server import arguments as server_arguments
from ..queue import prioritize
from ..schema import SchemaError, decode, encode, report_digest, sha256
from ..scoring import OrigamiScorer
from . import cases
from .cases import DIRECTIONAL, LOGIC, candidates, edit, predictions
from .test_structure import answer


def run(*arguments):
    return main(list(map(str, arguments)))


def save(path, data):
    path.write_bytes(encode(data))
    return path


def queued(tmp_path, *edits):
    plan = candidates(*edits)
    report = prioritize(plan, predictions(plan))
    report["report_sha256"] = report_digest(report)
    return save(tmp_path / "queue.json", report)


@pytest.fixture
def logic(tmp_path, monkeypatch):
    path = tmp_path / "logic.yaml"
    path.write_bytes(LOGIC)
    plan = candidates(edit(0), edit(1), edit(2, legal=False))

    def plan_candidates(filename, *, compute_units, targets):
        assert filename == path
        print("planner diagnostics")
        return dict(plan, compute_units=compute_units)

    module = SimpleNamespace(plan_candidates=plan_candidates)
    monkeypatch.setitem(sys.modules, "tensilelite.Kintsugi", module)
    monkeypatch.setattr(OrigamiScorer, "predict", lambda self, plan: predictions(plan))
    return path


PACKAGE = Path(__file__).parents[1]
# The pages that show command lines of hipblaslt-kintsugi.
GUIDES = [PACKAGE / "README.md"] + [
    PACKAGE / "docs" / f"{name}.md"
    for name in (
        "overview",
        "getting-started",
        "runtime-edits",
        "structural-edits",
        "parameter-space",
        "optimization-graph",
        "mcp-server",
        "evaluation-settings",
        "testing",
    )
]
# Each command of hipblaslt-kintsugi with its options, -h and --help left out. A parser that
# gains or loses an option must change its line here.
COMMANDS = {
    "candidates": "--compute-units --json --logic --output --target",
    "structure": "--backend --compute-units --json --logic --no-forecast --output --scorer",
    "patch": "--diff --in-place --json --keep-uid --logic --output --set --solution",
    "predict": "--backend --candidates --json --output --scorer",
    "prioritize": "--candidates --edit --include-additions --json --limit --output --predictions",
    "benchmark": (
        "--bench --bench-args --devices --dry-run --fixture --json --launch-retries --limit "
        "--max-spread-pct --max-workers --noise-floor-pct --output --receipts --repeats --report "
        "--retry-errors --retry-interrupted --timeout --workspace"
    ),
    "export": "--json --output --overlay --report",
    "graph": (
        "--backend --json --logic --no-structure --output --report --scorer --structure --title"
    ),
    "visualize": (
        "--backend --graph-json --logic --no-structure --output --report --scorer --structure "
        "--title"
    ),
    "run": (
        "--backend --bench --bench-args --compute-units --devices --dry-run --edit --fixture "
        "--graph-json --html --include-additions --json --launch-retries --limit --logic "
        "--max-spread-pct --max-workers --no-structure --noise-floor-pct --output --overlay "
        "--receipts --repeats --retry-errors --retry-interrupted --scorer --target --timeout "
        "--workspace"
    ),
    "space": "",
    "space catalog": "--arch --json --output",
    "space light": (
        "--arch --config --group --json --logic --output --permutation --problem --row --slot"
    ),
    "space region": "--arch --config --group --json --output --problem",
    "space export": (
        "--arch --compare --config --group --json --logic --no-rows --origami --output "
        "--permutation --problem --query --reads --receipt --report --score-origami --slot "
        "--space-json --structure"
    ),
    "space evidence": (
        "--compare --json --logic --origami --output --query --reads --receipt --report "
        "--score-origami --structure"
    ),
    "space moves": "--complete --field --json --logic --output --parity-report --slot",
    "space slice": "--fields --json --logic --output --parity-report --set --slot --values",
    "space why": "--json --logic --output --parity-report --set --slot",
    "space parity": "--budget --json --kernels --logic --output --per-stratum --per-type --seed",
    "mcp": (
        "--bench --coverage-cache --cpu-budget --evaluation-methodology --evaluation-overrides "
        "--evaluation-root --logic-root --no-existing-logic --no-require-masks --require-masks "
        "--required-settings --wait --work-dir"
    ),
}
RECORDED = {tuple(name.split()): set(options.split()) for name, options in COMMANDS.items()}
HELP = {"-h", "--help"}
# The recorded commands as the checker of the pages takes them, each with its help options.
KNOWN = {(): HELP, **{command: options | HELP for command, options in RECORDED.items()}}
OPTION = re.compile(r"--[a-z][a-z0-9_-]*")
COLOR = re.compile(r"\x1b\[[0-9;]*m")
FENCE = re.compile(r"\s*(`{3,}|~{3,})(.*)")
# The argument list of a program in the configuration of an MCP client.
ARGUMENTS = re.compile(r'"args":\s*(\[[^\]]*\])')
# A group of subcommands as --help prints it.
SUBCOMMANDS = re.compile(r"\{([^}]*)\}\s+\.\.\.")
SEPARATORS = {"&&", "||", "|", ";"}


class _Built(Exception):
    """Carries a parser out of the function that builds it."""


def _parser(build):
    """The parser ``build`` makes, taken at the moment it starts to parse."""

    def stop(parser, *args, **kwargs):
        raise _Built(parser)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(argparse.ArgumentParser, "parse_args", stop)
        with pytest.raises(_Built) as built:
            build([])
    return built.value.args[0]


def _described(parser, words=()):
    """``{(command words, option): help text}`` of a parser and of its subcommands."""
    found = {}
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for name, command in action.choices.items():
                found.update(_described(command, (*words, name)))
        for name in action.option_strings:
            found[words, name] = action.help
    return found


@pytest.fixture(scope="module")
def described():
    """``{(command words, option): help text}`` of every command, read from the parsers."""
    found = _described(_parser(arguments))
    # The launcher hands the mcp command and its options to the server, whose parser has them.
    found.update(_described(_parser(server_arguments), ("mcp",)))
    return found


def _defined(described):
    """``{command words: options}`` of what ``described`` holds."""
    found = {}
    for words, name in described:
        found.setdefault(words, set()).add(name)
    return found


def _introduced(text):
    """The options that ``--help`` output introduces, each at the start of an indented line."""
    found = set()
    for line in re.findall(r"^  (-\S.*)$", COLOR.sub("", text), re.MULTILINE):
        found.update(name.split()[0] for name in re.split(r"\s{2,}", line)[0].split(", "))
    return found


def test_each_command_defines_the_recorded_options(described):
    defined = _defined(described)
    assert defined[()] == HELP and all(HELP <= names for names in defined.values())
    assert {command: names - HELP for command, names in defined.items() if command} == RECORDED


def test_help_introduces_the_options_each_command_defines(described, capsys, monkeypatch):
    defined = _defined(described)
    every = set().union(*defined.values())
    monkeypatch.setenv("COLUMNS", "100")  # the width argparse wraps the help text to
    printed = {}
    for command in defined:
        with pytest.raises(SystemExit) as done:
            run(*command, "--help")
        assert done.value.code == 0, command
        printed[command] = capsys.readouterr().out
    assert "hipblaslt-kintsugi" in printed[()]
    for command, text in printed.items():
        # The help of the command above it lists the command.
        assert not command or re.search(rf"\b{command[-1]}\b", printed[command[:-1]]), command
        assert _introduced(text) == defined[command], command
        # A help text names no option that no command defines. argparse breaks a line after
        # a hyphen, also inside the name of an option.
        assert set(OPTION.findall(re.sub(r"-\n\s+", "-", text))) <= every, command


def test_the_reference_lists_each_command_with_its_options(described):
    """The generated reference is the list of options that the pages leave out."""
    from .reference import generate

    lines = generate.command_lines(["kintsugi"], skip_unimportable=True)
    lines = [line["commands"] for line in lines if "commands" in line]
    programs = {commands[0]["name"] for commands in lines}
    listed = {}
    for commands in lines:
        for place, command in enumerate(commands):
            program, *words = command["name"].split()
            # Another program, or a command that the reference lists as a program of its own.
            if program != "hipblaslt-kintsugi" or (place and command["name"] in programs):
                continue
            assert tuple(words) not in listed, command["name"]
            flags = {flag for argument in command["arguments"] for flag in argument["flags"]}
            listed[tuple(words)] = flags - HELP
    defined = _defined(described)
    assert listed == {command: names - HELP for command, names in defined.items()}


def _code(page):
    """The code of a page as ``(lines, spans)``. The lines are those of its fenced blocks,
    with each continued line joined to the line it continues. The spans are its inline code
    spans."""
    blocks, prose, fence = [], [], None
    for line in page.splitlines():
        marker = FENCE.match(line)
        if fence is None and marker:
            fence = marker[1]
            blocks.append([])
        elif fence is None:
            prose.append(line)
        elif marker and marker[1].startswith(fence) and not marker[2].strip():
            fence = None
        else:
            blocks[-1].append(line)
    lines = [
        line
        for block in blocks
        for line in "\n".join(block).replace("\\\n", " ").splitlines()
    ]
    return lines, re.findall(r"`([^`\n]+)`", "\n".join(prose))


def _simple(code):
    """The simple commands of a line of code, each as its words.

    A JSON ``"args"`` array is one command. It gives the words after the program, which is
    Python when the array runs a module."""
    array = ARGUMENTS.search(code)
    if array:
        words = json.loads(array[1])
        return [["python3" if "-m" in words else "hipblaslt-kintsugi", *words]]
    found = [[]]
    for word in re.sub(r"(^|\s)#.*", "", code).split():
        if word in SEPARATORS:
            found.append([])
        else:
            found[-1].append(word)
    return [words for words in found if words]


def _launched(words):
    """``(module, words after it)`` of the Kintsugi module a simple command runs, or None for
    another program. The launcher runs the module ``kintsugi``."""
    for place, word in enumerate(words):
        if word == "hipblaslt-kintsugi":
            return "kintsugi", words[place + 1 :]
        if word == "python3":
            rest = words[place + 1 :]
            while rest[:1] == ["-P"]:
                rest = rest[1:]
            if rest[:1] == ["-m"] and rest[1:2] and rest[1].split(".")[0] == "kintsugi":
                return rest[1], rest[2:]
            return None
    return None


def _named(words, commands):
    """``(command, words after it)`` of the longest command that ``words`` start with.
    ``COMMAND`` stands for any command at its place."""
    for size in (2, 1):
        name = tuple(words[:size])
        if len(name) == size and (
            name in commands or (name[-1] == "COMMAND" and name[:-1] in commands)
        ):
            return name, words[size:]
    return (), words


def _options(words):
    return {found[0] for word in words if (found := OPTION.match(word))}


def _example(words, commands, inline):
    """``(kind, name, options)`` of one simple command of a page.

    ``command`` is a command of hipblaslt-kintsugi, named by its words. ``module`` is another
    module of Kintsugi, named with the words after it. ``runner`` is the test runner.
    ``options`` are options named on their own, and ``other`` is anything else. Only an
    inline span names a command without its launcher."""
    launched = _launched(words)
    if launched is None:
        if inline and OPTION.match(words[0]):
            return "options", None, _options(words)
        if words[0].endswith("run-tests.sh"):
            return "runner", None, _options(words)
        name, rest = _named(words, commands) if inline else ((), words)
        if name and (not rest or rest[0].startswith("-")):
            return "command", name, _options(rest)
        return "other", None, _options(words)
    module, rest = launched
    if module == "kintsugi" and rest[:1] == ["mcp"]:
        module, rest = "kintsugi.mcp", rest[1:]
    if module == "kintsugi":
        name, rest = _named(rest, commands)
    elif module == "kintsugi.mcp":
        name = ("mcp",)
    else:
        return "module", (module, *rest), _options(rest)
    if rest and not rest[0].startswith("-"):
        name = (*name, rest[0])  # neither a command nor an option
    return "command", name, _options(rest)


def _examples(page, commands):
    """``(code, kind, name, options)`` of every simple command in the code of a page."""
    lines, spans = _code(page)
    return [
        (code, *_example(words, commands, inline))
        for inline, codes in ((False, lines), (True, spans))
        for code in codes
        for words in _simple(code)
    ]


def _meant(name, commands):
    """The commands a name stands for. ``COMMAND`` stands for every command at its place, and
    any other name for itself."""
    if name and name[-1] == "COMMAND":
        return [
            command
            for command in commands
            if len(command) == len(name) and command[:-1] == name[:-1]
        ]
    return [name]


def _problems(page, commands, others=frozenset(), taken=None):
    """What a page shows that does not exist, one line each.

    ``others`` are the options of other programs that the page may name, which are also the
    options of a test runner line. ``taken`` gives the options that another module of
    Kintsugi takes for the words after it."""
    every = set().union(*commands.values()) | others
    found = []
    for code, kind, name, options in _examples(page, commands):
        if kind == "command":
            meant = _meant(name, commands)
            if not meant or not all(command in commands for command in meant):
                found.append(f"{' '.join(name)} is no command: {code}")
                continue
            allowed = set.intersection(*(commands[command] for command in meant))
        elif kind == "module":
            allowed = taken(name[0], list(name[1:]))
            every |= options & allowed
        elif kind == "runner":
            allowed = others
        elif kind == "options" or not options:
            continue
        else:
            found.append(f"a command line the test cannot place: {code}")
            continue
        found += [
            f"{option} is no option of this command: {code}" for option in sorted(options - allowed)
        ]
    # Every other mention of an option, in code or in a sentence.
    found += [f"{name} is no option" for name in sorted(set(OPTION.findall(page)) - every)]
    return found


def _taken(module, words, capsys):
    """The options that ``python3 -m module`` takes for the command ``words`` start with, from
    its ``--help``. A module with commands is given one that its help lists."""
    entry = importlib.import_module(module).main
    capsys.readouterr()
    with pytest.raises(SystemExit) as done:
        entry(["--help"])
    assert done.value.code == 0, module
    text = capsys.readouterr().out
    taken = _introduced(text)
    listed = {name for group in SUBCOMMANDS.findall(text) for name in group.split(",")}
    if listed:
        assert words[:1] and words[0] in listed, (module, words)
        with pytest.raises(SystemExit) as done:
            entry([words[0], "--help"])
        assert done.value.code == 0, (module, words[0])
        taken |= _introduced(capsys.readouterr().out)
    return taken


def _runner():
    """The options of the test runner, from its usage line."""
    script = (PACKAGE / "scripts" / "run-tests.sh").read_text(encoding="utf-8")
    (usage,) = [line for line in script.splitlines() if line.startswith("# Usage:")]
    found = set(OPTION.findall(usage))
    assert found
    return found


def _bench():
    """The options of hipblaslt-bench, from the option table of its parser."""
    source = PACKAGE.parents[1] / "clients" / "bench" / "src" / "client.cpp"
    if not source.is_file():
        pytest.skip("the bench sources are not checked out")
    table = source.read_text(encoding="utf-8")
    names = re.findall(r'^\s*\("(\w+)(?:,\w)?",', table, re.MULTILINE)
    assert names
    return {f"--{name}" for name in names}


# The other programs whose options a page names.
OTHERS = {"testing.md": _runner, "runtime-edits.md": _bench}


@pytest.mark.parametrize("guide", GUIDES, ids=lambda path: path.name)
def test_a_guide_shows_only_commands_and_options_that_exist(guide, described, capsys):
    """A page names an option only to explain it. What it does name is an option of a
    command, and each command line it gives is a command with options of that command."""
    others = OTHERS[guide.name]() if guide.name in OTHERS else frozenset()
    problems = _problems(
        guide.read_text(encoding="utf-8"),
        _defined(described),
        others,
        lambda module, words: _taken(module, words, capsys),
    )
    assert not problems, problems


def test_the_guides_give_command_lines_for_the_checker_to_read():
    seen = {
        name
        for guide in GUIDES
        for _, kind, name, options in _examples(guide.read_text(encoding="utf-8"), KNOWN)
        if kind == "command" and options
    }
    assert {("run",), ("patch",), ("space", "export"), ("mcp",)} <= seen


@pytest.mark.parametrize(
    "page, kind, name, options",
    [
        (
            '```sh\npython3 -m kintsugi run --logic "$logic" --dry-run   # a preview\n```',
            "command",
            ("run",),
            {"--logic", "--dry-run"},
        ),
        (
            "```sh\nHIP_VISIBLE_DEVICES=-1 \\\n  hipblaslt-kintsugi mcp --wait 5\n```",
            "command",
            ("mcp",),
            {"--wait"},
        ),
        ("`python3 -m kintsugi --help`", "command", (), {"--help"}),
        ("`hipblaslt-kintsugi COMMAND --help`", "command", ("COMMAND",), {"--help"}),
        ("`hipblaslt-kintsugi space COMMAND --help`", "command", ("space", "COMMAND"), {"--help"}),
        ("`python3 -P -m kintsugi.mcp --work-dir jobs`", "command", ("mcp",), {"--work-dir"}),
        (
            '```json\n{"command": "python3",\n'
            ' "args": ["-P", "-m", "kintsugi.mcp", "--work-dir", "jobs"]}\n```',
            "command",
            ("mcp",),
            {"--work-dir"},
        ),
        ('`"args": ["mcp", "--work-dir", "jobs"]`', "command", ("mcp",), {"--work-dir"}),
        ("`space export --json`", "command", ("space", "export"), {"--json"}),
        (
            "`python3 -m kintsugi.advisor.zeroshot.evaluation plan job --dataset sizes.json`",
            "module",
            ("kintsugi.advisor.zeroshot.evaluation", "plan", "job", "--dataset", "sizes.json"),
            {"--dataset"},
        ),
        (
            "```sh\n(cd projects/hipblaslt && utilities/kintsugi/scripts/run-tests.sh --fast)\n```",
            "runner",
            None,
            {"--fast"},
        ),
        ("`--workspace 268435456`", "options", None, {"--workspace"}),
    ],
)
def test_the_checker_reads_each_form_of_command_line(page, kind, name, options):
    found = [example[1:] for example in _examples(page, KNOWN) if example[1] != "other"]
    assert found == [(kind, name, options)]
    assert not _problems(page, KNOWN, {"--fast"}, lambda module, words: {"--dataset"})


@pytest.mark.parametrize(
    "page, problem",
    [
        ("`python3 -m kintsugi export --html page.html`", "--html is no option of this command"),
        ('`"args": ["mcp", "--edit", "0:GlobalSplitU"]`', "--edit is no option of this command"),
        ("`hipblaslt-kintsugi COMMAND --json`", "--json is no option of this command"),
        (
            "`python3 -m kintsugi.advisor.zeroshot.evaluation plan job --json`",
            "--json is no option of this command",
        ),
        ("`hipblaslt-kintsugi polish --json`", "polish is no command"),
        ("`python3 -m kintsugi run --dry_run`", "--dry_run is no option"),
        ("The option --dry runs nothing.", "--dry is no option"),
        ("`scripts/mcp-server.sh --work-dir jobs`", "a command line the test cannot place"),
        ("```sh\nhipblaslt-bench --workspace 4096\n```", "a command line the test cannot place"),
        ("```sh\nscripts/run-tests.sh --json\n```", "--json is no option of this command"),
    ],
)
def test_the_checker_names_what_does_not_exist(page, problem):
    problems = _problems(page, KNOWN, {"--fast"}, lambda module, words: {"--dataset"})
    assert problems and all(problem in found for found in problems), problems


def test_an_option_without_help_text_is_explained_beside_its_command(described):
    """The generated reference repeats the help text of an option. An option that has none is
    explained on a page, in a section that names its command."""
    sections = [
        section
        for guide in GUIDES
        for section in re.split(r"^#+ .*$", guide.read_text(encoding="utf-8"), flags=re.MULTILINE)
    ]
    for (words, name), text in described.items():
        if not text:
            command = f"`{' '.join(words)}`"
            assert any(f"`{name}`" in section and command in section for section in sections), (
                words,
                name,
            )


def test_stages_and_one_command_produce_the_same_bytes(tmp_path, logic, capsys):
    plan = tmp_path / "candidates.json"
    forecasts = tmp_path / "predictions.json"
    queue = tmp_path / "queue.json"
    report = tmp_path / "report.json"
    overlay = tmp_path / "never.csv"
    assert run("candidates", "--logic", logic, "--output", plan, "--json") == 0
    output = capsys.readouterr()
    assert output.out.encode() == plan.read_bytes() and "planner diagnostics" in output.err
    assert decode(plan.read_bytes())["schema"] == "kintsugi.candidates/1"
    assert run("predict", "--candidates", plan, "--output", forecasts) == 0
    assert decode(forecasts.read_bytes())["schema"] == "kintsugi.predictions/1"
    assert (
        run("prioritize", "--candidates", plan, "--predictions", forecasts, "--output", queue) == 0
    )
    assert run("benchmark", "--report", queue, "--dry-run", "--limit", 1, "--output", report) == 0
    capsys.readouterr()
    for _ in range(2):
        assert (
            run("run", "--logic", logic, "--limit", 1, "--dry-run", "--overlay", overlay, "--json")
            == 0
        )
        assert capsys.readouterr().out.encode() == report.read_bytes()
    result = decode(report.read_bytes())
    assert result["schema"] == "kintsugi.report/1" and len(result["candidates"]) == 3
    assert [row["edit_id"] for row in result["measurements"]] == result["queue"]
    assert len(result["queue"]) == 1 and result["measurements"][0]["verifier"] == "fixture"
    assert result["measurements"][0]["decision"] == "win" and result["exported"] == []
    assert run("export", "--report", report, "--overlay", overlay) == 3
    assert not overlay.exists()


@pytest.mark.parametrize(
    "failure, blamed",
    [
        (SystemExit("invalid YAML"), "bad.yaml: "),
        (KeyError("missing solution"), "bad.yaml: "),
        # The generator is not built, so the file is not at fault.
        (
            ImportError("No module named 'rocisa'"),
            "Planning requires the TensileLite Python package: ",
        ),
    ],
)
def test_planner_errors_include_the_cause(tmp_path, monkeypatch, capsys, failure, blamed):
    def fail(*args, **kwargs):
        raise failure

    monkeypatch.setitem(sys.modules, "tensilelite.Kintsugi", SimpleNamespace(plan_candidates=fail))
    assert run("candidates", "--logic", tmp_path / "bad.yaml", "--json") == 2
    result = decode(capsys.readouterr().out.encode())
    assert result["exit_code"] == 2 and str(failure) in result["error"]
    assert f"{blamed}{failure}" in result["error"]


def test_pass_device_and_targets_to_the_planner(logic, monkeypatch):
    def plan_candidates(path, *, compute_units, targets):
        assert path == logic and compute_units == 38 and targets == {DIRECTIONAL.name: 3}
        return dict(candidates(), compute_units=compute_units)

    monkeypatch.setattr(sys.modules["tensilelite.Kintsugi"], "plan_candidates", plan_candidates)
    args = [
        "candidates",
        "--logic",
        logic,
        "--compute-units",
        38,
        "--target",
        f"{DIRECTIONAL.name}=3",
    ]
    assert run(*args) == 0
    for target in ("not-a-target", "unknown=1", f"{DIRECTIONAL.name}=4"):
        assert run(*args, "--target", target) == 2
    assert run("candidates", "--logic", logic, "--target", f"{DIRECTIONAL.name}=0") == 2
    logic.write_bytes(b"different contents")
    assert run(*args) == 5


@pytest.mark.parametrize("floor", ["0", "-1", "100", "nan"])
def test_invalid_options(logic, capsys, floor):
    assert run("run", "--logic", logic, "--dry-run", "--noise-floor-pct", floor) == 2
    assert "--noise-floor-pct must be between 0 and 100" in capsys.readouterr().err


def test_require_explicit_preview_and_distinct_outputs(tmp_path, logic):
    assert run("run", "--logic", logic, "--dry-run", "--limit", 0) == 2
    path = tmp_path / "output"
    assert run("run", "--logic", logic, "--fixture", path, "--output", path) == 2
    assert run("run", "--logic", logic, "--dry-run", "--output", path, "--overlay", path) == 2
    assert not path.exists()


def test_report_input_errors(tmp_path, capsys):
    path = tmp_path / "bad.json"
    for data, expected in ((b"{", 2), (b"{}", 5), (b'{"id": 1, "id": 2}', 5)):
        path.write_bytes(data)
        assert run("export", "--report", path, "--json") == expected
        result = decode(capsys.readouterr().out.encode())
        assert result["exit_code"] == expected and result["error"]


def test_preview_decisions_are_never_exportable(tmp_path, capsys):
    edits = [edit(index) for index in range(4)]
    queue = queued(tmp_path, *edits)
    cases = {
        row["id"]: dict(
            pairs_us=[dict(baseline=100, edited=elapsed) for _ in range(5)], bitwise_ok=ok
        )
        for row, elapsed, ok in zip(edits, [95, 120, 100, 80], [None, True, None, False])
    }
    timings = save(tmp_path / "timings.json", dict(schema="kintsugi.fixture/1", cases=cases))
    args = ["benchmark", "--report", queue, "--fixture", timings, "--json"]
    assert run(*args) == 0
    report = decode(capsys.readouterr().out.encode())
    assert {record["edit_id"]: record["decision"] for record in report["measurements"]} == {
        row["id"]: outcome for row, outcome in zip(edits, ["win", "loss", "unresolved", "loss"])
    }
    report["measurements"][0]["verifier"] = "bench"
    report["report_sha256"] = report_digest(report)
    assert run("export", "--report", save(tmp_path / "changed.json", report)) == 5
    save(timings, dict(schema="kintsugi.fixture/1", cases={}))
    capsys.readouterr()
    assert run(*args) == 0
    missing = decode(capsys.readouterr().out.encode())["measurements"]
    assert all(row["decision"] == "error" and row["detail"] for row in missing)


@pytest.mark.parametrize("flags", [[], ["--dry-run"]])
def test_custom_fixture_never_launches_or_exports(tmp_path, logic, capsys, flags):
    case = dict(pairs_us=[dict(baseline=100, edited=80)] * 2)
    fixture = save(
        tmp_path / "demo.json", dict(schema="kintsugi.fixture/1", cases={}, default=case)
    )
    overlay = tmp_path / "never.csv"
    args = ["run", "--logic", logic, "--fixture", fixture, "--overlay", overlay, "--limit", 1]
    assert run(*args, "--bench", "no-such-executable", "--json", *flags) == 0
    report = decode(capsys.readouterr().out.encode())
    (preview,) = report["measurements"]
    assert preview["verifier"] == "fixture" and preview["decision"] == "win"
    assert preview["pairs_us"] == case["pairs_us"]
    assert report["environment"] is None and not report["exported"] and not overlay.exists()


def test_completed_benchmark_reports_individual_failures(tmp_path, monkeypatch, capsys):
    assert run("benchmark", "--report", queued(tmp_path), "--dry-run") == 0
    capsys.readouterr()
    # An empty queue launches nothing, so it does not need the bench to exist.
    empty = ["benchmark", "--report", queued(tmp_path), "--bench", tmp_path / "no-bench"]
    assert run(*empty, "--json") == 0
    assert decode(capsys.readouterr().out.encode())["measurements"] == []
    item = edit()
    queue = queued(tmp_path, item)

    def fail(args, edits, *, plan):
        assert edits == [item]
        assert plan == candidates(item)
        return [
            dict(
                schema="kintsugi.measurement/1",
                edit_id=item["id"],
                verifier="bench",
                decision="error",
                detail="probe failed to open its cache",
                noise_floor_pct=1.0,
                max_spread_pct=5.0,
                timing_status=dict(converged=0, stable=0, noisy=0),
                repeats=5,
                relaunches=0,
                bitwise_ok=None,
            )
        ], None

    monkeypatch.setattr(bench_runner, "run", fail)
    report = tmp_path / "measured.json"
    assert run("benchmark", "--report", queue, "--output", report) == 0
    output = capsys.readouterr()
    assert "0 wins, 0 losses, 0 unresolved, 0 skipped, 1 error" in output.out
    assert "probe failed to open its cache" in output.err
    assert decode(report.read_bytes())["exit_code"] == 0
    overlay = tmp_path / "empty.csv"
    assert run("export", "--report", report, "--overlay", overlay) == 3
    assert not overlay.exists()


def test_summary_distinguishes_unstable_timings_from_close_results():
    plan = candidates(*(edit(index) for index in range(4)))
    report = prioritize(plan, predictions(plan))
    report["measurements"] = [
        dict(decision="unresolved", detail=None),
        dict(decision="unresolved", detail="Timing did not converge", relaunches=1),
        dict(decision="unresolved", detail="Baseline spread exceeded the limit"),
        dict(decision="skipped", detail="Override unsupported"),
    ]
    assert _report_summary(report) == (
        "4 candidates, 4 queued; measured 4: 0 wins, 0 losses, 3 unresolved (2 unstable), "
        "1 skipped, 0 errors; 0 overlay rows; 1 relaunch"
    )
    for record in report["measurements"][:3]:
        record["detail"] = None
    assert "3 unresolved, 1 skipped" in _report_summary(report)


@pytest.mark.parametrize(
    "failure", [FileNotFoundError("missing bench"), ValueError("no usable GPU")]
)
def test_cannot_start_measurement_stage(tmp_path, monkeypatch, capsys, failure):
    def fail(args, edits, *, plan):
        raise failure

    monkeypatch.setattr(bench_runner, "run", fail)
    queue = queued(tmp_path, edit())
    assert run("benchmark", "--report", queue, "--json") == 4
    response = decode(capsys.readouterr().out.encode())
    assert response["exit_code"] == 4 and response["error"] == str(failure)


def test_missing_fixture_is_an_input_error(tmp_path, capsys):
    queue = queued(tmp_path, edit())
    assert run("benchmark", "--report", queue, "--fixture", tmp_path / "missing.json") == 2
    # A document of another schema is not a fixture, be it the report itself or cases in a list.
    listed = save(tmp_path / "listed.json", dict(schema="kintsugi.fixture/1", cases=[]))
    for other in (queue, listed):
        capsys.readouterr()
        assert run("benchmark", "--report", queue, "--fixture", other) == 5
        assert "expected a kintsugi.fixture/1 document" in capsys.readouterr().err


@pytest.mark.parametrize(
    "option",
    [
        "--repeats=1",
        "--max-spread-pct=0",
        "--max-spread-pct=inf",
        "--timeout=0",
        "--max-workers=0",
        "--workspace=-1",
        "--launch-retries=-1",
        "--bench-args=--device 8",
        "--bench-args='unclosed",
    ],
)
def test_invalid_measurement_controls_are_input_errors(tmp_path, capsys, option):
    queue = queued(tmp_path, edit())
    missing = tmp_path / "not-a-benchmark"
    assert run("benchmark", "--report", queue, "--bench", missing, option, "--json") == 2
    response = decode(capsys.readouterr().out.encode())
    assert response["exit_code"] == 2 and response["error"]


def test_preview_replays_the_selected_spread_limit(tmp_path, capsys):
    queue = queued(tmp_path, edit())
    output = tmp_path / "preview.json"
    args = ["benchmark", "--report", queue, "--dry-run", "--output", output]
    assert run(*args, "--max-spread-pct", 0.1) == 0
    assert "1 unresolved (1 unstable)" in capsys.readouterr().out
    record = decode(output.read_bytes())["measurements"][0]
    assert record["max_spread_pct"] == 0.1 and record["detail"]
    assert run("export", "--report", output) == 3


@pytest.mark.parametrize("preview", [False, True])
def test_visualize_cannot_display_exports_for_an_unmeasured_queue_or_preview(tmp_path, preview):
    path = queued(tmp_path, edit())
    if preview:
        result = tmp_path / "preview.json"
        assert run("benchmark", "--report", path, "--dry-run", "--output", result) == 0
        path = result
    report = decode(path.read_bytes())
    report["exported"] = [{}]
    report["report_sha256"] = report_digest(report)
    save(path, report)
    html = tmp_path / "report.html"
    assert run("visualize", "--report", path, "--output", html) == 5
    assert not html.exists()


def test_visualize_many_and_run_with_html(tmp_path, monkeypatch, logic, capsys):
    first, second = tmp_path / "first.json", tmp_path / "second.json"
    html, data = tmp_path / "graph.html", tmp_path / "graph.json"
    seen = []

    def render_html(graphs):
        seen.append(graphs)
        return "<html></html>"

    def read_logic(path):
        assert path == logic
        return dict(
            sha256=sha256(LOGIC),
            compute_units=None,
            perf_metric=None,
            solutions=[{}] * 3,
            exact=[],
            text=None,
        )

    monkeypatch.setitem(
        sys.modules, "kintsugi.graph_html", SimpleNamespace(render_html=render_html)
    )
    monkeypatch.setattr("kintsugi.graph.read_logic", read_logic)
    options = ["run", "--logic", logic, "--dry-run", "--no-structure", "--output", first]
    assert run(*options, "--html", html, "--graph-json", data) == 0
    assert html.read_text() == "<html></html>"
    graph = decode(data.read_bytes())
    assert seen == [graph] and graph["schema"] == "kintsugi.graph/2"
    assert graph["source"]["structure"] is None
    assert graph["source"]["report_path"] == str(first)
    assert graph["source"]["logic"]["solutions"] == 3
    assert graph["source"]["report_sha256"] == decode(first.read_bytes())["report_sha256"]
    assert graph["summary_index"]["counts"]["edits"] == dict(illegal=1, preview=2)
    second.write_bytes(first.read_bytes())
    assert (
        run(
            "visualize", "--report", first, "--report", second, "--title", "Tests", "--output", html
        )
        == 0
    )
    assert [item["title"] for item in seen[-1]] == ["Tests", "Tests"]
    capsys.readouterr()

    def broken(path):
        raise ValueError("unreadable logic")

    monkeypatch.setattr("kintsugi.graph.read_logic", broken)
    first.unlink()
    assert run(*options, "--html", html) == 2
    assert "unreadable logic" in capsys.readouterr().err
    assert decode(first.read_bytes())["schema"] == "kintsugi.report/1"


def test_select_edits_by_row_and_parameter(tmp_path, logic, capsys):
    plan = candidates(edit(0), edit(1, before=1, after=2), edit(2, legal=False))
    saved, forecasts = tmp_path / "plan.json", tmp_path / "forecasts.json"
    save(saved, plan)
    save(forecasts, predictions(plan))
    queue = tmp_path / "queue.json"
    addition = f"1:{DIRECTIONAL.name}"
    options = ["prioritize", "--candidates", saved, "--predictions", forecasts, "--output", queue]
    assert run(*options, "--edit", addition) == 0
    report = decode(queue.read_bytes())
    assert report["selection"] == [addition] and report["queue"] == [plan["edits"][1]["id"]]
    assert [row["excluded"] for row in report["candidates"]] == ["not selected", None, "illegal"]
    assert not report["include_additions"]
    assert run("benchmark", "--report", queue, "--dry-run") == 0
    assert run(*options) == 0
    assert "selection" not in decode(queue.read_bytes())
    # Without a selection the addition waits for --include-additions, and is then queued last.
    held = decode(queue.read_bytes())
    assert held["queue"] == [plan["edits"][0]["id"]]
    assert held["candidates"][1]["excluded"] == "addition excluded by default"
    assert run(*options, "--include-additions") == 0
    widened = decode(queue.read_bytes())
    assert widened["include_additions"] is True
    assert widened["queue"] == [row["id"] for row in plan["edits"][:2]]
    assert [row["excluded"] for row in widened["candidates"]] == [None, None, "illegal"]
    assert run("benchmark", "--report", queue, "--dry-run") == 0
    for request, reason in (
        (f"7:{DIRECTIONAL.name}", "no planned edit matches"),
        ("0:Unknown", "no planned edit matches"),
        (f"2:{DIRECTIONAL.name}", "cannot be measured: illegal"),
        ("first", "expects ROW:NAME"),
        (f":{DIRECTIONAL.name}", "expects ROW:NAME"),
    ):
        capsys.readouterr()
        assert run(*options, "--edit", request) == 2
        assert reason in capsys.readouterr().err
    assert run(*options, "--edit", addition, "--edit", addition) == 2
    capsys.readouterr()
    both = ["--edit", addition, "--edit", f"0:{DIRECTIONAL.name}"]
    assert run("run", "--logic", logic, "--dry-run", *both, "--limit", 1, "--json") == 0
    result = decode(capsys.readouterr().out.encode())
    assert result["selection"] == sorted(both[1::2]) and len(result["queue"]) == 1
    assert result["measurements"][0]["edit_id"] == result["queue"][0]


@pytest.fixture
def structural(tmp_path, monkeypatch):
    """A logic file with a generator stand-in that answers as the synthetic structure plan does."""
    text = cases.logic_text()
    monkeypatch.setattr(cases, "LOGIC", text)
    path = tmp_path / "logic.yaml"
    path.write_bytes(text)
    plan = candidates(edit(0), edit(1, rows=32), edit(2, rows=4096, solution_index=0))
    calls = []

    def plan_candidates(filename, *, compute_units, targets):
        return dict(plan, compute_units=compute_units)

    def plan_structure(filename):
        print("replay noise")
        calls.append(("plan", filename))
        return cases.structure(filename.read_bytes())

    def evaluate_edit(filename, slot, edits):
        print("replay noise")
        planned = cases.structure(filename.read_bytes())
        ((name, value),) = edits.items()
        if name == "Unknown":
            raise ValueError("'Unknown' is not a structural parameter")
        entry = next(
            item for item in planned["solutions"][slot]["parameters"] if item["name"] == name
        )
        verdict = next(item for item in entry["candidates"] if item["to"] == value)
        verdict = {key: value for key, value in verdict.items() if key not in ("id", "to")}
        return dict(
            schema="kintsugi.structural-edit/1",
            arch="gfx1201",
            source=planned["source"],
            solution_index=slot,
            solution_id=planned["solutions"][slot]["solution_id"],
            rows=planned["solutions"][slot]["rows"],
            edits={name: [entry["stored"], value]},
            **verdict,
        )

    def check_patched(data, slot, expected):
        calls.append(("check", slot, expected, data))

    module = SimpleNamespace(
        plan_candidates=plan_candidates,
        plan_structure=plan_structure,
        evaluate_edit=evaluate_edit,
        check_patched=check_patched,
    )
    monkeypatch.setitem(sys.modules, "tensilelite.Kintsugi", module)

    def predict(self, request):
        if request["schema"] == structure.EDITS:
            return cases.structural_predictions(request, answer)
        return predictions(request)

    monkeypatch.setattr(OrigamiScorer, "predict", predict)
    return SimpleNamespace(path=path, text=text, calls=calls, module=module)


def test_structure_stage_replays_and_forecasts(tmp_path, structural, capsys, monkeypatch):
    saved = tmp_path / "structure.json"
    assert run("structure", "--logic", structural.path, "--output", saved) == 0
    output = capsys.readouterr()
    assert output.out == (
        "2 kernels, 5 structural parameters, 6 candidate values: 4 legal (1 with re-derived "
        "companions, 1 leave the kernel binary unchanged), 2 refused; 2 with a forecast\n"
    )
    assert "replay noise" not in output.out + output.err
    plan = decode(saved.read_bytes())
    structure.validate(plan)
    assert plan["schema"] == "kintsugi.structure/1" and plan["predictions"]["compute_units"] == 32
    assert run("structure", "--logic", structural.path, "--json") == 0
    assert capsys.readouterr().out.encode() == saved.read_bytes()

    bare = tmp_path / "bare.json"
    assert run("structure", "--logic", structural.path, "--no-forecast", "--output", bare) == 0
    assert "0 with a forecast" in capsys.readouterr().out
    assert "predictions" not in decode(bare.read_bytes())

    # The forecast is asked for the device the caller names, as a run does.
    assert run("structure", "--logic", structural.path, "--compute-units", 64, "--json") == 0
    assert decode(capsys.readouterr().out.encode())["predictions"]["compute_units"] == 64

    def missing(self, request):
        raise FileNotFoundError("origami-score")

    monkeypatch.setattr(OrigamiScorer, "predict", missing)
    assert run("structure", "--logic", structural.path, "--output", saved) == 0
    output = capsys.readouterr()
    assert "The scorer gave no forecast: origami-score" in output.err
    plan = decode(saved.read_bytes())
    assert plan["predictions"] is None and "origami-score" in plan["prediction_note"]
    structure.validate(plan)

    # An answer that fails its checks is an error, not a missing forecast, and nothing is saved.
    def malformed(self, request):
        raise SchemaError("unexpected origami-score response schema")

    with monkeypatch.context() as answered:
        answered.setattr(OrigamiScorer, "predict", malformed)
        assert run("structure", "--logic", structural.path, "--output", saved) == 5
    assert "unexpected origami-score response schema" in capsys.readouterr().err
    assert decode(saved.read_bytes()) == plan
    assert run("structure", "--logic", structural.path, "--output", structural.path) == 2
    structural.module.plan_structure = lambda filename: dict(schema="other")
    assert run("structure", "--logic", structural.path) == 5
    assert "expected kintsugi.structure/1" in capsys.readouterr().err


def test_graph_gets_its_compile_time_tier_from_the_logic(tmp_path, structural, capsys):
    report, html = tmp_path / "report.json", tmp_path / "graph.html"
    data, saved = tmp_path / "graph.json", tmp_path / "structure.json"
    assert run("run", "--logic", structural.path, "--dry-run", "--output", report) == 0
    assert (
        run("run", "--logic", structural.path, "--dry-run", "--html", html, "--graph-json", data)
        == 0
    )
    graph = decode(data.read_bytes())
    assert graph["summary_index"]["counts"]["tiers"]["edits"] == dict(compile_time=6, runtime=3)
    assert graph["source"]["structure"]["prediction"]["status"] == "scored"
    assert html.read_text(encoding="utf-8").lower().startswith("<!doctype html>")

    live = ["graph", "--report", report, "--logic", structural.path]
    del structural.calls[:]
    assert run(*live, "--output", data) == 0
    assert structural.calls == [("plan", structural.path)]
    out = capsys.readouterr().out
    assert "  runtime (no recompile): 3 edits: 3 predicted\n" in out
    assert "  compile-time (rebuild kernel): 6 edits: 2 blocked, 2 predicted, 2 unmeasured" in out
    full = data.read_bytes()

    # A saved structure plan gives the same graph without the generator.
    assert run("structure", "--logic", structural.path, "--output", saved) == 0
    del structural.calls[:]
    assert run(*live, "--structure", saved, "--output", data) == 0
    assert structural.calls == [] and data.read_bytes() == full
    assert (
        run(
            "visualize",
            "--report",
            report,
            "--logic",
            structural.path,
            "--structure",
            saved,
            "--output",
            html,
            "--graph-json",
            data,
        )
        == 0
    )
    assert data.read_bytes() == full

    assert run(*live, "--no-structure", "--output", data) == 0
    stored = decode(data.read_bytes())
    assert stored["source"]["structure"] is None and stored["source"]["logic"]["patchable"]
    assert stored["summary_index"]["counts"]["tiers"]["edits"] == dict(runtime=3)
    assert structural.calls == []

    # Without the generator the graph keeps its runtime tier and says what is missing.
    del structural.module.plan_structure
    capsys.readouterr()
    assert run(*live, "--output", data) == 0
    assert data.read_bytes() == encode(stored)
    note = capsys.readouterr().err
    assert "compile-time tier left out" in note and "TensileLite generator" in note
    assert "--structure FILE" in note
    assert run("structure", "--logic", structural.path) == 2
    assert "requires the TensileLite generator" in capsys.readouterr().err

    for options, reason in (
        (["--structure", saved, "--no-structure"], "exclude each other"),
        (["--structure", report], "expected kintsugi.structure/1"),
    ):
        assert run(*live, *options) in (2, 5)
        assert reason in capsys.readouterr().err
    assert run("graph", "--report", report, "--structure", saved) == 5
    assert "--structure needs the --logic file" in capsys.readouterr().err
    other = decode(saved.read_bytes())
    other["source"]["logic_sha256"] = "0" * 64
    for candidate in structure.candidates(other):
        candidate[2]["id"] = structure.candidate_id(
            "0" * 64,
            candidate[0]["solution_index"],
            candidate[1]["name"],
            candidate[1]["stored"],
            candidate[2]["to"],
        )
    other["predictions"] = None
    save(saved, other)
    assert run(*live, "--structure", saved) == 2
    assert "structure plan matches none" in capsys.readouterr().err
    assert run(*live, "--output", saved, "--structure", saved) == 2


def test_patch_checks_the_edit_and_writes_only_its_lines(tmp_path, structural, capsys):
    diff, output = tmp_path / "edit.patch", tmp_path / "patched.yaml"
    options = ["patch", "--logic", structural.path, "--solution", 0]
    tile = ["--set", "MIWaveTile=[1,2]"]
    assert run(*options, *tile, "--diff", diff, "--output", output, "--keep-uid") == 0
    text = capsys.readouterr()
    assert "solution 0 (0uExample): MIWaveTile [2, 2] -> [1, 2] is legal" in text.out
    assert "the rebuild produces a new kernel; 4 stored fields change" in text.out
    assert "with VectorWidthA 2 -> 1, which TensileLite derives again" in text.out
    assert f"wrote {diff}; apply it from the repository root with: git apply {diff}" in text.out
    assert "replay noise" not in text.out and "new SolutionUID" not in text.out
    logic = LogicText(structural.text)
    after = {"MIWaveTile": [1, 2], "MacroTile0": 32, "VectorWidthA": 1, "LdsNumBytes": 12288}
    patched, operations = logic.patched(0, after)
    assert output.read_bytes() == patched and structural.path.read_bytes() == structural.text
    assert diff.read_text() == unified_diff("fixtures/logic.yaml", logic.lines, operations)
    # The reload must derive the requested value, its companion and the changed quantities.
    derived = {"MIWaveTile": [1, 2], "VectorWidthA": 1, "MacroTile0": 32, "LdsNumBytes": 12288}
    assert structural.calls[-1] == ("check", 0, derived, patched)

    # By default the edited kernel gets a fresh identity, so no overlay row can follow it.
    assert run(*options, *tile, "--output", output, "--json") == 0
    payload = decode(capsys.readouterr().out.encode())
    assert payload["schema"] == "kintsugi.structural-edit/1" and payload["exit_code"] == 0
    uid = payload["patch"]["solution_uid"]
    entry = parse(output.read_bytes())["Solutions"][0]
    assert uid.startswith("0u") and entry["SolutionUID"] == uid != "0uExample"
    assert entry["MIWaveTile"] == [1, 2] and entry["VectorWidthA"] == 1
    assert payload["patch"]["patched_sha256"] == sha256(output.read_bytes())
    assert f"+  SolutionUID: {uid}" in payload["patch"]["diff"]
    assert payload["patch"]["lines_changed"] == 10 and payload["patch"]["verified"]
    assert parse(output.read_bytes())["Solutions"][1] == cases.STRUCTURAL_LOGIC["Solutions"][1]
    # Without --json the summary names the fresh identity and the file that holds it.
    assert run(*options, *tile, "--output", output) == 0
    said = capsys.readouterr().out
    fresh = parse(output.read_bytes())["Solutions"][0]["SolutionUID"]
    named = f"  new SolutionUID {fresh}: the kernel is no longer the one any overlay measured\n"
    assert fresh != "0uExample" and named in said
    assert said.endswith(f"  wrote {output}\n")

    # With nowhere to write, the diff is the output and can be piped to git apply.
    assert run(*options, "--set", "PrefetchLocalRead=2", "--keep-uid") == 0
    text = capsys.readouterr()
    assert text.out.startswith("--- a/fixtures/logic.yaml\n+++ b/fixtures/logic.yaml\n@@ -")
    assert "+  PrefetchLocalRead: 2\n" in text.out and "is legal" in text.err
    work = tmp_path / "checkout"
    (work / "fixtures").mkdir(parents=True)
    (work / "fixtures" / "logic.yaml").write_bytes(structural.text)
    subprocess.run(["git", "init", "-q"], cwd=work, check=True)
    subprocess.run(["git", "apply"], cwd=work, input=text.out.encode(), check=True)
    applied = parse((work / "fixtures" / "logic.yaml").read_bytes())
    assert applied["Solutions"][0]["PrefetchLocalRead"] == 2

    assert run(*options, "--set", "StaggerU=16", "--in-place", "--keep-uid") == 0
    assert "the same kernel binary" in capsys.readouterr().out
    assert parse(structural.path.read_bytes())["Solutions"][0]["StaggerU"] == 16


def test_patch_refuses_what_the_generator_or_the_file_does_not_allow(tmp_path, structural, capsys):
    diff, output = tmp_path / "edit.patch", tmp_path / "patched.yaml"
    options = ["patch", "--logic", structural.path, "--solution", 0]
    assert run(*options, "--set", "MIWaveTile=[4,2]", "--diff", diff, "--output", output) == 3
    text = capsys.readouterr()
    assert text.out == (
        "solution 0 (0uExample): MIWaveTile [2, 2] -> [4, 2] is refused: "
        "Kernel Uses 81920 > 65536 bytes of LDS\n"
    )
    assert not diff.exists() and not output.exists() and not structural.calls
    assert run(*options, "--set", "MIWaveTile=[4,2]", "--json") == 3
    payload = decode(capsys.readouterr().out.encode())
    assert payload["exit_code"] == 3 and payload["patch"] is None and not payload["legal"]

    for request, reason in (
        (["--set", "MIWaveTile"], "--set expects NAME=VALUE"),
        (["--set", "=3"], "--set expects NAME=VALUE"),
        (["--set", "StaggerU=16", "--set", "StaggerU=8"], "duplicate --set for StaggerU"),
        (["--set", "Unknown=1"], "not a structural parameter"),
        (["--set", "StaggerU=16", "--output", structural.path], "cannot overwrite --logic"),
        (["--set", "StaggerU=16", "--output", output, "--diff", output], "must be different"),
        (["--set", "StaggerU=16", "--output", output, "--in-place"], "not allowed with"),
        ([], "required"),
    ):
        capsys.readouterr()
        assert run(*options, *request) == 2, request
        assert reason in capsys.readouterr().err, request

    def refuse(data, slot, expected):
        raise ValueError("TensileLite invalidates the patched solution")

    structural.module.check_patched = refuse
    assert run(*options, "--set", "StaggerU=16", "--output", output) == 5
    assert "TensileLite does not derive the patched logic" in capsys.readouterr().err
    assert not output.exists()
    structural.path.write_bytes(
        structural.text.replace(b"- SolutionIndex: 1\n", b"- {SolutionIndex: 1}\n")
    )
    assert run(*options, "--set", "StaggerU=16", "--output", output) in (2, 5)
    assert "invalid YAML" in capsys.readouterr().err
    assert not output.exists()
    structural.module.evaluate_edit = lambda *arguments: dict(
        cases.structure(structural.text)["solutions"][0]["parameters"][3]["candidates"][0],
        source=cases.structural_source(b"another file"),
        edits={"StaggerU": [32, 16]},
        solution_index=0,
        solution_id="0uExample",
    )
    structural.path.write_bytes(structural.text)
    assert run(*options, "--set", "StaggerU=16", "--output", output) == 5
    assert "logic hash mismatch" in capsys.readouterr().err
    monkeypatch_module = SimpleNamespace()
    sys.modules["tensilelite.Kintsugi"] = monkeypatch_module
    assert run(*options, "--set", "StaggerU=16") == 2
    assert "requires the TensileLite generator" in capsys.readouterr().err


def test_parity_budget_is_a_positive_finite_number_of_seconds(tmp_path, capsys):
    budget = ["space", "parity", "--logic", str(tmp_path / "logic.yaml"), "--budget"]
    assert arguments([*budget, "2.5"]).budget == 2.5
    for seconds in ("0", "-1", "inf", "nan"):
        assert main([*budget, seconds]) == 2, seconds
        refusal = "--budget: expected a positive, finite number of seconds"
        assert refusal in capsys.readouterr().err, seconds
