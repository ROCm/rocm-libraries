# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Compare the generated reference, and the names the pages use, with the code.

``docs/reference/generate.py`` builds the lists of the reference from the code. These tests
find what the code defines without the generator and check that its lists and its pages hold
exactly that. They also check that the README files and the wiki pages under ``docs/`` name
no MCP tool, environment variable or schema that the code lacks.
"""

import ast
import importlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from .. import cli
from ..advisor.zeroshot import budget
from ..mcp.tools import PROMPTS, TOOLS, Handlers, listed_tools
from .reference import generate
from .test_public_names import ALIASES

PACKAGE = Path(__file__).resolve().parents[1]
HIPBLASLT = PACKAGE.parents[1]
PLANNER = HIPBLASLT / "tensilelite" / "tensilelite" / "Kintsugi"
ROOTS = {"kintsugi": PACKAGE, "tensilelite.Kintsugi": PLANNER}
VARIABLE = re.compile(r"KINTSUGI_[A-Z][A-Z0-9_]*")
SCHEMA = re.compile(r"\bkintsugi\.[a-z][a-z-]*/[0-9]+\b")
# Every MCP tool's name starts with this prefix, and nothing else a page names does.
TOOL = re.compile(r"(?<![A-Za-z0-9_])kintsugi_[A-Za-z0-9_]+")
OPTION = re.compile(r"--[a-z][a-z0-9-]*")
# argparse indents the line that introduces an option by two spaces.
OPTION_LINE = re.compile(r"^  (-\S.*)$", re.MULTILINE)
OPTION_CELL = re.compile(r"``(-[^`\s]+)")
SUBCOMMANDS = re.compile(r"\{([^}]*)\}\s+\.\.\.")
PROGRAM_GUARD = re.compile(r"^if __name__ == [\"']__main__[\"']:", re.MULTILINE)
COLOR = re.compile(r"\x1b\[[0-9;]*m")


def pages():
    """The README files and the wiki pages, each with its text."""
    paths = [PACKAGE / "README.md", PLANNER / "README.md"]
    paths += sorted((PACKAGE / "docs").rglob("*.md"))
    return [(path, path.read_text(encoding="utf-8")) for path in paths]


def source_files(root, tests):
    """The Python files below a package's directory. The utility's ``docs`` directory holds
    the reference, whose table of descriptions names every variable, and is left out."""
    for path in root.rglob("*.py"):
        parts = path.relative_to(root).parts
        if (root, parts[0]) != (PACKAGE, "docs") and (tests or "tests" not in parts):
            yield path


def expected_modules(package):
    """The modules of a package with their files, found without the generator."""
    found = {}
    for path in source_files(ROOTS[package], tests=False):
        parts = path.relative_to(ROOTS[package]).with_suffix("").parts
        if "scripts" not in parts:
            found[".".join((package, *(part for part in parts if part != "__init__")))] = path
    return dict(sorted(found.items()))


def sections(page):
    """The text below each title of a generated page, by title."""
    found, title, lines = {}, None, page.splitlines()
    for line, below in zip(lines, [*lines[1:], ""]):
        if line and below[:1] in ("=", "-", "~") and below == below[0] * len(line):
            assert line not in found, line
            title = line
            found[title] = []
        elif title is not None:
            found[title].append(line)
    return {title: "\n".join(body) for title, body in found.items()}


def rows(text):
    """The cells of each row of the list tables in generated text, header rows included."""
    found = []
    for line in text.splitlines():
        if line == "   * -" or line.startswith("   * - "):
            found.append([line[7:]])
        elif found and (line == "     -" or line.startswith("     - ")):
            found[-1].append(line[7:])
    return found


def plain(text):
    """Generated text without the escapes of its markup characters."""
    return re.sub(r"\\([\\*`|_])", r"\1", text)


def one_line(text):
    return " ".join(str(text).split())


@pytest.fixture(scope="module")
def reference():
    """The pages of the reference as text. The launch planner's command line needs the
    generator to import, so it is left out where the generator is not installed."""
    return generate.render(skip_unimportable=True)


@pytest.fixture(scope="module")
def command_lines():
    return generate.command_lines(["kintsugi"])


@pytest.fixture
def made_up(tmp_path, monkeypatch):
    """An empty package directory that the generator reads in place of the two packages."""
    root = tmp_path / "kintsugi"
    (root / "tests").mkdir(parents=True)
    monkeypatch.setattr(generate, "PACKAGES", {"kintsugi": root})
    monkeypatch.setattr(generate, "HIPBLASLT", tmp_path)
    return root


def kind_words(schema):
    """The words that the type of a tool's argument must show."""
    if "enum" in schema:
        return [json.dumps(value) for value in schema["enum"]]
    kind = schema.get("type", "any")
    return kind if isinstance(kind, list) else [kind]


def check_entry(entry, source, arguments, section):
    """One tool or prompt of the reference, and its section of the page, against its source.

    ``arguments`` are (name, description, required, words of the type) as the source has them.
    """
    assert entry["name"] == source["name"] and entry["title"] == source.get("title", "")
    assert entry["description"] and entry["description"] == source["description"]
    listed = [
        (argument["name"], argument["description"], argument["required"])
        for argument in entry["arguments"]
    ]
    assert listed == [argument[:3] for argument in arguments], entry["name"]
    assert one_line(source["description"]) in plain(section), entry["name"]
    if entry["title"]:
        assert f"{one_line(entry['title'])}." in plain(section), entry["name"]
    table = rows(section)[1:]
    assert len(table) == len(arguments), entry["name"]
    for cells, argument, (_, description, required, words) in zip(
        table, entry["arguments"], arguments
    ):
        where = (entry["name"], argument["name"])
        assert all(word in argument["kind"] for word in words), where
        assert cells[0] == f"``{argument['name']}``", where
        kind = one_line(argument["kind"]) + (", required" if required else "")
        assert plain(cells[1]) == kind, where
        assert plain(cells[2]) == one_line(description), where


def test_reference_lists_every_mcp_tool(reference):
    listed = generate.mcp_tools()
    names = [tool["name"] for tool in TOOLS]
    assert [tool["name"] for tool in listed] == names
    # A client is shown these tools, and a handler method of the same name serves each.
    assert [tool["name"] for tool in listed_tools(50)] == names
    handlers = {
        f"kintsugi_{name}"
        for name, value in vars(Handlers).items()
        if callable(value) and not name.startswith("_") and name != "call"
    }
    assert handlers == set(names)
    page = sections(reference["mcp-tools.rst"])
    for tool, entry in zip(TOOLS, listed):
        schema = tool["inputSchema"]
        required = set(schema.get("required", ()))
        arguments = [
            (name, argument.get("description", ""), name in required, kind_words(argument))
            for name, argument in schema.get("properties", {}).items()
        ]
        check_entry(entry, tool, arguments, page[tool["name"]])
        assert f"\n{tool['name']}\n~" in reference["mcp-tools.rst"]
    prompts = generate.mcp_prompts()
    assert [prompt["name"] for prompt in prompts] == [prompt["name"] for prompt in PROMPTS]
    for prompt, entry in zip(PROMPTS, prompts):
        arguments = [
            (
                argument["name"],
                argument.get("description", ""),
                bool(argument.get("required")),
                ["string"],
            )
            for argument in prompt.get("arguments", ())
        ]
        check_entry(entry, prompt, arguments, page[prompt["name"]])
        assert f"\n{prompt['name']}\n~" in reference["mcp-tools.rst"]


def unknown_tools(text, names):
    """The identifiers in a text that start as a tool's name does and are no tool."""
    return {name for name in TOOL.findall(text) if name not in names}


def unknown_variables(text, names):
    """The ``KINTSUGI_*`` names in a text that are no variable the code reads.

    A name followed by ``.md`` is a file. A name that ends in ``_`` and is directly followed
    by ``*`` stands for the variables that start with it, and at least one must.
    """
    unknown = set()
    for match in VARIABLE.finditer(text):
        name = match.group()
        if text.startswith(".md", match.end()):
            continue
        family = name.endswith("_") and text.startswith(("*", "\\*"), match.end())
        if family and any(other.startswith(name) for other in names):
            continue
        if name not in names:
            unknown.add(name)
    return unknown


def unknown_schemas(text, names):
    """The ``kintsugi.<name>/<version>`` names in a text that are no schema of the code."""
    return {name for name in SCHEMA.findall(text) if name not in names}


def test_the_page_checks_reject_names_that_do_not_exist():
    text = (
        'Call `kintsugi_job`, then {"name": "kintsugi_missing"} or kintsugi_absent() in a '
        "script, and kintsugi_gone in running text."
    )
    absent = {"kintsugi_missing", "kintsugi_absent", "kintsugi_gone"}
    assert unknown_tools(text, {"kintsugi_job"}) == absent
    variables = {"KINTSUGI_TEST_WORKERS", "KINTSUGI_TEST_TIMEOUT", "KINTSUGI_BENCH"}
    text = (
        "Set `KINTSUGI_BENCH` or one of `KINTSUGI_TEST_*`. KINTSUGI_NOTES.md is a file. "
        "`KINTSUGI_TEST_` alone, `KINTSUGI_NIGHTLY_*` and KINTSUGI_MISSING=1 name nothing."
    )
    # Lower case, because the reference takes a string that is exactly a variable name for a read.
    absent = {"kintsugi_test_", "kintsugi_nightly_", "kintsugi_missing"}
    assert {name.lower() for name in unknown_variables(text, variables)} == absent
    text = "A `kintsugi.space/1` document, not kintsugi.space/2 and not `kintsugi.missing/1`."
    absent = {"kintsugi.space/2", "kintsugi.missing/1"}
    assert unknown_schemas(text, {"kintsugi.space/1"}) == absent


def test_pages_name_only_existing_mcp_tools():
    names = {tool["name"] for tool in TOOLS}
    unknown = {
        (path.name, name) for path, text in pages() for name in unknown_tools(text, names)
    }
    assert not sorted(unknown)


def read_variables():
    """The ``KINTSUGI_*`` variables the code reads, found without the generator.

    A variable is read when a Python string constant is exactly its ``KINTSUGI_*`` name or a
    shell script expands it. Help text and prose that merely mention a name do not count.
    """
    read = set()
    for root in ROOTS.values():
        for path in source_files(root, tests=True):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    if VARIABLE.fullmatch(node.value):
                        read.add(node.value)
        for path in root.rglob("*.sh"):
            expansions = re.findall(
                rf"\$\{{?({VARIABLE.pattern})", path.read_text(encoding="utf-8")
            )
            read.update(expansions)
    return read


def test_reference_lists_every_environment_variable(reference):
    """The variables the code reads, the ones the reference lists and the ones it describes
    are the same set, and the page has one row for each."""
    read = read_variables()
    listed = {variable["name"]: variable for variable in generate.environment_variables()}
    assert set(listed) == read
    assert set(generate.ENVIRONMENT) == read
    table = {cells[0]: cells for cells in rows(reference["environment.rst"])[1:]}
    assert set(table) == {f"``{name}``" for name in read}
    for name, variable in listed.items():
        assert variable["description"] and variable["description"] == generate.ENVIRONMENT[name]
        assert variable["readers"]
        assert all((HIPBLASLT / reader).is_file() for reader in variable["readers"])
        cells = table[f"``{name}``"]
        assert plain(cells[1]) == one_line(variable["description"]) and cells[2]


def test_descriptions_of_variables_agree_with_the_code(command_lines):
    """A description is written by hand. It states the default that the code names as a
    constant, and the options it names are options of a command."""
    described = generate.ENVIRONMENT[budget.WORKER_MEMORY_VARIABLE]
    assert f"The default is {budget.WORKER_MEMORY_MB}." in described
    options = {
        flag
        for line in command_lines
        for command in line["commands"]
        for argument in command["arguments"]
        for flag in argument["flags"]
    }
    for name, text in generate.ENVIRONMENT.items():
        named = set(OPTION.findall(text))
        assert named <= options, (name, sorted(named - options))


def test_pages_name_only_existing_environment_variables():
    names = read_variables()
    unknown = {
        (path.name, name) for path, text in pages() for name in unknown_variables(text, names)
    }
    assert not sorted(unknown)


def defined_schemas():
    """The schemas the code defines, found without the generator.

    Defined: a string constant outside the tests that is exactly a schema's name, and the
    ``schema`` of a JSON data file outside the tests.
    """
    defined = set()
    for root in ROOTS.values():
        for path in source_files(root, tests=False):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    if SCHEMA.fullmatch(node.value):
                        defined.add(node.value)
        for path in root.rglob("*.json"):
            parts = path.relative_to(root).parts
            if "tests" in parts or (root, parts[0]) == (PACKAGE, "docs"):
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except ValueError:
                continue
            name = data.get("schema") if isinstance(data, dict) else None
            if isinstance(name, str) and SCHEMA.fullmatch(name):
                defined.add(name)
    return defined


def test_reference_lists_every_schema(reference):
    """Every ``kintsugi.<name>/<version>`` the code defines is in the reference, nothing else
    is, and the code names no schema that nothing defines."""
    defined = defined_schemas()
    listed = {schema["name"]: schema for schema in generate.schemas()}
    assert set(listed) == defined
    mentioned = set()
    for root in ROOTS.values():
        for path in source_files(root, tests=False):
            mentioned.update(SCHEMA.findall(path.read_text(encoding="utf-8")))
    assert not sorted(mentioned - defined)
    table = {cells[0]: cells for cells in rows(reference["schemas.rst"])[1:]}
    assert set(table) == {f"``{name}``" for name in defined}
    for name, schema in listed.items():
        assert schema["files"]
        assert all((HIPBLASLT / location).is_file() for location in schema["files"])
        for constant in schema["constants"]:
            module, _, attribute = constant.rpartition(".")
            # The planner's suite checks the constants of the planner's modules.
            if module.split(".")[0] == "kintsugi":
                assert getattr(importlib.import_module(module), attribute) == name
            assert f":py:data:`{constant}`" in table[f"``{name}``"][1]


def test_a_schema_is_listed_where_it_is_defined(made_up):
    (made_up / "report.py").write_text(
        'SCHEMA = "kintsugi.made-up/1"\n'
        "# Readers still accept kintsugi.comment-only/1.\n"
        'HELP = "writes a kintsugi.mentioned/2 document"\n'
    )
    (made_up / "table.json").write_text('{"schema": "kintsugi.declared/3", "rows": []}\n')
    (made_up / "tests" / "test_report.py").write_text('OLD = "kintsugi.test-only/1"\n')
    assert generate.schemas() == [
        {"name": "kintsugi.declared/3", "constants": [], "files": ["kintsugi/table.json"]},
        {
            "name": "kintsugi.made-up/1",
            "constants": ["kintsugi.report.SCHEMA"],
            "files": ["kintsugi/report.py"],
        },
    ]


def test_pages_name_only_existing_schemas():
    names = defined_schemas()
    unknown = {
        (path.name, name) for path, text in pages() for name in unknown_schemas(text, names)
    }
    assert not sorted(unknown)


def test_reference_lists_the_exit_codes_the_code_names(reference):
    listed = {code["name"]: code for code in generate.exit_codes()}
    # The parity command of the launcher is the one utility command with named exit codes.
    for name in ("PARITY_DISAGREES", "PARITY_INCOMPLETE"):
        assert listed[f"kintsugi.cli.{name}"]["code"] == getattr(cli, name)
    section = sections(reference["commands.rst"])["Exit codes"]
    table = {cells[1]: cells for cells in rows(section)[1:]}
    assert set(table) == {f":py:data:`{name}`" for name in listed}
    for name, code in listed.items():
        module, _, attribute = name.rpartition(".")
        assert code["comment"].startswith("Exit code")
        if module.split(".")[0] == "kintsugi":
            assert getattr(importlib.import_module(module), attribute) == code["code"]
        assert table[f":py:data:`{name}`"][0] == f"``{code['code']}``"


def test_an_exit_code_is_a_constant_below_its_comment(made_up):
    (made_up / "tool.py").write_text(
        "# Exit codes of the check beyond success.\nFAILED, INCOMPLETE = 1, 3\n\nLIMIT = 4\n"
    )
    comment = "Exit codes of the check beyond success."
    assert generate.exit_codes() == [
        {"name": "kintsugi.tool.FAILED", "code": 1, "comment": comment},
        {"name": "kintsugi.tool.INCOMPLETE", "code": 3, "comment": comment},
    ]


def printed_options(text):
    """The option strings in the lines of ``--help`` output that introduce an option."""
    found = set()
    for line in OPTION_LINE.findall(COLOR.sub("", text)):
        invocation = re.split(r"\s{2,}", line)[0]
        found.update(part.split()[0] for part in invocation.split(", "))
    return found


def test_reference_lists_every_command_and_option(command_lines, reference, capsys):
    """Each command of each command line has a section of its own that lists exactly the
    options its ``--help`` prints, and each group of subcommands a ``--help`` prints is
    listed whole."""
    # A module is a command line when it runs as a program.
    modules = [
        module
        for module, path in expected_modules("kintsugi").items()
        if PROGRAM_GUARD.search(path.read_text(encoding="utf-8"))
    ]
    assert [line["module"] for line in command_lines] == modules
    programs = {line["module"]: line["commands"][0]["name"] for line in command_lines}
    entry_points = {line["commands"][0]["name"]: line["entry_point"] for line in command_lines}
    # The launcher is the console script of the package, and its mcp command is the server.
    script = re.search(
        r'^hipblaslt-kintsugi = "([\w.]+):(\w+)"$',
        (PACKAGE / "pyproject.toml").read_text(encoding="utf-8"),
        re.MULTILINE,
    )
    assert programs.pop("kintsugi.__main__") == "hipblaslt-kintsugi"
    assert entry_points["hipblaslt-kintsugi"] == f"{script[1]}.{script[2]}"
    assert programs.pop("kintsugi.mcp.__main__") == "hipblaslt-kintsugi mcp"
    assert entry_points["hipblaslt-kintsugi mcp"] == "kintsugi.mcp.server.main"
    for module, program in programs.items():
        assert re.fullmatch(rf"python3? -m {re.escape(module)}", program), module

    page = sections(reference["commands.rst"])
    served = set(entry_points)
    for line in command_lines:
        main = importlib.import_module(line["module"]).main
        program = line["commands"][0]["name"]
        names = {command["name"] for command in line["commands"]}
        for place, command in enumerate(line["commands"]):
            if place and command["name"] in served:
                continue  # the module that serves it lists it as a program of its own
            assert command["name"].startswith(program)
            capsys.readouterr()
            with pytest.raises(SystemExit) as done:
                main([*command["name"][len(program) :].split(), "--help"])
            assert done.value.code == 0
            text = capsys.readouterr().out
            printed = printed_options(text)
            listed = {flag for argument in command["arguments"] for flag in argument["flags"]}
            assert {"-h", "--help"} <= printed and listed == printed, command["name"]
            shown = {
                flag
                for cells in rows(page[command["name"]])[1:]
                for flag in OPTION_CELL.findall(cells[0])
            }
            assert shown == printed, command["name"]
            below = {name for name in names if name.startswith(command["name"] + " ")}
            groups = {
                f"{command['name']} {name}"
                for group in SUBCOMMANDS.findall(text)
                for name in group.split(",")
            }
            assert groups <= below and bool(groups) == bool(below), command["name"]
        assert f":py:mod:`{line['module']}`" in page[program]
        assert f":py:func:`{line['entry_point']}`" in page[program]


@pytest.fixture
def made_up_commands(tmp_path, monkeypatch):
    """Two made-up packages of command-line modules that the generator reads in place of
    the real ones. ``made_up_commands`` holds one that works and one that cannot be
    imported, ``made_up_broken`` one that fails while it builds its parser."""
    guard = '\n\nif __name__ == "__main__":\n    main()\n'
    sources = {
        "made_up_commands/works.py": (
            "import argparse\n\n\n"
            "def main(argv=None):\n"
            "    parser = argparse.ArgumentParser(description='A made-up command.')\n"
            "    parser.add_argument('--out', help='where to write')\n"
            "    parser.parse_args(argv)\n"
        ),
        "made_up_commands/absent.py": (
            "import a_module_that_is_not_installed\n\n\ndef main():\n    pass\n"
        ),
        "made_up_broken/broken.py": (
            "def main(argv=None):\n    raise RuntimeError('no parser')\n"
        ),
    }
    for name, text in sources.items():
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.with_name("__init__.py").write_text("")
        path.write_text(text + guard)
    packages = {name: tmp_path / name for name in ("made_up_commands", "made_up_broken")}
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(generate, "PACKAGES", packages)
    monkeypatch.setattr(generate, "HIPBLASLT", tmp_path)
    yield tmp_path
    for name in [name for name in sys.modules if name.split(".")[0] in packages]:
        del sys.modules[name]


def test_only_a_module_that_cannot_be_imported_may_be_skipped(made_up_commands):
    with pytest.raises(ImportError):
        generate.command_lines(["made_up_commands"])
    absent, works = generate.command_lines(["made_up_commands"], skip_unimportable=True)
    assert absent["module"] == "made_up_commands.absent" and "commands" not in absent
    assert "a_module_that_is_not_installed" in absent["error"]
    assert works["entry_point"] == "made_up_commands.works.main"
    (command,) = works["commands"]
    # A parser that names no program is named after its module, whatever program runs this.
    assert command["name"] == "python3 -m made_up_commands.works"
    assert command["usage"].startswith("usage: python3 -m made_up_commands.works ")
    assert [argument["flags"] for argument in command["arguments"]] == [
        ["-h", "--help"],
        ["--out"],
    ]
    with pytest.raises(RuntimeError, match="no parser"):
        generate.command_lines(["made_up_broken"], skip_unimportable=True)
    # Pages are written only when every module imports, unless the caller asks otherwise.
    with pytest.raises(ImportError, match="made_up_commands.absent"):
        generate.write(made_up_commands / "pages")
    assert not (made_up_commands / "pages").exists()
    assert generate.unimportable(["made_up_broken"]) == []


def test_reference_documents_every_module_and_export_list(reference):
    listed = generate.modules()
    for package in ROOTS:
        expected = list(expected_modules(package))
        assert listed[package] == expected
        for module in expected:
            assert f".. automodule:: {module}\n" in reference[f"api/{module}.rst"]
            assert f"   api/{module}\n" in reference["python-api.rst"]
    # The modules that define an export list, and the names in each, in both directions.
    defined = {}
    for module in expected_modules("kintsugi"):
        names = getattr(importlib.import_module(module), "__all__", None)
        if names is not None:
            defined[module] = set(names)
    exported = generate.exported_names(["kintsugi"])
    assert defined and {module: set(names) for module, names in exported.items()} == defined
    for names in exported.values():
        assert set(names.values()) <= set(listed["kintsugi"])
    for module, _, public in ALIASES:
        assert module.__name__ in listed["kintsugi"]
        assert defines(expected_modules("kintsugi")[module.__name__], public)


def test_an_export_list_is_read_from_the_source_or_refused(made_up):
    (made_up / "plain.py").write_text('__all__ = ["one", "two"]\n')
    (made_up / "annotated.py").write_text('__all__: list[str] = ["three"]\n')
    assert generate.exported_names() == {
        "kintsugi.annotated": {"three": "kintsugi.annotated"},
        "kintsugi.plain": {"one": "kintsugi.plain", "two": "kintsugi.plain"},
    }
    (made_up / "extended.py").write_text('__all__ = ["four"]\n__all__ += ["five"]\n')
    with pytest.raises(ValueError, match="kintsugi.extended"):
        generate.exported_names()


def test_the_generator_imports_only_the_standard_library():
    """The tests load the generator without Sphinx, and only the configuration names Sphinx."""
    allowed = {"generate.py": set(), "conf.py": {"sphinx"}}
    for path in sorted(generate.REFERENCE.glob("*.py")):
        imported = set()
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                imported.update(alias.name.partition(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                assert not node.level, path.name
                imported.add(node.module.partition(".")[0])
        assert imported - set(sys.stdlib_module_names) <= allowed[path.name], path.name


def test_the_page_states_the_build_and_what_it_needs():
    """``docs/api-reference.md`` gives the command that builds this project and names the
    packages that the documented modules import when they load."""
    page = (PACKAGE / "docs" / "api-reference.md").read_text(encoding="utf-8")
    source = generate.REFERENCE.relative_to(HIPBLASLT.parents[1]).as_posix()
    assert f"python3 -m sphinx -b html {source} \\ {source}/_build/html" in one_line(page)
    ignored = (generate.REFERENCE / ".gitignore").read_text(encoding="utf-8").split()
    assert {"_build/", "generated/"} <= set(ignored)
    required = generate.required_packages()
    assert required and all(f"`{name}`" in page for name in required), required


def test_write_replaces_the_pages_of_an_earlier_build(tmp_path, reference):
    stale = tmp_path / "api" / "kintsugi.removed.rst"
    stale.parent.mkdir()
    stale.write_text("removed\n")
    # Without the generator the planner's modules do not import, so the check is skipped.
    written = generate.write(tmp_path, skip_unimportable=True)
    assert not stale.exists()
    found = {
        path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("*") if path.is_file()
    }
    assert found == set(reference) == {path.relative_to(tmp_path).as_posix() for path in written}
    for name, text in reference.items():
        assert (tmp_path / name).read_text(encoding="utf-8") == text
    stamps = {path: path.stat().st_mtime_ns for path in written}
    generate.write(tmp_path, skip_unimportable=True)
    assert stamps == {path: path.stat().st_mtime_ns for path in written}


def defines(path, name):
    """Whether a module's source defines a function or a class of that name at its top level."""
    kinds = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    body = ast.parse(path.read_text(encoding="utf-8")).body
    return any(isinstance(node, kinds) and node.name == name for node in body)


def checkout_files():
    """The files of the Sphinx project in the checkout, each with the time it last changed."""
    return {
        path: path.stat().st_mtime_ns
        for path in generate.REFERENCE.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    }


@pytest.mark.slow
def test_sphinx_builds_the_reference(tmp_path):
    """The committed Sphinx project builds, writes nothing into the checkout, and its pages
    document every module and hold every list."""
    if importlib.util.find_spec("sphinx") is None:
        pytest.skip("requires Sphinx to build the reference")
    source, output = tmp_path / "source", tmp_path / "html"
    source.mkdir()
    shutil.copy(generate.REFERENCE / "index.rst", source)
    before = checkout_files()
    command = [sys.executable, "-m", "sphinx", "-b", "html", "-q"]
    command += ["-c", generate.REFERENCE, "-d", tmp_path / "doctrees", source, output]
    done = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=1800)
    assert done.returncode == 0, done.stderr
    assert checkout_files() == before
    assert (source / "generated" / "commands.rst").is_file()
    # autodoc and autosummary only warn about a module they cannot import. Warnings about
    # the markup of a docstring are not failures.
    assert "failed to import" not in done.stderr.lower(), done.stderr

    generated = output / "generated"
    assert (output / "index.html").is_file()
    # The landing page shows the logo and names the icon of the browser tab.
    landing = (output / "index.html").read_text(encoding="utf-8")
    for image in ("kintsugi-logo.svg", "favicon.ico"):
        assert f"_static/{image}" in landing and (output / "_static" / image).is_file(), image
    lists = {}
    for name in ("python-api", "commands", "mcp-tools", "environment", "schemas"):
        assert (generated / f"{name}.html").is_file(), name
        lists[name] = (generated / f"{name}.html").read_text(encoding="utf-8")
    assert all(tool["name"] in lists["mcp-tools"] for tool in TOOLS)
    assert all(prompt["name"] in lists["mcp-tools"] for prompt in PROMPTS)
    assert all(name in lists["environment"] for name in read_variables())
    assert all(name in lists["schemas"] for name in defined_schemas())
    # This process may lack the generator. The build mocks it, so its page has the launch
    # planner's command line in every case.
    for line in generate.command_lines(skip_unimportable=True):
        for command in line.get("commands", ()):
            assert command["name"] in lists["commands"], command["name"]
    for program in ("python3 -m tensilelite.Kintsugi", "python -m tensilelite.Kintsugi space"):
        assert program in lists["commands"], program
    assert "This build could not import" not in lists["commands"]

    # A failed import leaves the page of a module without the module's entry.
    modules = {**expected_modules("kintsugi"), **expected_modules("tensilelite.Kintsugi")}
    api = {}
    for module in modules:
        page = generated / "api" / f"{module}.html"
        assert page.is_file(), module
        api[module] = page.read_text(encoding="utf-8")
        assert f'id="module-{module}"' in api[module], module
    # The functions and classes that autodoc must show. They are the entry points, the
    # helpers with a public name, and each exported name on the page of its defining module.
    documented = [("kintsugi.cli", "main"), ("tensilelite.Kintsugi.structure", "plan_structure")]
    documented += [(module.__name__, public) for module, _, public in ALIASES]
    documented += [
        (definer, name)
        for names in generate.exported_names().values()
        for name, definer in names.items()
        if defines(modules[definer], name)
    ]
    for module, name in documented:
        assert f'id="{module}.{name}"' in api[module], (module, name)
