# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Compare the generated reference and the guide with the package they describe.

The utility's ``docs/reference/generate.py`` builds the lists of the reference. This suite
runs without the utility on the import path, so the generator is loaded from its file.
"""

import ast
import importlib
import importlib.util
import re
import sys
from pathlib import Path

import pytest

from .. import __all__ as planner_names
from ..space import __all__ as space_names
from .conftest import requires_generator

PACKAGE = Path(__file__).resolve().parents[1]
GUIDE = PACKAGE / "README.md"
DOCS = PACKAGE.parents[2] / "utilities" / "kintsugi" / "docs"
GENERATOR = DOCS / "reference" / "generate.py"
# The planner page that holds the quick start and the import example.
OVERVIEW = DOCS / "planner" / "overview.md"
PLANNER = "tensilelite.Kintsugi"
# argparse indents the line that introduces an option by two spaces.
OPTION_LINE = re.compile(r"^  (-\S.*)$", re.MULTILINE)
OPTION_CELL = re.compile(r"``(-[^`\s]+)")
SUBCOMMANDS = re.compile(r"\{([^}]*)\}\s+\.\.\.")
PROGRAM_GUARD = re.compile(r"^if __name__ == [\"']__main__[\"']:", re.MULTILINE)
EXPORT_LIST = re.compile(r"^__all__\b", re.MULTILINE)
COLOR = re.compile(r"\x1b\[[0-9;]*m")
LINK = re.compile(r"\]\(([^)#\s]+)(?:#[^)\s]*)?\)")


def _generator():
    spec = importlib.util.spec_from_file_location("kintsugi_reference", GENERATOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


generate = _generator()


def expected_modules():
    """The modules of the package with their files, found without the generator."""
    found = {}
    for path in PACKAGE.rglob("*.py"):
        parts = path.relative_to(PACKAGE).with_suffix("").parts
        if "tests" not in parts:
            found[".".join((PLANNER, *(part for part in parts if part != "__init__")))] = path
    return dict(sorted(found.items()))


def defines(path, name):
    """Whether a module's source defines a function or a class of that name at its top level."""
    kinds = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    body = ast.parse(path.read_text(encoding="utf-8")).body
    return any(isinstance(node, kinds) and node.name == name for node in body)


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


def test_reference_documents_every_module():
    assert generate.modules([PLANNER])[PLANNER] == list(expected_modules())


def test_reference_lists_every_exported_name():
    """The reference has an export list for exactly the modules that define one. Each name
    the two packages export is listed with a module the reference documents, and the
    package's page links the name to that module."""
    exported = generate.exported_names([PLANNER])
    binds = {
        module
        for module, path in expected_modules().items()
        if EXPORT_LIST.search(path.read_text(encoding="utf-8"))
    }
    assert set(exported) == binds
    assert set(exported[PLANNER]) == set(planner_names)
    assert set(exported[f"{PLANNER}.space"]) == set(space_names)
    documented = generate.modules([PLANNER])[PLANNER]
    pages = generate.render([PLANNER], skip_unimportable=True)
    for module, names in exported.items():
        assert module in documented and set(names.values()) <= set(documented)
        for name, definer in names.items():
            if definer != module:
                assert f"``{name}``: :py:obj:`{definer}.{name}`" in pages[f"api/{module}.rst"]
    for module in documented:
        assert f".. automodule:: {module}\n" in pages[f"api/{module}.rst"]
        assert f"   api/{module}\n" in pages["python-api.rst"]


def test_export_lists_are_the_ones_the_modules_define():
    """The export lists of the reference and the ``__all__`` of the imported modules are
    the same, in both directions, and each name is the object its defining module holds."""
    requires_generator()
    exported = generate.exported_names([PLANNER])
    defined = {}
    for module in expected_modules():
        names = getattr(importlib.import_module(module), "__all__", None)
        if names is not None:
            defined[module] = set(names)
    assert {module: set(names) for module, names in exported.items()} == defined
    for module, names in exported.items():
        package = importlib.import_module(module)
        for name, definer in names.items():
            assert getattr(importlib.import_module(definer), name) is getattr(package, name)


def test_each_public_name_of_a_helper_is_in_a_documented_module():
    requires_generator()
    from .test_public_names import ALIASES

    documented = generate.modules([PLANNER])[PLANNER]
    for module, _, public in ALIASES:
        assert module.__name__ in documented
        assert defines(expected_modules()[module.__name__], public)


def test_each_schema_constant_holds_its_schema():
    """A constant of this package that the reference names for a schema is bound to it."""
    requires_generator()
    checked = set()
    for schema in generate.schemas():
        for constant in schema["constants"]:
            module, _, attribute = constant.rpartition(".")
            if module.split(".")[0] == "tensilelite":
                assert getattr(importlib.import_module(module), attribute) == schema["name"]
                checked.add(schema["name"])
    assert "kintsugi.structure/1" in checked


def test_reference_and_page_state_the_parity_exit_codes():
    from ..space import __main__ as command

    listed = {code["name"]: code["code"] for code in generate.exit_codes()}
    module = f"{PLANNER}.space.__main__"
    assert listed[f"{module}.DISAGREES"] == command.DISAGREES
    assert listed[f"{module}.INCOMPLETE"] == command.INCOMPLETE
    page = (DOCS / "planner" / "parameter-space.md").read_text(encoding="utf-8")
    text = " ".join(page.split())
    assert f"with {command.DISAGREES} on a disagreement" in text
    assert f"with {command.INCOMPLETE} when the measurement is incomplete" in text


def printed_options(text):
    """The option strings in the lines of ``--help`` output that introduce an option."""
    found = set()
    for line in OPTION_LINE.findall(COLOR.sub("", text)):
        invocation = re.split(r"\s{2,}", line)[0]
        found.update(part.split()[0] for part in invocation.split(", "))
    return found


def check_commands(line, help_of, page):
    """Each command of a command line has a section of its own that lists exactly the
    options its ``--help`` prints, and each group of subcommands a ``--help`` prints is
    listed whole."""
    program = line["commands"][0]["name"]
    names = {command["name"] for command in line["commands"]}
    for command in line["commands"]:
        assert command["name"].startswith(program)
        text = help_of(command["name"][len(program) :].split())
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


def command_line(module, **options):
    (line,) = (
        line for line in generate.command_lines([PLANNER], **options) if line["module"] == module
    )
    return line


def test_reference_lists_every_space_command_and_option(capsys):
    from ..space.__main__ import main

    def help_of(words):
        capsys.readouterr()
        with pytest.raises(SystemExit) as done:
            main([*words, "--help"])
        assert done.value.code == 0
        return capsys.readouterr().out

    # The command lines of the package are its modules that run as programs. Without the
    # generator the launch planner's module does not import, and its parser is skipped.
    lines = generate.command_lines([PLANNER], skip_unimportable=True)
    modules = [
        module
        for module, path in expected_modules().items()
        if PROGRAM_GUARD.search(path.read_text(encoding="utf-8"))
    ]
    assert modules == [f"{PLANNER}.__main__", f"{PLANNER}.space.__main__"]
    assert [line["module"] for line in lines] == modules
    line = lines[1]
    assert line["commands"][0]["name"] == f"python -m {PLANNER} space"
    assert line["entry_point"] == f"{PLANNER}.space.__main__.main"
    assert len(line["commands"]) > 1
    page = sections(generate.render([PLANNER], skip_unimportable=True)["commands.rst"])
    check_commands(line, help_of, page)


def test_reference_lists_the_launch_planner_command(capsys, monkeypatch):
    requires_generator()
    from ..__main__ import main

    def help_of(words):
        monkeypatch.setattr(sys, "argv", ["planner", *words, "--help"])
        capsys.readouterr()
        with pytest.raises(SystemExit) as done:
            main()
        assert done.value.code == 0
        return capsys.readouterr().out

    line = command_line(f"{PLANNER}.__main__")
    # The parser names no program, so the reference names it after the module.
    assert [command["name"] for command in line["commands"]] == [f"python3 -m {PLANNER}"]
    assert line["entry_point"] == f"{PLANNER}.__main__.main"
    check_commands(line, help_of, sections(generate.render([PLANNER])["commands.rst"]))


def unknown_names(text):
    """The schemas and the environment variables a text names that the code does not have."""
    schemas = {schema["name"] for schema in generate.schemas()}
    variables = {variable["name"] for variable in generate.environment_variables()}
    named = set(generate.SCHEMA.findall(text)) | set(generate.VARIABLE.findall(text))
    return named - schemas - variables


def test_guide_names_only_what_the_code_defines():
    """The guide and the planner pages import exported names, and the overview page shows an
    import. The guide names schemas and variables the code has and links files that exist.
    It is a pointer to the pages, so it links the overview and shows no command or table."""
    for path in [GUIDE, *sorted((DOCS / "planner").glob("*.md"))]:
        text = path.read_text(encoding="utf-8")
        for imported in re.findall(rf"from {re.escape(PLANNER)} import ([\w, ]+)", text):
            assert set(imported.replace(",", " ").split()) <= set(planner_names), path.name
    assert f"from {PLANNER} import " in OVERVIEW.read_text(encoding="utf-8")
    text = GUIDE.read_text(encoding="utf-8")
    assert not sorted(unknown_names(text))
    links = [link for link in LINK.findall(text) if "://" not in link]
    assert links and all((GUIDE.parent / link).exists() for link in links)
    assert OVERVIEW in {(GUIDE.parent / link).resolve() for link in links}
    assert "```" not in text and not re.search(r"^\|", text, re.MULTILINE)


def test_the_guide_check_rejects_names_that_do_not_exist():
    text = (
        "A `kintsugi.candidates/1` plan and a `kintsugi.missing/1` one, with "
        "`KINTSUGI_UPDATE_GOLDENS` or KINTSUGI_MISSING set."
    )
    # Lower case, because the reference takes a string that is exactly a variable name for a read.
    found = {name.lower() for name in unknown_names(text)}
    assert found == {"kintsugi.missing/1", "kintsugi_missing"}
