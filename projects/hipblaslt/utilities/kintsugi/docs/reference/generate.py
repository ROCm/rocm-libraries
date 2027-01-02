# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The lists of the generated reference, read from Kintsugi's code.

Each list is a function that returns plain data. ``render`` turns the data into
reStructuredText pages and ``write`` saves them for the Sphinx project beside this file.
The tests compare the data with the code. Nothing here imports Sphinx.
"""

import argparse
import ast
import importlib
import inspect
import json
import os
import re
import sys
from pathlib import Path

REFERENCE = Path(__file__).resolve().parent
UTILITY = REFERENCE.parents[1]
HIPBLASLT = UTILITY.parents[1]
PLANNER = HIPBLASLT / "tensilelite" / "tensilelite" / "Kintsugi"
PACKAGES = {"kintsugi": UTILITY, "tensilelite.Kintsugi": PLANNER}

VARIABLE = re.compile(r"KINTSUGI_[A-Z][A-Z0-9_]*")
SCHEMA = re.compile(r"\bkintsugi\.[a-z][a-z-]*/[0-9]+\b")
EXIT_CODE_COMMENT = "# Exit code"
# Width of the usage lines, so that a page does not depend on the terminal that built it.
USAGE_COLUMNS = "100"

# TensileLite modules that import without the generator: the planner, which the reference
# documents, and the UID codec, which the utility imports at module level.
STANDALONE = {"Kintsugi", "SolutionIdGen"}

# One sentence or two for each environment variable. The names must equal the variables that
# ``environment_variables`` finds in the code.
ENVIRONMENT = {
    "KINTSUGI_BENCH": "The MCP server runs this hipblaslt-bench executable when --bench is not "
    "given. The default is the one on PATH.",
    "KINTSUGI_CACHE_DIR": "The advisor caches its index of logic files in this directory. The "
    "default is XDG_CACHE_HOME, or ~/.cache when that is unset.",
    "KINTSUGI_CHROMIUM": "The optional browser tests run this Chromium executable, or the "
    "browser that Playwright installed when the value is 1. They skip while the variable is "
    "unset.",
    "KINTSUGI_COVERAGE_CACHE": "Zero-shot builds keep their on-disk problem-type matrix in this "
    "directory (--coverage-cache).",
    "KINTSUGI_COVERAGE_JSON": "A coverage run of scripts/run-tests.sh writes its JSON report to "
    "this path.",
    "KINTSUGI_COVERAGE_XML": "A coverage run of scripts/run-tests.sh writes its report to this "
    "path as Cobertura XML, the format that Codecov reads.",
    "KINTSUGI_CPU_BUDGET": "The zero-shot builds of a server, or of the zero-shot driver, use "
    "at most this many CPUs together (--cpu-budget).",
    "KINTSUGI_DENY_PATHS": "A build that reads no existing logic must never read these "
    "additional colon-separated directories, such as earlier output trees.",
    "KINTSUGI_DEVICE_PROPERTIES": "The zero-shot scorer takes the device record of the target "
    "architecture from this JSON file of device records, in place of its reference record. The "
    "file must have exactly one record for that architecture.",
    "KINTSUGI_EVALUATION_METHODOLOGY": "The MCP server reads its own evaluation methodology "
    "from this JSON file in place of the shipped default (--evaluation-methodology).",
    "KINTSUGI_EVALUATION_OVERRIDES": "This JSON file contains the entries that the MCP server "
    "changes in its evaluation methodology (--evaluation-overrides).",
    "KINTSUGI_EVALUATION_ROOT": "The MCP evaluation tools may read results and datasets from "
    "these colon-separated directories (--evaluation-root).",
    "KINTSUGI_LOGIC_ROOT": "The MCP server searches this logic tree when --logic-root is not "
    "given. The default is the tree of the checkout.",
    "KINTSUGI_MX_WORKERS": "This many processes probe the MX cases of an architecture. The "
    "default is a third of the CPUs.",
    "KINTSUGI_NO_EXISTING_LOGIC": "Any value other than empty or 0 starts the MCP server so "
    "that it reads no existing logic (--no-existing-logic).",
    "KINTSUGI_OPERAND_BUDGET_BYTES": "The operands of a zero-shot size may use this much device "
    "memory, in bytes. The variable is required while the scorer reports no device memory.",
    "KINTSUGI_ROCISA": "This directory contains a built rocisa package. scripts/test-env.sh "
    "adds it to the import path, for a machine where rocisa is not installed.",
    "KINTSUGI_SCORER": "Kintsugi runs this origami-score executable, which is built from "
    "Origami's edit_delta scorer. The default is origami-score on PATH.",
    "KINTSUGI_TEST_NO_SKIP": "When the value is 1, a selected test that skips for a known test "
    "prerequisite fails. When the value is all, any skip fails.",
    "KINTSUGI_TEST_REQUIRE": "A test run stops unless it selects at least one test for each "
    "marker in this comma-separated list.",
    "KINTSUGI_TEST_STUB": "tests/parallel_harness.py sets this variable for the stub processes "
    "that it starts, and nothing else reads it.",
    "KINTSUGI_TEST_TIMEOUT": "Each suite that scripts/run-tests.sh runs has this time limit in "
    "seconds, which the groups of the suite share.",
    "KINTSUGI_TEST_WORKERS": "scripts/run-tests.sh starts this many pytest-xdist workers. With "
    "a value of 1 the tests run serially.",
    "KINTSUGI_UPDATE_GOLDENS": "When the value is 1, the tests that compare with recorded "
    "goldens and export lists rewrite the records.",
    "KINTSUGI_WORKER_MEMORY_MB": "A zero-shot build budgets this much memory, in MB, for each "
    "worker process when memory caps the CPU budget. The default is 512.",
    "KINTSUGI_WORK_DIR": "The MCP server uses this work directory when --work-dir is not "
    "given. The default is kintsugi-mcp.",
}


def _files(root, pattern="*.py", *, tests=False):
    """The files below ``root`` that match, without the utility's ``docs`` directory, which
    holds the pages and this reference."""
    for path in sorted(root.rglob(pattern)):
        parts = path.relative_to(root).parts[:-1]
        if (root, parts[:1]) != (UTILITY, ("docs",)) and (tests or "tests" not in parts):
            yield path


def _location(path):
    return path.relative_to(HIPBLASLT).as_posix()


def _sources(packages=None):
    """The modules of the packages as (dotted name, path), packages before their modules."""
    for package, root in PACKAGES.items():
        if packages is not None and package not in packages:
            continue
        found = []
        for path in _files(root):
            parts = path.relative_to(root).with_suffix("").parts
            if "scripts" in parts:
                continue
            if parts[-1] == "__init__":
                parts = parts[:-1]
            found.append((".".join((package, *parts)), path))
        yield from sorted(found)


def modules(packages=None):
    """The dotted name of every module the Python API documents, by package."""
    found = {package: [] for package in PACKAGES if packages is None or package in packages}
    for name, _ in _sources(packages):
        package = next(key for key in sorted(found, key=len, reverse=True) if name.startswith(key))
        found[package].append(name)
    return found


def unimportable(packages=None):
    """The documented modules that cannot be imported, as (dotted name, error).

    autodoc leaves the page of such a module empty, so a build calls this under its mocks
    and stops when a module is listed.
    """
    failed = []
    for module, _ in _sources(packages):
        try:
            importlib.import_module(module)
        except (Exception, SystemExit) as error:
            failed.append((module, f"{type(error).__name__}: {error}"))
    return failed


def required_packages():
    """The third-party packages that the modules of the two packages import when they load.

    A build imports every module, so it needs these installed. Counted are the import
    statements at the top level of a module. The standard library, the two packages and
    the modules that a build mocks are left out.
    """
    provided = {*sys.stdlib_module_names, "rocisa", *(name.split(".")[0] for name in PACKAGES)}
    found = set()
    for _, path in _sources():
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.Import):
                found.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and not node.level:
                found.add(node.module.split(".")[0])
    return sorted(found - provided)


def exported_names(packages=None):
    """The names each module lists in ``__all__``, each with the module that defines it.

    Read from the source. A package that loads its names on first use builds ``__all__`` from
    a table of name and defining module, and that table gives the module here. A list that
    cannot be read from the source is an error.
    """
    found = {}
    for module, path in _sources(packages):
        assigned = {}
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.Assign):
                targets, value = node.targets, node.value
            elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
                # A list that is extended in a second statement has no single value.
                targets = [node.target]
                value = None if isinstance(node, ast.AugAssign) else node.value
            else:
                continue
            for target in targets:
                if isinstance(target, ast.Name):
                    assigned[target.id] = value
        if "__all__" not in assigned:
            continue
        names = assigned["__all__"]
        try:
            if isinstance(names, ast.Call):
                table = ast.literal_eval(assigned[names.args[0].id])
                found[module] = {name: f"{module}.{table[name]}" for name in sorted(table)}
            else:
                found[module] = {name: module for name in sorted(ast.literal_eval(names))}
        except (ValueError, TypeError, KeyError, IndexError, AttributeError) as error:
            raise ValueError(f"cannot read __all__ of {module} from its source") from error
    return found


class _Built(BaseException):
    """Stops a command line where it would parse its arguments."""


def _parser(module, main):
    """The commands of the parser that the ``main`` of a command-line module builds.

    Each command line builds its parser inside the function that parses, so the parser is
    the one that function first asks to parse.
    """
    program = f"python3 -m {module.removesuffix('.__main__')}"
    built = []

    def construct(self, *args, **options):
        # argparse would name a parser without a program name after the program that runs
        # this build.
        if not args and options.get("prog") is None:
            options["prog"] = program
        original(self, *args, **options)

    def parse_args(self, args=None, namespace=None):
        built.append(self)
        raise _Built

    original, parse = argparse.ArgumentParser.__init__, argparse.ArgumentParser.parse_args
    argv, columns = sys.argv, os.environ.get("COLUMNS")
    argparse.ArgumentParser.__init__, argparse.ArgumentParser.parse_args = construct, parse_args
    sys.argv = [program]
    os.environ["COLUMNS"] = USAGE_COLUMNS
    try:
        try:
            main(*([[]] if inspect.signature(main).parameters else []))
        except _Built:
            pass
        if not built:
            raise ValueError(f"{module}: main() returned without parsing its arguments")
        return _commands(built[0])
    finally:
        argparse.ArgumentParser.__init__, argparse.ArgumentParser.parse_args = original, parse
        sys.argv = argv
        if columns is None:
            del os.environ["COLUMNS"]
        else:
            os.environ["COLUMNS"] = columns


def _argument(action):
    default = action.default
    value = action.metavar or (action.dest.upper() if action.option_strings else action.dest)
    if not isinstance(value, str):
        value = " ".join(value)
    return {
        "flags": list(action.option_strings),
        "value": value if action.nargs != 0 else None,
        "help": " ".join((action.help or "").split()),
        "required": bool(action.required),
        "choices": [str(choice) for choice in action.choices or ()],
        # A text default can come from the environment of the build, so only numbers are kept.
        "default": default if type(default) in (int, float) else None,
    }


def _commands(parser, summary=None):
    """One entry for the parser and one for each command below it, in the parser's order.

    The arguments of an entry are the ones ``--help`` prints for it, ``--help`` itself
    included. ``summary`` is the help the parent parser lists the command with, for a
    command that has no description of its own.
    """
    entry = {
        "name": parser.prog,
        "summary": " ".join((parser.description or summary or "").split()),
        "usage": parser.format_usage().strip(),
        "arguments": [],
    }
    found = [entry]
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            listed = {choice.dest: choice.help for choice in action._choices_actions}
            for name, child in action.choices.items():
                if child.prog not in {command["name"] for command in found}:  # not an alias
                    found.extend(_commands(child, listed.get(name)))
        else:
            entry["arguments"].append(_argument(action))
    return found


def _is_command_line(path):
    """Whether a module runs as a program: it tests ``__name__`` at module level."""
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.If) and isinstance(node.test, ast.Compare):
            names = [node.test.left, *node.test.comparators]
            if any(isinstance(name, ast.Name) and name.id == "__name__" for name in names):
                return True
    return False


def command_lines(packages=None, *, skip_unimportable=False):
    """Every command line of the packages, from the argparse parser its module builds.

    An entry holds the module, the function that builds the parser, and the commands: the
    program itself first, then each command below it, each with its usage and arguments.
    A module that cannot be imported is an error. With ``skip_unimportable`` it gives an
    entry with ``error`` in place of the commands, for a caller that has no generator. A
    module that imports and then fails to build its parser is an error either way.
    """
    found = []
    for module, path in _sources(packages):
        if not _is_command_line(path):
            continue
        try:
            main = importlib.import_module(module).main
        except ImportError as error:
            if not skip_unimportable:
                raise
            found.append({"module": module, "error": f"{type(error).__name__}: {error}"})
            continue
        found.append(
            {
                "module": module,
                "entry_point": f"{main.__module__}.{main.__qualname__}",
                "commands": _parser(module, main),
            }
        )
    return found


def _kind(schema):
    """A JSON schema's type in a few words."""
    if "enum" in schema:
        return "one of " + ", ".join(json.dumps(value) for value in schema["enum"])
    kind = schema.get("type", "any")
    if isinstance(kind, list):
        kind = " or ".join(kind)
    if kind == "array" and isinstance(schema.get("items"), dict):
        return f"array of {_kind(schema['items'])}"
    return kind


def mcp_tools():
    """The tools the MCP server lists, from its tool table, with each tool's arguments."""
    found = []
    for tool in importlib.import_module("kintsugi.mcp.tools").TOOLS:
        schema = tool["inputSchema"]
        required = set(schema.get("required", ()))
        found.append(
            {
                "name": tool["name"],
                "title": tool.get("title", ""),
                "description": tool["description"],
                "arguments": [
                    {
                        "name": name,
                        "kind": _kind(argument),
                        "required": name in required,
                        "description": argument.get("description", ""),
                    }
                    for name, argument in schema.get("properties", {}).items()
                ],
            }
        )
    return found


def mcp_prompts():
    """The prompts the MCP server lists, from its prompt table."""
    return [
        {
            "name": prompt["name"],
            "title": prompt.get("title", ""),
            "description": prompt["description"],
            "arguments": [
                {
                    "name": argument["name"],
                    "kind": "string",
                    "required": bool(argument.get("required")),
                    "description": argument.get("description", ""),
                }
                for argument in prompt.get("arguments", ())
            ],
        }
        for prompt in importlib.import_module("kintsugi.mcp.tools").PROMPTS
    ]


def environment_variables():
    """Every ``KINTSUGI_*`` variable the code reads, with what it does and the files that read it.

    A variable is read where a Python string is exactly its name, or where a shell script
    expands it. ``readers`` are the files outside the tests, or the test files when no other
    file reads the variable.
    """
    readers = {}
    for root in PACKAGES.values():
        for path in _files(root, tests=True):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    if VARIABLE.fullmatch(node.value):
                        readers.setdefault(node.value, set()).add(path)
        for path in _files(root, "*.sh", tests=True):
            text = path.read_text(encoding="utf-8")
            for name in re.findall(rf"\$\{{?({VARIABLE.pattern})", text):
                readers.setdefault(name, set()).add(path)
    found = []
    for name in sorted(readers):
        code = [path for path in readers[name] if "tests" not in path.relative_to(HIPBLASLT).parts]
        found.append(
            {
                "name": name,
                "description": ENVIRONMENT.get(name, ""),
                "readers": sorted(_location(path) for path in code or readers[name]),
            }
        )
    return found


def _declared_schema(path):
    """The schema that a JSON data file declares for itself, or None."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return None
    name = data.get("schema") if isinstance(data, dict) else None
    return name if isinstance(name, str) and SCHEMA.fullmatch(name) else None


def schemas():
    """Every ``kintsugi.<name>/<version>`` document schema the code defines.

    A schema is defined where a Python string outside the tests is exactly its name, or
    where a JSON data file declares it as its ``schema``. ``constants`` are the module
    constants bound to the name, which mark the modules that define the document. ``files``
    are the files that name the schema anywhere in their text. A name that the code only
    mentions, in a comment or inside a longer string, is not listed.
    """
    documented = {path: module for module, path in _sources()}
    defined, constants, named = set(), {}, {}
    for root in PACKAGES.values():
        for path in _files(root):
            text = path.read_text(encoding="utf-8")
            if not SCHEMA.search(text):
                continue
            tree = ast.parse(text)
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    if SCHEMA.fullmatch(node.value):
                        defined.add(node.value)
                        named.setdefault(node.value, set()).add(_location(path))
            for node in tree.body:
                value = getattr(node, "value", None)
                if isinstance(node, ast.Assign) and isinstance(value, ast.Constant):
                    if isinstance(value.value, str) and SCHEMA.fullmatch(value.value):
                        for target in node.targets:
                            if isinstance(target, ast.Name) and path in documented:
                                bound = constants.setdefault(value.value, [])
                                bound.append(f"{documented[path]}.{target.id}")
            for name in set(SCHEMA.findall(text)):
                named.setdefault(name, set()).add(_location(path))
        for path in _files(root, "*.json"):
            name = _declared_schema(path)
            if name is not None:
                defined.add(name)
                named.setdefault(name, set()).add(_location(path))
    return [
        {"name": name, "constants": constants.get(name, []), "files": sorted(named[name])}
        for name in sorted(defined)
    ]


def exit_codes():
    """The exit codes the code names as constants, each with the comment above it.

    A constant counts when its assignment is at module level, directly below a comment that
    starts with "Exit code". A command states its other codes in its parser's description or
    in the docstring of the function that returns them.
    """
    found = []
    for module, path in _sources():
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines()
        for node in ast.parse(text).body:
            if not isinstance(node, ast.Assign) or node.lineno < 2:
                continue
            comment = lines[node.lineno - 2].strip()
            if not comment.startswith(EXIT_CODE_COMMENT):
                continue
            target, value = node.targets[0], node.value
            names = target.elts if isinstance(target, ast.Tuple) else [target]
            values = value.elts if isinstance(value, ast.Tuple) else [value]
            for name, code in zip(names, values):
                if isinstance(name, ast.Name) and isinstance(code, ast.Constant):
                    found.append(
                        {
                            "name": f"{module}.{name.id}",
                            "code": code.value,
                            "comment": comment.lstrip("# "),
                        }
                    )
    return found


def mocked_imports():
    """The modules a build of the reference replaces with mocks.

    The kernel generator needs a built rocisa, so rocisa and every TensileLite module but
    the planner and the UID codec are mocked.
    """
    package = PLANNER.parent
    names = {path.stem for path in package.glob("*.py")}
    names |= {path.name for path in package.iterdir() if (path / "__init__.py").is_file()}
    names = {name for name in names - STANDALONE if not name.startswith("__")}
    return ["rocisa", *sorted(f"tensilelite.{name}" for name in names)]


# Pages ------------------------------------------------------------------------------------


def _text(value):
    """Plain text as reStructuredText: one line, with the markup characters escaped."""
    return re.sub(r"([\\*`|_])", r"\\\1", " ".join(str(value).split()))


def _literal(value):
    return f"``{value}``"


def _title(text, mark="="):
    return [text, mark * len(text), ""]


def _table(header, rows, widths):
    lines = [".. list-table::", "   :header-rows: 1", f"   :widths: {widths}", ""]
    for row in (header, *rows):
        for place, cell in enumerate(row):
            lines.append(f"   {'* -' if place == 0 else '  -'} {cell}".rstrip())
    return [*lines, ""]


def _block(text):
    return [".. code-block:: text", "", *(f"   {line}" for line in text.splitlines()), ""]


def _reference(location, documented):
    """A link to the module of a file, or the file's path when the reference has no page of it."""
    module = documented.get(location)
    return f":py:mod:`{module}`" if module else _literal(location)


def _argument_cells(argument):
    value = f" {argument['value']}" if argument["value"] else ""
    if argument["flags"]:
        name = ", ".join(_literal(f"{flag}{value}") for flag in argument["flags"])
    else:
        name = _literal(argument["value"])
    notes = [_text(argument["help"])] if argument["help"] else []
    if argument["choices"]:
        choices = ", ".join(_literal(choice) for choice in argument["choices"])
        notes.append(f"One of {choices}.")
    if argument["default"] is not None:
        notes.append(f"Default {_literal(argument['default'])}.")
    if argument["required"]:
        notes.append("Required.")
    return name, " ".join(notes)


def _commands_page(lines, codes):
    page = _title("Commands")
    page += [
        "Each command line of Kintsugi is listed here as the argparse parser of its module "
        "defines it.",
        "",
    ]
    programs = {line["commands"][0]["name"] for line in lines if "commands" in line}
    for line in lines:
        if "error" in line:
            page += _title(line["module"], "-")
            page += [
                f"This build could not import :py:mod:`{line['module']}` "
                f"({_text(line['error'])}), so its command line is missing here.",
                "",
            ]
            continue
        for place, command in enumerate(line["commands"]):
            if place and command["name"] in programs:
                continue  # a command another module serves has its own section
            page += _title(command["name"], "~" if place else "-")
            if not place:
                page += [
                    f"This is the command line of the module :py:mod:`{line['module']}`, and "
                    f":py:func:`{line['entry_point']}` builds its parser.",
                    "",
                ]
            if command["summary"]:
                page += [_text(command["summary"]), ""]
            page += _block(command["usage"])
            rows = [_argument_cells(argument) for argument in command["arguments"]]
            if rows:
                page += _table(("Argument", "Meaning"), rows, "35 65")
    page += _title("Exit codes", "-")
    page += [
        "The table lists the exit codes that the code defines as constants. If a command "
        "documents other exit codes, look for them in its description above or in the "
        "docstring of the function that builds its parser.",
        "",
    ]
    rows = [
        (_literal(code["code"]), f":py:data:`{code['name']}`", _text(code["comment"]))
        for code in codes
    ]
    if rows:
        page += _table(("Code", "Constant", "Comment in the code"), rows, "10 45 45")
    return page


def _arguments_table(arguments):
    rows = [
        (
            _literal(argument["name"]),
            _text(argument["kind"]) + (", required" if argument["required"] else ""),
            _text(argument["description"]),
        )
        for argument in arguments
    ]
    return _table(("Argument", "Type", "Meaning"), rows, "25 20 55") if rows else []


def _tools_page(tools, prompts):
    page = _title("MCP tools")
    page += [
        "The Kintsugi MCP server lists these tools and prompts to a client. They come from "
        "the tables of :py:mod:`kintsugi.mcp.tools`.",
        "",
    ]
    for heading, entries in (("Tools", tools), ("Prompts", prompts)):
        page += _title(heading, "-")
        for entry in entries:
            page += _title(entry["name"], "~")
            if entry["title"]:
                page += [f"{_text(entry['title'])}.", ""]
            page += [_text(entry["description"]), ""]
            page += _arguments_table(entry["arguments"])
    return page


def _environment_page(variables, documented):
    page = _title("Environment variables")
    page += [
        "The table lists every ``KINTSUGI_*`` variable that Kintsugi's code and scripts read. "
        "The names and the readers come from the code, while the effect of each variable is "
        "described by hand in the generator of this reference.",
        "",
    ]
    rows = [
        (
            _literal(variable["name"]),
            _text(variable["description"]),
            ", ".join(_reference(reader, documented) for reader in variable["readers"]),
        )
        for variable in variables
    ]
    return page + _table(("Variable", "Effect", "Readers"), rows, "25 45 30")


def _schemas_page(found, documented):
    page = _title("Document schemas")
    page += [
        "The table lists every ``kintsugi.<name>/<version>`` schema that the code or one of "
        "its JSON data files defines. A constant marks the module that defines the document, "
        "and the page of that module describes it.",
        "",
    ]
    rows = [
        (
            _literal(schema["name"]),
            ", ".join(f":py:data:`{constant}`" for constant in schema["constants"]),
            ", ".join(_reference(location, documented) for location in schema["files"]),
        )
        for schema in found
    ]
    return page + _table(("Schema", "Constant", "Files"), rows, "25 35 40")


def _api_pages(found, exports):
    """The overview of the Python API and one page for each module."""
    overview = _title("Python API")
    overview += [
        "The modules of the two Kintsugi packages are documented here from their docstrings "
        "and signatures.",
        "",
    ]
    names = [name for package in found.values() for name in package]
    packages = sorted(
        {name for name in names if any(other.startswith(name + ".") for other in names)}
    )
    for package in packages:
        overview += _title(package, "-")
        overview += [".. autosummary::", "   :nosignatures:", "", f"   {package}"]
        overview += [
            f"   {name}" for name in names if name.rpartition(".")[0] == package
        ]
        overview.append("")
    overview += [".. toctree::", "   :hidden:", "", *(f"   api/{name}" for name in names), ""]
    pages = {"python-api.rst": overview}
    for name in names:
        page = [*_title(name), f".. automodule:: {name}"]
        listed = exports.get(name, {})
        if any(module != name for module in listed.values()):
            # The names are documented with the modules that define them.
            page += ["   :no-members:", ""]
            page += _title("Exported names", "-")
            page += [
                f"- {_literal(export)}: :py:obj:`{module}.{export}`"
                for export, module in listed.items()
            ]
        pages[f"api/{name}.rst"] = [*page, ""]
    return pages


def render(packages=None, *, skip_unimportable=False):
    """The pages of the reference as text, by path below the directory that holds them.

    ``packages`` limits the Python API and the commands to those packages. The MCP tools
    are the utility's, so their page needs ``kintsugi`` among them. ``skip_unimportable``
    is the option of ``command_lines``.
    """
    documented = {_location(path): module for module, path in _sources()}
    pages = _api_pages(modules(packages), exported_names(packages))
    pages["commands.rst"] = _commands_page(
        command_lines(packages, skip_unimportable=skip_unimportable), exit_codes()
    )
    if packages is None or "kintsugi" in packages:
        pages["mcp-tools.rst"] = _tools_page(mcp_tools(), mcp_prompts())
    pages["environment.rst"] = _environment_page(environment_variables(), documented)
    pages["schemas.rst"] = _schemas_page(schemas(), documented)
    return {name: "\n".join(lines).rstrip() + "\n" for name, lines in pages.items()}


def write(directory, *, skip_unimportable=False):
    """Write the pages below ``directory`` and remove the pages of an earlier build.

    Every documented module and every command-line module must import, so that no page of
    the reference is empty. A module that does not is an ImportError that names it. With
    ``skip_unimportable`` the pages are written without that check, for a caller that has
    no generator and does not build them. A page whose text is unchanged is left alone, so
    Sphinx reads only what changed.
    """
    directory = Path(directory)
    if not skip_unimportable:
        failed = unimportable()
        if failed:
            listed = "; ".join(f"{module} ({error})" for module, error in failed)
            raise ImportError(f"The reference cannot document these modules: {listed}")
    pages = render(skip_unimportable=skip_unimportable)
    for stale in directory.rglob("*.rst") if directory.is_dir() else ():
        if stale.relative_to(directory).as_posix() not in pages:
            stale.unlink()
    for name, text in pages.items():
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.is_file() or path.read_text(encoding="utf-8") != text:
            path.write_text(text, encoding="utf-8")
    return sorted(directory / name for name in pages)
