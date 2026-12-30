# API reference

Kintsugi generates the API reference from the code because complete lists maintained by hand in
the docs would go out of date. The docs cover how Kintsugi works and mention an entry only
where they explain it. The generated files are not checked in. Build the reference from your
checkout so that the lists match your version of the code.

## Contents

| Part | Contents | Source |
| --- | --- | --- |
| Python API | Every module in `kintsugi` and `tensilelite.Kintsugi`, with its functions, classes, signatures, and docstrings | The modules themselves, through Sphinx autodoc |
| Commands | Usage and options for every command line and subcommand | The argparse parser that each command-line module builds |
| MCP tools | Every MCP tool and prompt, with its description and arguments | The tool and prompt tables in [`mcp/tools.py`](../mcp/tools.py) |
| Environment variables | Every `KINTSUGI_*` variable, with its effect and the files that read it | The Python and shell sources that read a variable |
| Document schemas | Every `kintsugi.<name>/<version>` schema defined in the code, the module constants bound to it, and the files that reference it | The Python sources and any JSON data files that declare a schema |
| Exit codes | Exit codes defined as constants | The modules that define those constants |

You write the description of each environment variable by hand in
[`generate.py`](reference/generate.py), while the build generates the rest of the reference.

For documented exit codes without named constants, check the command's description on the
Commands page or its entry point's docstring.

The Commands page covers every module that you can run as a program.

- `hipblaslt-kintsugi` and its `mcp` server
- `python3 -m tensilelite.Kintsugi` and the planner's `space` commands
- Zero-shot modules with their own command lines

## Building the reference

The build needs Python 3.10 or later, Sphinx, NumPy, and PyYAML. It imports every Kintsugi
module to read its docstrings, and those modules import NumPy (`numpy`) and PyYAML (`yaml`) when
they load. Run the build from the repository root.

```sh
python3 -m pip install sphinx numpy pyyaml
python3 -m sphinx -b html projects/hipblaslt/utilities/kintsugi/docs/reference \
    projects/hipblaslt/utilities/kintsugi/docs/reference/_build/html
```

Open `projects/hipblaslt/utilities/kintsugi/docs/reference/_build/html/index.html` when the
build finishes. The build writes the page sources to `generated` alongside `_build`, and Git
ignores both directories.

Do not run the build from `utilities/kintsugi` because the local `queue.py` shadows Python's
standard `queue` module.

If a newer Sphinx release behaves differently, use the version pinned for the reference build in
the [Kintsugi CI workflow](../../../../../.github/workflows/component-ci-kintsugi.yml). For an
environment used only to build documentation, install the pinned ROCm documentation dependencies
from [`reference/sphinx/requirements.txt`](reference/sphinx/requirements.txt). They include
Sphinx, NumPy, and PyYAML.

## Imports during a build

The build imports both packages to read their docstrings and inspect their argument parsers.
During the build, mocks replace the kernel generator's own modules. The planner modules are
imported with those mocks in place, and none of them runs the generator at import time. You can
therefore build the reference without a compiled copy of `rocisa`, a ROCm compiler, or a GPU.

A successful build always produces a complete reference. If the build cannot import a module
from either package (for example, because NumPy is missing), it reports the module name and the
import error, then stops without writing a partial reference.

The build warns about invalid reStructuredText in docstrings but still succeeds.

## Completeness checks

The functions in [`reference/generate.py`](reference/generate.py) read the code and return each
list in the reference as plain data. At the start of a build, the Sphinx project in the same
directory turns the data into pages. The tests call the functions in `generate.py` directly,
without Sphinx.

In both the utility and planner test suites, `tests/test_readme.py` derives the expected entries
from the code without using `generate.py`, then compares them with the generated lists. The
tests require an exact match in each of these categories.

- MCP tools listed by the server
- Environment variables read by the code
- Schemas defined in the code
- Modules in both packages
- Export lists
- Options printed by each command's `--help`

The tests also check that every MCP tool, environment variable, and schema mentioned in a README
file or a page under `docs/` exists in the code.

One test builds the reference with Sphinx in a temporary directory and checks that each module
has a page. It fails if autodoc cannot import a module and is skipped if Sphinx is not
installed.

Each build regenerates the lists from the code, but you maintain the environment variable
descriptions by hand. For each new variable, add one line to the `ENVIRONMENT` table in
`generate.py` explaining what the variable does. If you remove a variable, delete its line. A
test fails unless the table lists exactly the variables that the code reads.

Update the description whenever you change a variable's behavior or default value. A test
compares the description with the code only if the default is a named constant.

## Listing commands and tools without a build

- `hipblaslt-kintsugi --help` prints the commands, and `hipblaslt-kintsugi COMMAND --help`
  prints the options for the specified command. From a checkout, `python3 -m kintsugi` takes the
  same arguments.
- `python3 -m tensilelite.Kintsugi --help` and `python3 -m tensilelite.Kintsugi space --help`
  print the planner's arguments and commands.
- The MCP server responds to a client's `tools/list` request with the list of tools and their
  arguments.

## Related pages

- [Kintsugi components and architecture](overview.md)
- [MCP server and its tools](mcp-server.md)
- [Planner overview](planner/overview.md)
- [Running the test suites](testing.md)
