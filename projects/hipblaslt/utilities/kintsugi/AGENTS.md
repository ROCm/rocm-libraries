# Kintsugi

These rules apply to `utilities/kintsugi/` and `tensilelite/tensilelite/Kintsugi/` under
`projects/hipblaslt/`. Paths below are relative to `utilities/kintsugi/`.

## Comments and docstrings

- Comment only on a reason, constraint, unit, or source that the code leaves unclear.
- Start each docstring with one sentence that a hipBLASLt engineer can follow, then add only the
  details that callers need.
- Define a term at first use by stating the condition it describes. For "supported", explain
  when Kintsugi returns the `served` verdict.
- Ground every claim in code, a test, or a named source. Leave out guesses and run history.
- Fix or remove stale comments when you change the code they describe.

## Names

- Choose names that a GPU kernel engineer can understand without reading the design. Apply this
  rule to every name that users see, including record keys and values, verdict reasons, tool and
  flag names, lines of output, and terms in the docs.
- Use the established hipBLASLt, TensileLite, or BLAS term where one exists, such as
  transA/transB, data type, solution, kernel, logic file, and GSU. Do not invent terms or use
  metaphors.
- In hipblaslt-bench, `verify` checks numerical results. When you describe another check, say
  what was verified. For example, write "freeze verified" when the digest check passes. Do not
  use "certified", "validated", or "accuracy" for a model's forecast.
- Use one name for each thing throughout Kintsugi. The terms table in
  `docs/zero-shot/overview.md` lists the names.
- When you rename a key or value, use the new name on output and keep accepting the old name on
  input. Add a rule for the old name in `advisor/zeroshot/names.py` and nowhere else.

## Code

- Reuse existing functions, flags, and tables before adding new ones. When you rename an
  internal API, update its callers in the same change.
- Use the existing probes to check GPU capabilities. Never silently choose a GPU architecture.

## Tests

- For the utility suite, put `../tensilelite` on `PYTHONPATH` and run
  `python3 -m pytest -q kintsugi/tests` from `utilities/`.
- Run the planner suite from `tensilelite/` with
  `python3 -m pytest -q tensilelite/Kintsugi/tests`.
- If `rocisa`, `origami-score`, or the `origami` Python package is missing, pytest skips the
  tests that require it. Report the skip count.
- `docs/testing.md` describes the markers and the runner for both suites.
- `tests/test_cli.py` records the options of every `hipblaslt-kintsugi` command. Change its table
  when you add or remove a command or an option.

## Documentation

All Kintsugi documentation is in `docs/` of this package, the wiki that both parts of Kintsugi
share. `README.md` introduces Kintsugi and links to the wiki. The planner package keeps exactly
one documentation file, its `README.md`, which describes the planner in two or three sentences
and links to the wiki. The hipBLASLt Sphinx docs keep only the explanation of how hipBLASLt
replays a tuning overlay, in the offline tuning how-to. State each fact on one page and link to
it from the others.

### Reader and framing

The reader is a GPU library engineer who wants to use Kintsugi or change it. Do not explain
hipBLASLt, TensileLite, kernels, logic files, Origami, pytest, or Git, and do not define or
expand GEMM, MCP, YAML, JSON, CPU, or GPU. Write as you would in a README for a colleague, and
cut any sentence that this engineer would skip. `shared/mosaic` in this repository is a good
model.

In `README.md`, `docs/index.md`, `docs/overview.md`, and pull request descriptions, introduce
Kintsugi as an MCP server that lets an agent plan, build, and evaluate hipBLASLt kernel
libraries. Then describe the command-line tool for editing kernel parameters. Follow the same
order wherever another file, such as the planner's `README.md`, describes Kintsugi as a whole.

### Writing rules

These rules apply to `AGENTS.md`, the README files, every part of a wiki page, pull request
descriptions, commit messages, comments, and docstrings.

- Write complete sentences that have a subject, a verb, and a final period.
- In a table or a list, write a name or a value as a bare noun phrase without a final period.
- Use one form, sentences or noun phrases, throughout a column or a list.
- Vary sentence length, and join two short sentences when one fact explains or limits the other.
- Make the actor, such as the command or the server, the subject of the sentence.
- Keep colons out of running prose, and end the sentence before a code block, a table, or a
  list with a period.
- Use a list when a sentence would only enumerate items.
- Do not use bold or italics.
- Use only ASCII characters, and do not use hyphens, arrows, or three periods as punctuation.
- Name a section with a short noun phrase or "-ing" phrase in sentence case.
- Do not write a heading as a headline, a clause, or an instruction.
- Do not start a heading with an article, a number word, or a question word.
- Give a heading no trailing punctuation, and format it as code only when it is an identifier.
- Keep the form `Step N. Do the thing` for a runbook step.
- Name a table column with a noun.
- Leave out what goes stale, such as lists that a tool can print, counts, file indexes, and the
  status of a pull request.
- Keep a table of values only where a test compares it with the code.
- Leave out dates, run IDs, commit hashes, host names, and personal paths.
- Describe an experiment as a case study of what you built, measured, and learned.
- Report a result without framing it as a missed target.
- Start a page with its subject.
- Say that a page "describes", "explains", "lists", "covers", or "contains" its content.
- Use "is", "are", and "has" where they fit.
- State the facts without filler, praise, or a summary that repeats them.
- Use the serial comma and the present tense.
- Address the reader as "you", and write steps in the imperative.

### Wiki structure

The code, tests, and data files are the wiki's authoritative sources. Each hand-written page in
`docs/` covers one concept, procedure, design decision, or case study. `docs/index.md` groups
the pages by category and summarizes each page in one or two sentences. `--help` and the
generated reference list the commands, options, MCP tools, environment variables, and schemas,
and `docs/api-reference.md` explains how to generate the reference from the code.

### Updating the wiki

- Start at `docs/index.md`, use its summaries to find the page you need, and follow that page's
  links.
- When you change behavior, search `docs/` for the names you changed and update those pages in
  the same change.
- Add new information to the page that covers the topic, or create a page and list it in
  `docs/index.md`.
- Keep one topic per page, and split a page that grows past about 400 lines.
- Write each command exactly as you would run it, because the tests run some of them.
- Use `git log -- docs/` as the record of changes, because the wiki has no log page.

Run these checks before you commit changes to a page.

- Follow each link on the page and fix it if it fails to resolve.
- Check the page's claims against the code, and correct or remove any that no longer match.
- When you rewrite prose, keep the file name, the topic order, and every fact, number, command,
  and identifier.
- Make sure `docs/index.md` lists the page and that its summary is still accurate.
- Run the utility suite.

### Page format

- Use lowercase file names with hyphens and the `.md` extension, and omit front matter.
- Follow the H1 title with a short paragraph that introduces the subject.
- End the page with a "Related pages" section that links to the neighboring pages.
- Link pages with relative Markdown links, and use the title of the destination page or a short
  phrase that names it as the link text.
- Link code by a file path relative to the page, without line numbers, and keep every code link
  when you rewrite a page.
- Together, the zero-shot pages link to every module in `advisor/zeroshot`.
- Name the module once when you explain what its code does and why.

### Checks

The utility suite checks each page's format, links, and index entry, and it compares the
documented names, commands, and procedures with the code. `tests/test_wiki.py` also checks for
the following problems.

- Non-ASCII characters
- Hyphens and arrows used as punctuation
- Bold text and colons in prose
- Sentences of one or two words
- Headings that start with an article or a question word
- Opening sentences that describe the page

The suite cannot tell whether a GPU library engineer can follow a page, so reread what you change.
