# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Check every page of the wiki against the wiki's own rules in ``AGENTS.md``.

The rules are the page format, a row in the index, links that resolve and the writing rules
that a program can check. ``test_zero_shot_docs.py`` checks the zero-shot pages against the
code, ``test_readme.py`` the names the pages use and ``test_cli.py`` their command lines.
"""

import re
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[1]
REPOSITORY = PACKAGE.parents[3]
DOCS = PACKAGE / "docs"
INDEX = DOCS / "index.md"
# docs/reference is the Sphinx project of the generated reference. It holds no page.
PAGES = sorted(
    path for path in DOCS.rglob("*.md") if path.relative_to(DOCS).parts[0] != "reference"
)
ENTRIES = [PACKAGE / "README.md", PACKAGE / "AGENTS.md"]
PLANNER_GUIDE = PACKAGE.parents[1] / "tensilelite" / "tensilelite" / "Kintsugi" / "README.md"
# Every file the writing rules of AGENTS.md are checked on.
WRITTEN = [*PAGES, *ENTRIES, PLANNER_GUIDE]

FENCE = re.compile(r"\s*(`{3,}|~{3,})(.*)")
LINK = re.compile(r"\]\(([^)\s]+)\)")
DEFINITION = re.compile(r"\[[^\]]+\]: (\S+)")
# The start of a line that begins no paragraph. It is white space, a heading, a list item, a
# table row, a quote, a fence or HTML.
BLOCK = re.compile(r"\s|#|[-*+] |\d+[.)] |\||>|`{3}|~{3}|<")

# An image that HTML shows, by the path in its ``src`` or ``srcset``.
IMAGE = re.compile(r'\bsrc(?:set)?="([^"\s]+)"')
# The tag that opens an HTML block, such as the logo and the title that open the README.
HTML_BLOCK = re.compile(r"<(?:p|div|picture|h[1-6])\b")

# The writing rules of AGENTS.md that need no judgment.
ITEM = re.compile(r"\s*(?:[-*+]|\d+[.)])\s+")
RULE_ROW = re.compile(r"\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?")
LINK_TEXT = re.compile(r"\[([^\]]*)\](?:\([^)\s]*\)|\[[^\]]*\])")
ABBREVIATIONS = ("e.g.", "i.e.", "etc.", "vs.")
SENTENCE_END = re.compile(r"(?<=[.!?])[\"')]*\s+(?=[A-Z\[(\"'])")
WORD = re.compile(r"[A-Za-z0-9][\w'/.-]*")
# A hyphen or two between spaces, an arrow or three full stops stand in for a character that
# the rules ban.
STAND_IN = re.compile(r"(?<=\S) --? (?=\S)|->|=>|<-|\.\.\.")
BOLD = re.compile(r"\*\*|(?<![\w_])__[^_\s][^_]*__(?![\w_])")
COLON = re.compile(r":(?=\s|$)")
NARRATION = re.compile(
    r"\bThis (?:page|section|document|guide|wiki) (?:says|shows|lists|covers|describes|explains"
    r"|introduces|gives|states|is for|names|holds|records|reports|documents|presents|defines)\b"
    r"|\bIt is for (?:anyone|those|people|engineers)\b|\bRead it first\b"
)
HEADING_START = re.compile(
    r"(?:The|A|An|How|What|Why|When|Where|Which|Who|One|Two|Three|Four|Five|Six) "
)
STEP = re.compile(r"Step \d+\. \S")


def name(path):
    return path.relative_to(PACKAGE).as_posix()


def prose(path):
    """A page's lines outside code blocks, with inline code removed from all but headings."""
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
            lines.append(line if line.startswith("#") else re.sub(r"`[^`]*`", "", line))
    return lines


def anchors(path):
    """The anchors GitHub gives the headings of a page."""
    found = set()
    for line in prose(path):
        if line.startswith("#"):
            plain = re.sub(r"[`*]", "", line.lstrip("#")).strip().lower()
            anchor = re.sub(r"[^\w\- ]", "", plain).replace(" ", "-")
            unique, repeat = anchor, 0
            while unique in found:  # GitHub numbers a repeated heading
                repeat += 1
                unique = f"{anchor}-{repeat}"
            found.add(unique)
    return found


def links(path, lines=None):
    """``(target, file, fragment)`` of each link in the lines of a page that is no URL. A link
    is written inline, as the definition of a label or as the image of an HTML tag."""
    lines = prose(path) if lines is None else lines
    written = LINK.findall("\n".join(lines)) + IMAGE.findall("\n".join(lines))
    written += [label[1] for line in lines if (label := DEFINITION.fullmatch(line))]
    found = []
    for target in written:
        if "://" not in target:
            file, _, fragment = target.partition("#")
            found.append((target, (path.parent / file).resolve() if file else path, fragment))
    return found


def checked_out(path):
    """Whether the tree of the repository that holds ``path`` is checked out. A sparse
    checkout can leave out a tree that a page links, such as ``.github``."""
    parts = path.relative_to(REPOSITORY).parts
    return REPOSITORY.joinpath(*parts[: 2 if parts[0] in ("projects", "shared") else 1]).exists()


def catalog():
    """The index as ``{file: summary}``. A file is one that the first cell of a table row
    links, and its summary is the text of the second cell."""
    found = {}
    for line in prose(INDEX):
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if line.startswith("|") and len(cells) > 1:
            for _, linked, _ in links(INDEX, [cells[0]]):
                found[linked] = cells[1]
    return found


def blocks(lines):
    """``(kind, text)`` of each heading, paragraph, list item and table cell in the lines of a
    page that are outside code blocks. Inline code reads as the word ``Code``, and a link as
    the text it shows. An HTML block is markup and no prose, so it is left out. It runs from
    a tag that opens a line outside a paragraph to the next blank line."""
    found, open_block, markup = [], None, False
    for line in lines:
        text = line.strip()
        if text.startswith(">"):
            text = text.lstrip("> ")
        if not text or DEFINITION.fullmatch(text):
            open_block, markup = None, False
            continue
        if markup or (open_block is None and HTML_BLOCK.match(text)):
            markup = True
            continue
        text = LINK_TEXT.sub(r"\1", re.sub(r"`[^`]*`", "Code", text))
        if line.startswith("#"):
            found.append(("heading", text.lstrip("#").strip()))
            open_block = None
        elif text.startswith("|"):
            if not RULE_ROW.fullmatch(text):
                found += [("cell", cell.strip()) for cell in text.strip("|").split("|")]
            open_block = None
        elif ITEM.match(text) or open_block is None:
            marker = ITEM.match(text)
            open_block = ["item", text[marker.end() :]] if marker else ["paragraph", text]
            found.append(open_block)
        else:
            open_block[1] += " " + text
    return [(kind, text) for kind, text in found if text]


def sentences(text):
    """The sentences of a block. Text that does not end in a full stop, a question mark or an
    exclamation mark, such as a name in a table cell, is no sentence."""
    for short in ABBREVIATIONS:
        text = text.replace(short, short[:-1])
    pieces = (piece.strip() for piece in SENTENCE_END.split(text))
    return [piece for piece in pieces if piece.rstrip("\"')").endswith((".", "!", "?"))]


def style_problems(lines):
    """What the lines of a page hold that the writing rules of ``AGENTS.md`` ban, as
    ``(rule, text)``."""
    found = []
    for kind, text in blocks(lines):
        if STAND_IN.search(text):
            found.append(("a hyphen, an arrow or an ellipsis in place of punctuation", text))
        if BOLD.search(text):
            found.append(("bold text", text))
        if COLON.search(text):
            found.append(("a colon that runs on", text))
        if NARRATION.search(text):
            found.append(("the page narrates itself", text))
        if kind == "heading":
            if text.endswith((".", ":", "?", "!")) or (
                HEADING_START.match(text) and not STEP.match(text)
            ):
                found.append(("a heading that does not name its section", text))
            continue
        for sentence in sentences(text):
            if len(WORD.findall(sentence)) < 3:
                found.append(("a fragment", sentence))
    return found


def raw(path):
    """A page's lines outside code blocks, with their inline code."""
    lines, fence = [], None
    for line in path.read_text(encoding="utf-8").splitlines():
        marker = FENCE.match(line)
        if fence is None and marker:
            fence = marker[1]
        elif fence is not None:
            closes = marker and marker[1][0] == fence[0] and len(marker[1]) >= len(fence)
            if closes and not marker[2].strip():
                fence = None
        else:
            lines.append(line)
    return lines


def test_the_wiki_has_its_pages():
    assert INDEX in PAGES and len(PAGES) > 10


@pytest.mark.parametrize("page", PAGES, ids=name)
def test_a_page_follows_the_page_format(page):
    """A page has an ASCII text and a lowercase name. It starts with its one title and a
    paragraph, so it has no front matter, and it ends with links to other pages."""
    text = page.read_text(encoding="utf-8")
    assert text.isascii(), sorted({character for character in text if not character.isascii()})
    assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*\.md", page.name), page.name
    lines = text.splitlines()
    assert lines[0].startswith("# ") and lines[1] == ""
    assert lines[2] and not BLOCK.match(lines[2]), lines[2]
    outside = prose(page)
    headings = [line for line in outside if line.startswith("#")]
    assert [line for line in headings if line.startswith("# ")] == [lines[0]]
    sections = [place for place, line in enumerate(outside) if line.startswith("## ")]
    assert outside[sections[-1]] == "## Related pages"
    related = {linked for _, linked, _ in links(page, outside[sections[-1] + 1 :])}
    assert related & set(PAGES) - {page}, sorted(map(str, related))


@pytest.mark.parametrize("page", [page for page in PAGES if page != INDEX], ids=name)
def test_the_index_lists_a_page_with_a_summary(page):
    assert catalog().get(page), "no row of docs/index.md links the page and gives a summary"


@pytest.mark.parametrize("page", [*PAGES, *ENTRIES], ids=name)
def test_the_links_of_a_page_resolve(page):
    """A link leads to a file or a directory of the repository. It names a heading only of
    a Markdown file, which has that heading. A link into a tree that is not checked out is
    reported as a skip, after the other links are checked."""
    absent = []
    for target, linked, fragment in links(page):
        assert linked.is_relative_to(REPOSITORY), target
        if not linked.exists() and not checked_out(linked):
            absent.append(target)
            continue
        assert linked.is_file() or (linked.is_dir() and not fragment), target
        if fragment:
            assert linked.suffix == ".md" and fragment in anchors(linked), target
    if absent:
        pytest.skip(f"not checked out: {', '.join(absent)}")


@pytest.mark.parametrize(
    "page", WRITTEN, ids=lambda path: path.relative_to(PACKAGE.parents[1]).as_posix()
)
def test_a_page_follows_the_writing_rules(page):
    """A page is ASCII and has none of what the writing rules of ``AGENTS.md`` ban and a
    program can find. That is a hyphen, an arrow or an ellipsis in place of punctuation, bold
    text, a colon that runs on, a sentence of fewer than three words, a heading that starts
    with an article, a number word or a question word or ends in punctuation, and a page
    that narrates itself."""
    text = page.read_text(encoding="utf-8")
    assert text.isascii(), sorted({character for character in text if not character.isascii()})
    assert not style_problems(raw(page))


def test_the_style_check_finds_each_banned_pattern():
    """Each line of the sample breaks one rule, and the check names that rule for it. Lines
    that follow the rules, an HTML block and inline code are left alone."""
    broken = {
        "## The parts": "a heading that does not name its section",
        "## How kernels are chosen": "a heading that does not name its section",
        "## Running the tests.": "a heading that does not name its section",
        "A run has five stages - each reads a file.": "a hyphen, an arrow or an ellipsis",
        "A run has five stages -- each reads a file.": "a hyphen, an arrow or an ellipsis",
        "The planner reads the file -> the queue orders the edits.": "a hyphen, an arrow",
        "The planner reads the file... and then it stops.": "a hyphen, an arrow or an ellipsis",
        "A run **always** reads the logic file first.": "bold text",
        "A run has five stages: plan, forecast, queue, measure and export.": "a colon",
        "- Plan: the planner reads the logic file of the library.": "a colon",
        "This page shows how to plan and time a runtime edit.": "the page narrates itself",
        "The planner reads the logic file. Nothing else.": "a fragment",
        "| `run` | Every stage. |": "a fragment",
    }
    for line, rule in broken.items():
        found = style_problems([line])
        assert len(found) == 1 and found[0][0].startswith(rule), (line, found)
    # An HTML block ends at a blank line, and a tag inside a paragraph opens none.
    after = ['<p align="center">A logo</p>', "", "The planner reads: nothing."]
    assert [rule for rule, _ in style_problems(after)] == ["a colon that runs on"]
    inside = ["The planner reads the file,", "<p>and then: it stops.</p>"]
    assert [rule for rule, _ in style_problems(inside)] == ["a colon that runs on"]
    fine = [
        '<p align="center"><picture><source media="(prefers-color-scheme: dark)"'
        ' srcset="logo-dark.svg"><img src="logo.svg" alt="Logo"></picture></p>',
        '<h1 align="center">Kintsugi: Natural Language to GEMM Libraries</h1>',
        "",
        "# Runtime edits",
        "",
        "A runtime edit changes how hipBLASLt launches a kernel, e.g. its `GlobalSplitU`.",
        "It needs Python 3.10 or later, and `run --dry-run -> x` previews an edit of `a - b`.",
        "",
        "## Step 5. Build the libraries",
        "",
        "| Command | Purpose |",
        "| ---: | :--- |",
        "| `run` | The command plans, measures, and exports in one step. |",
        "| `export` | Overlay rows |",
        "",
        "- A well-known option",
        "- The planner proposes one edit per parameter (see [Launch planner](launch-planner.md)).",
        "[label]: https://example.com/a-b",
    ]
    assert not style_problems(fine), style_problems(fine)
