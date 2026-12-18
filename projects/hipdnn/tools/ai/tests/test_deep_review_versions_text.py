# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Consistency tests between the hipdnn-deep-review skill text and scripts/versions.py.

Structural and keyword-anchored only: each test extracts a section by its heading or list
marker and checks that the anchors the package-version step depends on are present. Instruction
quality is checked by trial runs, not here.
"""

import importlib.util
import re
from pathlib import Path
from types import ModuleType

TOOLS_AI_DIR = Path(__file__).resolve().parent.parent
SKILL = TOOLS_AI_DIR / "skills" / "hipdnn-deep-review"
VERSIONS_SCRIPT = SKILL / "scripts" / "versions.py"
VALIDATOR = TOOLS_AI_DIR / "validate-skills.py"

# Rows of the policy.md version table that no script signal mirrors: the lane alone handles them.
LANE_ONLY = ('Missing "Introduced in" on declarations the PR does not add',)

# Record words versions.py check prints that the lane must recognise.
RECORD_WORDS = ("SIGNAL", "PROOF", "JUDGE", "HUMAN", "HANDOFF DRIFT", "UNKNOWN")

# Plan-internal pointers the public skill cannot resolve.
CITATION_SCAN = re.compile(r"[Dd]ecisions? [0-9]|Q&A [0-9]")

STEP7_TITLE = "Package versions"

# `fetch` as a word: not "re-fetches" or "fetched".
FETCH_WORD = re.compile(r"(?<![\w-])fetch\b")


def _load(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader, f"could not load {path}"
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _read(rel: str) -> str:
    path = SKILL / rel
    assert path.is_file(), f"{rel} not found under {SKILL}"
    return path.read_text(encoding="utf-8")


def _flat(text: str) -> str:
    """Collapse whitespace so that a keyword wrapped across lines still matches."""
    return " ".join(text.split())


def _lines_outside_fences(text: str):
    """Yield (offset, line) for each line that is not inside a fenced code block."""
    offset = 0
    fenced = False
    for line in text.splitlines(keepends=True):
        if line.lstrip().startswith("```"):
            fenced = not fenced
        elif not fenced:
            yield offset, line
        offset += len(line)


def _block(text: str, start: re.Pattern, end: re.Pattern, what: str) -> str:
    """Text from the first line matching `start` (outside fences) up to the next line
    matching `end`, or the end of `text`. Fails loudly naming `what` when `start` is absent.
    """
    begin = None
    for offset, line in _lines_outside_fences(text):
        if begin is None:
            if start.match(line):
                begin = offset
        elif end.match(line):
            return text[begin:offset]
    assert begin is not None, f"{what} not found"
    return text[begin:]


def _section(text: str, title: str, where: str) -> str:
    """Markdown section whose heading text matches the regex `title`, through its subsections,
    up to the next heading of the same or a higher level."""
    for _, line in _lines_outside_fences(text):
        m = re.match(rf"(#+)\s+{title}\s*$", line)
        if m:
            level = len(m.group(1))
            return _block(
                text,
                re.compile(re.escape(line.rstrip("\r\n")) + r"\s*$"),
                re.compile(rf"#{{1,{level}}}\s"),
                f"heading {title!r} in {where}",
            )
    raise AssertionError(f"heading matching {title!r} not found in {where}")


def _numbered_item(text: str, n: int, where: str) -> str:
    """Top-level list item `<n>.` (at column 0) up to the next top-level item or heading."""
    return _block(
        text,
        re.compile(rf"{n}\.\s"),
        re.compile(r"(?:\d+\.\s|#{1,6}\s)"),
        f"list item '{n}.' in {where}",
    )


def _paragraphs(text: str) -> list:
    """Blank-line separated blocks, each list item its own block, whitespace collapsed."""
    blocks = re.split(r"\n[ \t]*\n|\n(?=[ \t]*[-*][ \t])", text)
    return [_flat(p) for p in blocks if p.strip()]


def _missing(text: str, keywords) -> list:
    flat = _flat(text)
    return [k for k in keywords if k not in flat]


def _runbook_section(title: str) -> str:
    return _section(_read("RUNBOOK.md"), title, "RUNBOOK.md")


def _public_api_step7() -> str:
    text = _read("lanes/public-api.md")
    for _, line in _lines_outside_fences(text):
        if re.match(r"#+\s", line) and STEP7_TITLE in line:
            return _section(
                text, re.escape(line.lstrip("#").strip()), "lanes/public-api.md"
            )
    step = _numbered_item(text, 7, "lanes/public-api.md")
    assert STEP7_TITLE in _flat(step)[:200], (
        f"lanes/public-api.md step 7 does not open with {STEP7_TITLE!r}: "
        f"{_flat(step)[:120]!r}"
    )
    return step


def _public_api_step3() -> str:
    method = _section(_read("lanes/public-api.md"), "Method", "lanes/public-api.md")
    return _numbered_item(method, 3, "lanes/public-api.md ## Method")


def _policy_versions_subsection() -> str:
    rules = _section(_read("policy.md"), "Review rules", "policy.md")
    return _section(
        rules,
        re.escape("Package and plugin-API versions"),
        "policy.md ## Review rules",
    )


def _policy_version_table():
    """(tier, deviation text) per data row of the first table in the policy subsection."""
    rows = []
    for ln in _policy_versions_subsection().splitlines():
        if ln.strip().startswith("|"):
            rows.append(ln.strip())
        elif rows:
            break
    assert len(rows) > 2, "no table in policy.md ### Package and plugin-API versions"

    def cells(row):
        return [c.strip() for c in re.split(r"(?<!\\)\|", row.strip().strip("|"))]

    header = [c.strip("*` ") for c in cells(rows[0])]
    assert "Tier" in header, f"policy.md version table has no Tier column: {header}"
    tier_col = header.index("Tier")
    table = []
    for row in rows[1:]:
        if re.fullmatch(r"\|[\s:|-]+\|?", row):
            continue
        row_cells = cells(row)
        assert (
            len(row_cells) > tier_col
        ), f"policy.md version table row too short: {row}"
        tier = row_cells[tier_col].strip("*` ")
        deviation = " ".join(c for i, c in enumerate(row_cells) if i != tier_col)
        table.append((tier, deviation))
    return table


def test_runbook_script_list_names_versions_py():
    # catches: versions.py missing from the RUNBOOK sentence that lists the skill's scripts,
    # so the host never learns that the script exists or where it lives.
    intake = _runbook_section("Pin and intake")
    flat = _flat(intake)
    anchor = "are in `$SKILL/scripts/`"
    assert (
        anchor in flat
    ), f"RUNBOOK *Pin and intake* has no script-list sentence ({anchor!r})"
    head = flat[: flat.index(anchor)]
    sentence = re.split(r"\.\s", head)[-1]
    assert "versions.py" in sentence, f"script list lacks versions.py: {sentence!r}"


def test_runbook_intake_runs_fetch_and_its_gate_retries_once():
    # catches: intake that never runs versions.py fetch, or a Gate that lets a round run on a
    # stale or missing tip instead of cleanup, one retry of the intake, then stop.
    intake = _runbook_section("Pin and intake")
    fetch = re.compile(r'versions\.py"?\s+fetch')
    assert fetch.search(
        intake
    ), "RUNBOOK *Pin and intake* never runs `versions.py fetch`"
    gates = [
        p for p in _paragraphs(intake) if p.startswith("**Gate:**") and fetch.search(p)
    ]
    assert gates, "no **Gate:** paragraph in *Pin and intake* names `versions.py fetch`"
    gate = gates[0]
    assert "pin.py cleanup" in gate, "intake Gate lacks `pin.py cleanup` beside fetch"
    cleanup_at = gate.index("pin.py cleanup")
    assert fetch.search(
        gate, cleanup_at
    ), "intake Gate does not re-run `versions.py fetch` after `pin.py cleanup`"
    assert re.search(
        r"\bonce\b", gate[cleanup_at:]
    ), "intake Gate lacks the retry-once rule"
    assert re.search(
        r"\bstop", gate[cleanup_at:], re.I
    ), "intake Gate lacks the stop-and-report rule"


def test_runbook_iterate_reruns_the_version_step_every_round():
    # catches: the version step skipped on a round whose delta has no version.json, a
    # step-7-only dispatch never described, or the version lines carried from an older round.
    iterate = _runbook_section("Iterate")
    paras = _paragraphs(iterate)
    step_ref = re.compile(r"version step|Package versions|step 7")
    assert any(
        "every round" in p
        and FETCH_WORD.search(p)
        and step_ref.search(p)
        and "step 7 only" in p
        and re.search(r"\bwhole\b", p)
        for p in paras
    ), (
        "RUNBOOK *Iterate* has no every-round paragraph naming the version step, `fetch`, "
        "`step 7 only` and `whole`"
    )
    assert any(
        re.search(r"(?:never|not) carried", p) and "version" in p.lower() for p in paras
    ), "RUNBOOK *Iterate* does not say the version lines are not carried"


def test_runbook_reopen_fetches_once_without_cleanup_or_init():
    # catches: a reopen that checks versions against a stale tip, or that runs pin.py
    # cleanup/init and loses the round's pinned tip and drift.txt, or carries on after a
    # failed fetch.
    opener = "On the same head, after a decision"
    reopen = [
        p for p in _paragraphs(_runbook_section("Iterate")) if p.startswith(opener)
    ]
    assert reopen, f"RUNBOOK *Iterate* has no paragraph starting {opener!r}"
    para = reopen[0]
    missing = [] if "API-f" in para else ["API-f"]
    missing += [
        k
        for k, pattern in (
            ("fetch", FETCH_WORD.pattern),
            ("once", r"\bonce\b"),
            ("cleanup", r"cleanup"),
            ("init", r"\binit\b"),
            ("stop", r"\bstop"),
        )
        if not re.search(pattern, para, re.I)
    ]
    assert not missing, f"RUNBOOK reopen paragraph lacks {missing}"


def test_runbook_reopen_followup_dedupes_and_verifier_reads_versions_txt():
    # catches: an API-f<k> follow-up that refiles signals already filed in the round's
    # lanes/API.md, a skip key that includes the PROOF numbers (the tip moves between
    # fetches), HUMAN rows treated as findings, a lane-file path the skill validator
    # cannot resolve, or a Verifier dispatch without the live tip that versions.txt carries.
    opener = "On the same head, after a decision"
    para = next(
        p for p in _paragraphs(_runbook_section("Iterate")) if p.startswith(opener)
    )
    flat = _flat(para)
    assert re.search(
        r"skips any SIGNAL row whose component and signal id the same round's "
        r"`\$EVIDENCE/r<N>/lanes/API\.md` already files as a finding",
        flat,
    ), "RUNBOOK reopen paragraph does not key the SIGNAL skip on component and signal id in the round's lanes/API.md"
    assert re.search(
        r"ignores the PROOF `numbers` line", flat
    ), "RUNBOOK reopen skip key does not ignore the PROOF numbers line"
    assert re.search(
        r"any HUMAN row whose provider that file already lists under "
        r"\*\*Needs human decision\*\*",
        flat,
    ), "RUNBOOK reopen paragraph does not dedupe HUMAN rows under Needs human decision"
    inputs = re.search(r"^Inputs:.*?(?=^\S)", _read("RUNBOOK.md"), re.M | re.S)
    assert inputs, "RUNBOOK has no dispatch `Inputs:` block"
    assert re.search(
        r"Verifier:[^.]*versions\.txt", _flat(inputs.group(0))
    ), "RUNBOOK Verifier Inputs omit versions.txt"


def test_build_packaging_version_bullet_points_to_step_7():
    # catches: the BUILD lane keeping its own version rule, so two lanes file the same bump
    # with different tiers.
    bullet = _block(
        _read("lanes/build-packaging.md"),
        re.compile(r"\s*[-*]\s+\*\*Version\.?\*\*"),
        re.compile(r"\s*(?:[-*]\s|$)"),
        "**Version** bullet in lanes/build-packaging.md",
    )
    assert re.search(
        r"\]\(public-api\.md", bullet
    ), f"Version bullet does not link public-api.md: {_flat(bullet)!r}"
    assert re.search(
        r"step 7|Package versions", _flat(bullet)
    ), f"Version bullet does not name the step: {_flat(bullet)!r}"


def test_public_api_step3_defers_version_findings_to_step_7():
    # catches: step 3 still tiering breaks on its own (a second finding for one break, or a
    # break of API no release ever shipped) or keeping the plugin ABI bump rule.
    step3 = _public_api_step3()
    assert "Bump the plugin ABI version" not in _flat(
        step3
    ), "public-api.md step 3 still says 'Bump the plugin ABI version'"
    missing = _missing(step3, ("Release ref", "filed only by step 7", "step 7"))
    assert not missing, f"public-api.md step 3 lacks {missing}"


def test_public_api_step7_runs_check_and_routes_every_record():
    # catches: a step 7 that never runs the script, drops its hand-offs to APPL and DRIFT,
    # or decides JUDGE lines without the friend, predicate-P and class-row re-checks.
    step7 = _public_api_step7()
    assert re.search(
        r'versions\.py"?\s+check', step7
    ), "public-api.md step 7 never runs `versions.py check`"
    missing = _missing(
        step7,
        (
            "Needs human decision",
            "APPL",
            "DRIFT",
            "HANDOFF DRIFT",
            "introduced-in-version-mismatch",
        ),
    )
    assert not missing, f"public-api.md step 7 lacks {missing}"
    paras = _paragraphs(step7)
    for clause, words in (
        ("friend clause", ("friend", "§4.4")),
        ("predicate-P re-check", ("not-above-tip", "withdraw")),
        ("class-row re-check", ("break-no-major", "addition-patch-only")),
    ):
        assert any(
            all(w in p for w in words) for p in paras
        ), f"public-api.md step 7 has no paragraph with the {clause} {words}"


def test_skill_text_carries_no_plan_citations():
    # catches: a plan-internal pointer (decision number, Q&A number) in the public skill,
    # which no reader of the skill can resolve.
    hits = []
    for path in sorted(SKILL.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        text = path.read_bytes().decode("utf-8", errors="replace")
        for number, line in enumerate(text.splitlines(), 1):
            if CITATION_SCAN.search(line):
                hits.append(
                    f"{path.relative_to(SKILL).as_posix()}:{number}: {line.strip()}"
                )
    assert not hits, "plan citations in the skill:\n" + "\n".join(hits)


def test_policy_version_table_mirrors_script_signal_tiers():
    # catches: a tier changed in policy.md or in versions.py SIGNALS but not in the other, a
    # signal with no policy row, or a policy row the script never raises and the lane
    # never owns.
    signals = _load(VERSIONS_SCRIPT, "hipdnn_deep_review_versions_text").SIGNALS
    table = _policy_version_table()
    for signal_id, (tier, keyword) in signals.items():
        rows = [row for row in table if keyword in row[1]]
        assert (
            len(rows) == 1
        ), f"{signal_id}: keyword {keyword!r} matches {len(rows)} policy.md rows, want 1"
        assert (
            rows[0][0] == tier
        ), f"{signal_id}: policy.md tier {rows[0][0]!r} != versions.py tier {tier!r}"
    for tier, deviation in table:
        mapped = [s for s, (_, kw) in signals.items() if kw in deviation]
        lane_only = [r for r in LANE_ONLY if r in deviation]
        assert len(mapped) + len(lane_only) == 1, (
            f"policy.md row maps to signals {mapped} and lane-only {lane_only}, "
            f"want exactly one: {deviation!r}"
        )
    for row in LANE_ONLY:
        assert any(
            row in deviation for _, deviation in table
        ), f"policy.md version table lacks the lane-only row {row!r}"


def test_coverage_version_lines_are_one_literal_everywhere():
    # catches: the API lane writing Version tip/Release ref lines that findings.md does not
    # list (the ledger then counts them as file rows), or two spellings of one line.
    lane_report = _section(_read("findings.md"), "Lane report", "findings.md")
    coverage = _numbered_item(lane_report, 2, "findings.md ## Lane report")
    assert "**Coverage:**" in coverage, "findings.md Lane report item 2 is not Coverage"
    missing = _missing(
        coverage, ("`Version tip: ", "`Release ref: ", "`API`", "`API-f<k>`")
    )
    assert not missing, f"findings.md Coverage rule lacks {missing}"
    literal = re.compile(r"`((?:Version tip|Release ref):[^`]*)`")
    listed = set(literal.findall(_flat(coverage)))
    public_api = _read("lanes/public-api.md")
    missing = _missing(public_api, ("Version tip:", "Release ref:"))
    assert not missing, f"lanes/public-api.md lacks {missing}"
    stray = [
        lit
        for lit in literal.findall(_flat(public_api))
        if lit.split(":", 1)[1].strip() and lit not in listed
    ]
    assert not stray, (
        f"lanes/public-api.md uses literals findings.md does not list: {stray}; "
        f"findings.md lists {sorted(listed)}"
    )


def test_validator_expects_versions_py():
    # catches: versions.py dropped from EXPECTED_SCRIPTS, so a skill tree missing the
    # script still validates clean.
    validator = _load(VALIDATOR, "hipdnn_validate_skills_versions_text")
    expected = validator.EXPECTED_SCRIPTS.get("hipdnn-deep-review", ())
    assert (
        "versions.py" in expected
    ), f"validate-skills.py EXPECTED_SCRIPTS['hipdnn-deep-review'] lacks versions.py: {expected}"


def test_policy_version_findings_are_source_claims():
    # catches: version findings filed under another kind, which changes the proof
    # findings.md demands for them.
    assert "source-claim" in _flat(
        _policy_versions_subsection()
    ), "policy.md ### Package and plugin-API versions does not state `source-claim`"


def test_runbook_api_row_runs_the_version_step_every_round():
    # catches: the API lane dispatched only when a surface file changes, so a round without
    # one never checks the versions against the moved tip.
    partition = _runbook_section("Partition")
    row = re.search(r"^\| `API` \|.*$", partition, re.M)
    assert row, "RUNBOOK ## Partition has no `API` row"
    assert "every round" in row.group(
        0
    ), f"RUNBOOK API row lacks 'every round': {row.group(0)!r}"
    assert re.search(
        r"Package versions|step 7", row.group(0)
    ), f"RUNBOOK API row does not name the version step: {row.group(0)!r}"


def test_policy_versions_cite_the_undescribed_change_rule():
    # catches: an undescribed public change filed as a version finding instead of going to
    # Needs human decision under the existing review rule.
    assert re.search(
        r"undescribed public API change", _flat(_policy_versions_subsection()), re.I
    ), "policy.md version subsection does not cite the undescribed public API change rule"


def test_step7_names_every_record_word_the_script_prints():
    # catches: a record kind versions.py prints that the lane never reads, so its rows are
    # dropped from the report.
    step7 = _flat(_public_api_step7())
    missing = [
        w for w in RECORD_WORDS if not re.search(rf"(?<![\w-]){w}(?![\w-])", step7)
    ]
    assert not missing, f"public-api.md step 7 lacks record words {missing}"


def test_version_decrease_routes_reverts_to_human_decision():
    # catches: every version decrease filed BLOCKING, including a revert PR, or every
    # decrease sent to Needs human decision without the BLOCKING default.
    paras = [p for p in _paragraphs(_public_api_step7()) if "version-decrease" in p]
    assert paras, "public-api.md step 7 never names `version-decrease`"
    assert any(
        re.search(r"revert", p, re.I)
        and "Needs human decision" in p
        and "BLOCKING" in p
        for p in paras
    ), "no step-7 paragraph naming `version-decrease` has revert, Needs human decision and BLOCKING"


def _section_paragraphs(rel: str, title: str) -> list:
    """Paragraphs of the `title` section of a lane brief."""
    return _paragraphs(_section(_read(rel), title, rel))


def test_applicability_handoff_sends_version_numbers_to_step_7():
    # catches: the APPL lane keeping an engine or heuristic API collision (bumped but
    # not above the tip) or another version-number finding, so APPL and API file one
    # version problem at two tiers.
    paras = [
        p
        for p in _section_paragraphs("lanes/applicability.md", "Handoffs")
        if "floor" in p
    ]
    assert paras, "lanes/applicability.md ## Handoffs has no bullet naming the floor"
    assert any(
        all(
            k in p
            for k in (
                "`API` step 7",
                "`api-version-collision`",
                "public-api.md",
                "not above the tip",
            )
        )
        for p in paras
    ), (
        "lanes/applicability.md floor hand-off does not route `api-version-collision` to "
        f"`API` step 7 (public-api.md): {paras!r}"
    )


def test_policy_entry_point_row_states_release_ref_rules():
    # catches: the required-entry-point policy row dropping the newest-release basis for
    # removals or the no-release-ref rule, so removals with no release ref go unflagged.
    rows = [d for _, d in _policy_version_table() if "Required plugin entry point" in d]
    assert len(rows) == 1, f"want one required-entry-point policy row, got {rows!r}"
    for phrase in ("newest release ships", "no release ref"):
        assert (
            phrase in rows[0]
        ), f"entry-point policy row lacks {phrase!r}: {rows[0]!r}"


def test_drift_handoff_routes_silent_collisions_to_step_7():
    # catches: the DRIFT lane losing its version.json conflict rule or claiming a
    # same-value collision that merges silently, which API step 7 files.
    paras = [
        p
        for p in _section_paragraphs("lanes/drift.md", "Findings")
        if "version.json" in p
    ]
    assert paras, "lanes/drift.md ## Findings never names `version.json`"
    assert any(
        all(k in p for k in ("`API` step 7", "public-api.md", "IMPORTANT"))
        for p in paras
    ), (
        "lanes/drift.md has no `version.json` paragraph that keeps the conflict "
        f"(`IMPORTANT`) and routes silent collisions to `API` step 7: {paras!r}"
    )
