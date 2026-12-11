# <Family> notes

<!-- Copy to kernels/<family>/NOTES.md (one file per family, covering every algorithm). Policy: kb/policy/notes.md.
     Keep the four section headings exactly; tools/check_kb.py looks for them. No customer shapes: use shape
     classes. No machine-local paths, hostnames or internal study numbers. -->

## Scope and members

- Operation: <math, layouts, dtypes>
- Member kernels: <`kernels/<family>/<algorithm>` and `ported/...` paths, with one line each on what they are>
- Targets: <gfx IDs the family claims>
- KB pages relied on: <`kb/playbooks/<family>.md`, `kb/gpu/<target>.md`, ...>

## Findings

<!-- Distilled, durable knowledge. Edit in place as evidence refines it. One bullet per finding:
     statement; scope (targets, dtype, shape class); label VERIFIED(method) / SOURCED(source) / UNVERIFIED;
     citations (journal entry date + title, KB section, paper). Promote upward when it holds more widely. -->

- <Finding.> Scope: <...>. <LABEL>. Evidence: <journal YYYY-MM-DD "title">; <source>.

## Techniques and algorithms

<!-- The family's portfolio. Generic profiles live in kb/playbooks/<family>.md; link there and add what is
     specific to this tree. Status: shipped / experimental / under evaluation / rejected (with journal entry). -->

| Technique | Data movement and compute | Applies when | Implemented in | Status | Sources |
|---|---|---|---|---|---|
| <name> | <bytes per output, flops per output, reuse, on-chip traffic per matrix instruction, workspace> | <regime / shape class> | <kernel path, knob> or not implemented | <status> | <KB section; paper (authors, title, venue year, DOI/arXiv, section)> |

## Decision journal

<!-- Append-only, newest last. Write Hypothesis..Before before editing; complete After and Decision after.
     Format and source kinds: kb/policy/notes.md. -->

### YYYY-MM-DD  <short title>  [open]
- Hypothesis: <change X reduces Y by mechanism Z>
- Source: <KB file/section | kernel repo/path/commit | report (title, owner, date) | paper (authors, title, venue year, DOI/arXiv, section/figure) | model reasoning: the argument>
- Bound: <memory-bandwidth | compute | power-capped | latency | LDS | launch>, <numbers: floors, ceiling, gap>
- Scope: <targets, dtypes, shape class>
- Before: <time vs roofline and vs power-capped ceiling; counter ratios per matrix instruction; power and clock; VGPR/AGPR, spills, occupancy, LDS>
- Change: <kernel, knob, commit or artifact key>
- After: <same evidence, same method>
- Decision: <keep | drop | park | open>, because <mechanism confirmed or falsified>
- Follow-ups: <next hypotheses; KB gaps hit; findings to promote>
- KB used: <pages and sections, or "none (ad hoc)">
