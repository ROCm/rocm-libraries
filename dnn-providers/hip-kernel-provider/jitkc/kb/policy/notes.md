# Kernel notes: decision journals, findings and technique catalogues

Every kernel family keeps what it has learned in a `NOTES.md` beside its code. This page is the policy: where
the files live, what goes in them, how sources are cited, how findings move upward, and what never goes in.
The copyable skeleton is `templates/NOTES.md`. The process that produces the entries is
`playbooks/optimization-loop.md`; the human-level description is `B/docs/optimization-process.md`.

## Where NOTES.md files live

A kernel tree is organized by operation family, then algorithm (`B/docs/design.md`, "Kernel directory
convention"). jitKC holds no kernel tree: production kernels live with the library that ships them, and their notes
with them. Knowledge follows the tree:

| Level | File | Holds |
|---|---|---|
| Family | `<tree>/<family>/NOTES.md` | everything learned about the family, for every algorithm in it: the algorithm portfolio, the technique catalogue, findings (each with its scope) and the journal of all work on the family |
| Knowledge base | `kb/` | what applies to every kernel: the language, the standard library, hardware facts, general practices |

A family's kernels sit in algorithm directories beside its notes (`<tree>/conv/direct/`, ...); a kernel ported from
another project lives with its family too, and records its origin.

**One notes file per family.** All work on a family is journaled in `<tree>/<family>/NOTES.md`, whatever the
algorithm: Winograd, implicit GEMM and depthwise convolution all go in the convolution notes. Techniques found in
one algorithm often carry over to others, so the evidence stays together. State each finding's scope (algorithm,
targets, data types, shape class) in the finding itself.

**Promote when a finding generalizes.** Move a finding out of the family file (leave a one-line pointer) only
when evidence shows it holds more widely: to `kb/playbooks/` when another family shows it or the mechanism is
plainly general; anything about the hardware itself → `kb/gpu/<target>.md` with an evidence label.
Reusable code follows the same path into `B/std/` (`language/modules.md`).

## What a NOTES.md contains

Four sections, in this order (the template has them):

1. **Scope and members**: the family or algorithm, its member kernels (paths), target set, links to the KB pages
   it relies on.
2. **Findings**: distilled, durable knowledge. Each finding is one or two sentences, a scope (targets, dtype,
   shape class), an evidence label as in `gpu/` pages (VERIFIED(method) / SOURCED(source) / UNVERIFIED), and
   citations to the journal entries or sources that established it. Findings are edited in place when new
   evidence refines them; the journal is not.
3. **Techniques and algorithms**: the catalogue. One row per technique: its data-movement and compute profile
   (bytes read per output, arithmetic per output, reuse, on-chip traffic per matrix instruction, workspace),
   when it applies, where it is implemented (kernel path and knob, or "not implemented"), status (shipped /
   experimental / under evaluation / rejected, with the journal entry), and its sources (papers included).
   Generic algorithm profiles that hold for any implementation live in the family playbook
   (`playbooks/conv.md` etc.); the family row links there and adds what is specific to jitKC.
4. **Decision journal**: chronological, append-only, newest last. One entry per hypothesis tested or decided.

## Journal entry format

```
### YYYY-MM-DD  <short title>                                  [keep | drop | park | open]
- Hypothesis:   one causal statement: change X reduces Y by mechanism Z
- Source:       where the idea came from (one or more, see "Citing sources")
- Bound:        memory-bandwidth | compute | power-capped | latency | LDS | launch,
                with the numbers that justify it (roofline floors, power-capped ceiling, measured gap)
- Scope:        targets, dtypes, shape class (never a concrete customer shape)
- Before:       evidence: time vs roofline and vs power-capped ceiling; per-matrix-instruction counter
                ratios; power and clock where relevant; VGPR/AGPR, spills, occupancy, LDS bytes
- Change:       what was edited (kernel, knob, commit or artifact key)
- After:        the same evidence, measured the same way
- Decision:     keep / drop / park / open, and why (the mechanism confirmed or falsified)
- Follow-ups:   next hypotheses, gaps hit in the KB, findings to promote
- KB used:      KB pages and sections that drove the decision; "none" if the reasoning was ad hoc
```

- **Write the entry before the change** (hypothesis, source, bound, before) and complete it after
  (after, decision). An entry stays `open` until it is decided; a session that ends early leaves it open with
  what was measured.
- **Negative results are entries.** A dropped hypothesis with its numbers stops the next session repeating it.
- **Numbers carry their method:** timing method, device and clock state, counter set; the evidence kinds of
  `playbooks/optimization-loop.md` §1 are never interchanged.
- **KB used and gaps.** Name the KB pages that informed the decision, and every question the KB should have
  answered and did not. Gaps feed KB work; the ratio of entries driven by KB guidance to entries driven by ad hoc
  reasoning is how the KB's usefulness is measured.

## Citing sources

Every idea has a traceable origin. Use one or more of:

| Source kind | Cite as |
|---|---|
| jitKC KB | the file and section, e.g. `playbooks/conv.md` "Algorithm catalogue" |
| Another NOTES.md | the file and the journal entry's date and title |
| Another kernel's source | repository, path, commit (and symbol) |
| A report or study | its title, owner and date, and where the team can find it; never a machine-local path |
| An external paper | authors, title, venue and year, DOI or arXiv/URL, and the section or figure used |
| Vendor documentation | document title, version, section, URL |
| Model reasoning | "model reasoning", with the argument written out (an estimate, a derivation); never presented as a measurement |

A finding built on model reasoning alone is UNVERIFIED until a measurement confirms it.

## What never goes in

- **Customer shapes.** Do not record concrete problem dimensions that came from a customer or an internal
  workload. Use shape classes: "3-D conv, large spatial extent, 3x3x3 filter, bf16", "GEMM, M ≫ N, K
  4k-16k", "decode attention, long context". Public benchmark shapes (for example a published network's
  layers) may be named as such. Discriminating shapes invented for a measurement are fine when they reveal
  nothing about a workload.
- **Machine-local paths, hostnames, cluster or job names, internal ticket or study numbers.** Name the device
  (gfx ID and product, e.g. "gfx942, MI300A") and the method instead.
- **Transcripts.** Entries hold evidence and decisions, not session logs.

## Checks

`B/tools/check_kernel_tree.py` checks every `NOTES.md` of a kernel tree (each tree registers it as a test of its
own): the four sections exist, every backticked repository path exists, and there are no machine-local
paths. Shape hygiene and citation quality are review
items: a reviewer rejects an entry with a concrete customer shape or an untraceable source.
