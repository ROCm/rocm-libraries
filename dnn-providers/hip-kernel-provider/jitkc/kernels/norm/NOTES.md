# Normalization family notes

Policy for this file: `kb/policy/notes.md`. Process: `kb/playbooks/optimization-loop.md`. No customer shapes:
shape classes only.

## Scope and members

- Operation: RMSNorm forward, with a fused pointwise epilogue.
- Member kernels:
  - `kernels/norm/rmsnorm`: native. hipDNN engine `jitkc:rmsnorm`, compiled at plan build.
- Targets: per kernel descriptor.
- KB pages relied on: `kb/playbooks/rowwise.md`, `kb/gpu/<target>.md`.
- Algorithm-level notes: none yet.

## Findings

None recorded here yet. Evidence gathered before this file existed is in the KB pages above.

## Techniques and algorithms

| Technique | Data movement and compute | Applies when | Implemented in | Status | Sources |
|---|---|---|---|---|---|

## Decision journal

No entries yet. The first optimization or kernel-development session on this family adds one per hypothesis.
