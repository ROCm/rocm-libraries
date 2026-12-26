# RMSNorm kernel notes

Policy for this file: `kb/policy/notes.md`. Process: `kb/playbooks/optimization-loop.md`. No customer shapes:
shape classes only.

## Scope and members

- Operation: RMSNorm forward, with a fused pointwise epilogue.
- Member kernels:
  - `src/engines/jitkc/norm/rmsnorm/kernels/rmsnorm`: native. hipDNN engine `jitkc:rmsnorm`, shipped AOT for
    unfused plans and compiled at plan build otherwise. Engine design: `src/engines/jitkc/norm/rmsnorm/DESIGN.md`.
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
