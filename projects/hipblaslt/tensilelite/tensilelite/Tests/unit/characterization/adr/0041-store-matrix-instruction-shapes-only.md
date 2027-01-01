# ADR 0041: Store matrix instruction shapes without enumerating wave layouts

Status: Accepted

## Context

TensileLite converts each nine-field YAML layout into a four-field hardware
instruction shape and separate tiling parameters. Its validator looks up the
shape and checks the derived parameters. The lookup tables also contained
746,496 nine-field layouts. None could match that lookup, and each worker kept
the tables alive after validation. Only characterization tests used the expanded
output.

## Decision

Remove the layout enumeration from the dense, sparse, and combined instruction
tables. Keep the existing base shapes and the validation of nine-field YAML
inputs. Record that intentional change in the three table snapshots.

## Consequences

An internal caller can still query the instruction shapes, but can no longer
request all wave layouts from these tables. Adding a real consumer for layout
enumeration would require a separate interface; ordinary validation should not
pay its allocation cost.
