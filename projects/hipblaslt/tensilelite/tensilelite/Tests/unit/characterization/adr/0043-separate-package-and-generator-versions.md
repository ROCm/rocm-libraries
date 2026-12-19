# ADR 0043: Separate package and generator versions

Status: Accepted

## Context

The package initialization snapshot recorded `tensilelite.__version__` as
`5.0.0`. Installed wheels now identify their source commit or ROCm release,
while generated logic still needs the stable generator compatibility version.

## Decision

Expose the installed distribution version as `__version__` and continue to
write `GENERATOR_VERSION` into generated logic. Replace the fixed snapshot with
assertions for both values, and exercise the split in an installed wheel.

## Consequences

The version reported by the CLI can differ between wheels built from the same
generator version. That difference does not change the version recorded in
logic files.
