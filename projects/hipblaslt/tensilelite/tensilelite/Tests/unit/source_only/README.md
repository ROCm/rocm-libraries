# Source-only unit tests

Source-tree CI collects this directory recursively. The installed test
artifact excludes it as a unit, because these tests need the source
checkout rather than the installed `tensilelite` wheel.

A test belongs here when it needs any of:

- files the wheel does not ship: `scripts/`, `tasks.py`, the build and
  packaging inputs (`setup.py`, `pyproject.toml`, `release_metadata.py`,
  `packaging_backend/`, hipBLASLt's `cmake/`), or C++ sources and headers;
- a git checkout, for example to resolve the source revision;
- another component's sources, such as the hipBLASLt client scripts;
- a module's source text, read by path for AST or text inspection rather
  than imported.

Tests that check behavior by importing `tensilelite` stay in the parent
unit directory, so the installed artifact runs them.
