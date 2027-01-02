"""Print the catalog fingerprint of a KDP, the value an engine config records as
``engine.trained_catalog_sha256.<arch>`` when a ranker is trained on it. A slot ranker
(``slots[].trained_catalog_sha256.<arch>``) is trained on every pack serving its slot on
that arch: name each of those KDPs.

    python3 tools/catalog_fingerprint.py <bundle>/artifacts/<pack>.kdp.json [<kdp>...]

A bundle whose catalog is sharded over several KDPs, one ranker serving them all (the
dgrad and forward AOT bundles), passes every shard: the fingerprint is that of their
kernels together. A file named twice (the same path, or overlapping globs) counts once.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Iterable
from pathlib import Path

import catalog_diff


def catalog_fingerprint(kdp: dict) -> str:
    """The fingerprint of one KDP's catalog (see `catalog_fingerprints`)."""
    return catalog_fingerprints([kdp])


def catalog_fingerprints(kdps) -> str:
    """sha256 hex of the kernels of @p kdps together, independent of descriptor ids,
    kernel order and how the kernels are split across KDPs.

    Keyed on the same identity ``catalog_diff``'s regeneration gate (g3) uses --
    ``catalog_diff.entry_key``: the full ``kernel_source``/``sources`` (every key,
    not just ``spec``) plus ``arch``, ``metadata``, ``priority`` and ``version``.
    A builder, target, arch or priority edit the regeneration gate catches
    therefore changes this fingerprint too, so a trained ranker is never left
    silently ranking a catalog it never saw.
    """
    entries = sorted(
        json.dumps(catalog_diff.entry_key(k), sort_keys=True, separators=(",", ":"))
        for kdp in kdps
        for k in kdp.get("kernelDescriptors", [])
    )
    return hashlib.sha256("\n".join(entries).encode("utf-8")).hexdigest()


def kdp_files_fingerprint(paths: Iterable[Path]) -> str:
    """The catalog fingerprint of every kernel in the KDP files @p paths together: the
    catalog one ranker serves when it is sharded over several KDPs. Each file counts once
    however often it is named, so the result is the catalog's whatever the command line.
    """
    unique = sorted({Path(path).resolve() for path in paths})
    return catalog_fingerprints(json.loads(path.read_text()) for path in unique)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "kdps", type=Path, nargs="+", help="the KDP(s) the ranker was trained on"
    )
    args = parser.parse_args(argv)
    print(kdp_files_fingerprint(args.kdps))
    return 0


if __name__ == "__main__":
    sys.exit(main())
