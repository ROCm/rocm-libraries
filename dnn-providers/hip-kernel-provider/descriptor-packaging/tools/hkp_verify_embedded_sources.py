#!/usr/bin/env python3
"""Check a binary's embedded kernel sources against the descriptors it serves.

A staged descriptor tree holds descriptor JSON, provenance sidecars and packed
markers. The packer copies no kernel source into it, so an `embedded_source`
descriptor resolves its `source_file` against a table the build compiles into
the binary. Nothing in the staged tree proves that table holds the named source.

This reads the key table the build wrote and every `embedded_source` descriptor
under the staged roots the binary serves, and compares the two:

  presence  Each named `source_file` is a key of the table.
  location  The file registered under that key is the file at the authored
            location the descriptor's provenance records. The check joins the
            source root of the descriptor's `provenance.source_label` with its
            `rel_dir` and its `source_file`, then compares that whole path
            against the registered one.

A packed UKD carries no provenance inline: the packer writes it to the sidecar
named after its descriptor (`foo.kdp.json` -> `foo.kdp.provenance.json.gz`) and
marks the directory packed. Every staged root is packer output, read through
`hkp_pack.provenance_sidecar`; any failure it reports fails a descriptor naming
an embedded source. `--provenance-root` names, per staged root, where the
sidecars live when they are not beside the descriptors.

Every root is optional. An absent root, an empty root, a root with no
`embedded_source` descriptor and an absent key table each pass. A pass reports
the two counts it compared, so a pass over nothing reads differently in the
build log from a step that did not run.

One further rule keys on a pack stamp rather than on the comparison above:

  non-empty  A pack root whose stamp file is present holds at least one
             descriptor. The stamp lives inside the root it vouches for, so its
             presence is the build's own claim that this root was packed, and a
             packed root that holds nothing was emptied afterwards.

`--pack-stamp` names the stamps to hold to that rule, one per wired pack. A root
whose pack is not wired -- the dormant production root is one -- contributes no
stamp and is not checked.

The comparison runs one way, from a staged descriptor to the table. Neither
reverse direction is checked.

A key the table holds that no descriptor names is not an error. Most embedded
kernels have no descriptor at all: the compile and cache tests resolve their
sources by name, and a HIP MLOps header resolves by bare name from the kernel that
includes it, so requiring a descriptor per key would fail on correct code. A rule covering only descriptor-backed keys would have to
be asked for where the kernel is registered, and nothing distinguishes the two
kinds there today.

A descriptor that never reaches a staged root is not an error either. Authored
under a folder no pack is wired to, it is never staged, so this walk never sees
it and passes while the runtime never receives it. Catching that needs the
authored tree as a second input, which provenance cannot supply, because the
packer is what writes provenance.

Both gaps exist because the descriptor and the embedding declaration are written
independently. A build that derived one from the other would leave nothing for
either direction to catch.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Same shadowing hazard hkp_desk_check.py guards against: tools/ must never
# resolve `hkp_pack` to itself.
_PKG_ROOT = str(Path(__file__).resolve().parent.parent / "python")
while _PKG_ROOT in sys.path:
    sys.path.remove(_PKG_ROOT)
sys.path.insert(0, _PKG_ROOT)

from hkp_pack import jitkc_bundle, provenance_sidecar  # noqa: E402
from hkp_pack.errors import HkpPackError  # noqa: E402

EMBEDDED_SOURCE_KIND = "embedded_source"

PROVENANCE_FIELDS = ("rel_dir", "source_file", "source_label")

STALE_TREE_HINT = (
    "A stale staged tree reports this too: a deleted descriptor survives an "
    "incremental build. Configure a clean build directory to confirm."
)


def read_key_manifest(path: Path | None) -> dict[str, str]:
    """Read the key table of one target.

    `None` means the target declares no table at all -- it never registered a
    kernel for embedding. An absent file means it declared one the build has not
    written yet. Both are empty tables, and the caller keeps the distinction.
    """
    table: dict[str, str] = {}
    if path is None:
        return table
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return table
    for line in text.splitlines():
        if not line:
            continue
        key, tab, registered = line.partition("\t")
        if not tab:
            raise ValueError(f"{path}: line '{line}' is not 'key<TAB>path'.")
        table[key] = registered
    return table


def path_segments(text: str) -> list[str]:
    """Split one path into segments. Drop the separators, the empties and the dots.

    A leading separator reads as an empty segment, so this drops it too. A
    relative path then yields the segments of the absolute path with the same
    tail. Judge whether a path is absolute before comparing two segment lists.
    """
    return [part for part in text.replace("\\", "/").split("/") if part and part != "."]


def is_lexically_absolute(text: str) -> bool:
    """Judge one path absolute by its spelling. Read no filesystem state.

    A leading separator is absolute, and so is a drive letter that a separator
    follows. A drive letter alone is relative to that drive's own directory.
    """
    unified = text.replace("\\", "/")
    if unified.startswith("/"):
        return True
    return len(unified) > 2 and unified[0].isalpha() and unified[1:3] == ":/"


def path_spelling_error(text: str, what: str) -> str | None:
    """Report the spelling rule one path breaks. Return None for a sound path."""
    if ".." in path_segments(text):
        return f"{what} carries a '..' segment: {text}"
    if not is_lexically_absolute(text):
        return f"{what} is not an absolute path: {text}"
    return None


def parse_source_root(text: str) -> tuple[str, str]:
    """Read one '<label>=<path>' pair. A label holds no '=', a path may."""
    label, separator, root = text.partition("=")
    if not separator or not label:
        raise ValueError(f"'{text}' is not a '<label>=<path>' source root.")
    return label, root


def authored_path(source_root: str, rel_dir: str, source_file: str) -> str:
    """Spell the path one descriptor authors, under the source root of its label."""
    head = source_root.replace("\\", "/").rstrip("/")
    return "/".join([head] + path_segments(rel_dir) + path_segments(source_file))


def descriptor_files(root: Path) -> list[Path]:
    """Every descriptor JSON under one staged root.

    Unfiltered but for the jitkc bundles: the check must span every descriptor
    install ships. The pack stamp, the provenance sidecars and the packed markers
    are not `*.json`, so they are already outside this walk. A jitkc bundle's
    `*.jitkcd.json` and `jitkc_modules/digests.json` are JSON but not
    descriptors, so they neither count as one for a stamped root nor are read as
    one.
    """
    if not root.exists():
        return []
    return sorted(
        path
        for path in root.rglob("*.json")
        if not jitkc_bundle.is_bundle_file(path.relative_to(root))
    )


def stamped_root_failures(stamps: list[Path]) -> list[str]:
    """Check that every stamped pack root still holds a descriptor.

    A stamp is written inside the root it vouches for and is wiped with it, so a
    present stamp over an empty root means either a pack that emitted nothing or
    a tree emptied under a stamp that outlived it.

    A stamp that is absent is not a failure. The pack has not run yet, or its
    root was wiped whole, and the next build packs it.
    """
    failures = []
    for stamp in stamps:
        if not stamp.exists():
            continue
        root = stamp.parent
        if descriptor_files(root):
            continue
        failures.append(
            f"the pack root '{root}' is stamped as packed but holds no "
            f"descriptor.\n"
            f"  stamp: {stamp}\n"
            "  A pack writes its stamp inside the root it filled, so an empty "
            "stamped root is either a pack that emitted nothing or a tree "
            "emptied afterwards.\n"
            "  Configure a clean build directory to repack it."
        )
    return failures


def attach_provenance(
    descriptor: Path,
    doc: dict,
    target: str,
    root: Path,
    provenance_root: Path | None,
) -> list[str]:
    """Put one descriptor's sidecar provenance back onto its UKDs, if it is packed.

    Returns the failure that stops the descriptor, or nothing.
    """
    try:
        provenance_sidecar.attach(
            descriptor, doc, provenance_root=provenance_root, descriptor_root=root
        )
    except HkpPackError as exc:
        return [
            f"target '{target}' cannot read the provenance of {descriptor}, so its "
            f"embedded_source descriptors record no authored location: {exc}\n"
            f"  {STALE_TREE_HINT}"
        ]
    return []


def embedded_source_objects(doc: object) -> list[dict]:
    """Every object of one descriptor document that names a source to embed.

    A KDP carries one object per inline entry of `kernelDescriptors`, and a
    standalone UKD is one object at the document root. Each holds its own
    `kernel_source` and `id`, which keys its provenance in the sidecar.
    """
    if not isinstance(doc, dict):
        return []
    candidates = [doc]
    entries = doc.get("kernelDescriptors")
    if isinstance(entries, list):
        candidates.extend(entry for entry in entries if isinstance(entry, dict))
    named = []
    for candidate in candidates:
        kernel_source = candidate.get("kernel_source")
        if (
            isinstance(kernel_source, dict)
            and kernel_source.get("kind") == EMBEDDED_SOURCE_KIND
        ):
            named.append(candidate)
    return named


def check_object(
    obj: dict,
    provenance: dict,
    descriptor: Path,
    target: str,
    table: dict[str, str],
    source_roots: dict[str, str],
) -> list[str]:
    """Check one embedded_source object against the key table."""
    key = obj["kernel_source"].get("source_file")
    if not isinstance(key, str) or not key:
        return [
            f"{descriptor}: an embedded_source descriptor of target '{target}' "
            f"names no source_file.\n  {STALE_TREE_HINT}"
        ]

    absent = [
        f"provenance.{field}"
        for field in PROVENANCE_FIELDS
        if not isinstance(provenance.get(field), str) or not provenance[field]
    ]
    if absent:
        return [
            f"{descriptor}: the embedded_source descriptor of '{key}' does not "
            f"record {', '.join(absent)}. Target '{target}' has no authored "
            f"location to check the key against.\n"
            f"  {STALE_TREE_HINT}"
        ]

    label = provenance["source_label"]
    if label not in source_roots:
        known = ", ".join(sorted(source_roots)) or "none"
        return [
            f"target '{target}' cannot resolve the source label '{label}' of "
            f"the embedded_source descriptor of '{key}'.\n"
            f"  descriptor: {descriptor}\n"
            f"  known labels: {known}\n"
            f"  Wire the pack that writes this descriptor, so the check learns "
            f"its source root."
        ]

    if key not in table:
        return [
            f"target '{target}' embeds no source under the key '{key}'.\n"
            f"  descriptor: {descriptor}\n"
            f"  Register the source under that key, or drop the descriptor.\n"
            f"  {STALE_TREE_HINT}"
        ]

    registered = table[key]
    authored = authored_path(
        source_roots[label], provenance["rel_dir"], provenance["source_file"]
    )
    for text, what in (
        (authored, "the authored location"),
        (registered, "the registered path"),
    ):
        problem = path_spelling_error(text, what)
        if problem:
            return [
                f"target '{target}' cannot compare the key '{key}': {problem}\n"
                f"  descriptor: {descriptor}\n"
                f"  The two paths compare by segment, so each one must be "
                f"absolute and free of '..'."
            ]

    if path_segments(authored) != path_segments(registered):
        return [
            f"target '{target}' embeds the key '{key}' from outside its authored "
            f"location.\n"
            f"  authored location: {authored}\n"
            f"  registered path: {registered}\n"
            f"  descriptor: {descriptor}\n"
            f"  {STALE_TREE_HINT}"
        ]

    return []


def verify(
    target: str,
    manifest: Path | None,
    roots: list[Path],
    source_roots: dict[str, str],
    pack_stamps: list[Path] | None = None,
    provenance_roots: list[Path] | None = None,
) -> tuple[list[str], int, int]:
    """Check one target against every staged root it serves.

    `provenance_roots`, when given, pairs one provenance root with each staged
    root, in order. Return the failures, the number of embedded_source
    descriptors checked and the number of keys in the table. The two counts
    distinguish a pass that examined descriptors from a pass over nothing.
    """
    if provenance_roots and len(provenance_roots) != len(roots):
        raise ValueError(
            f"{len(provenance_roots)} provenance root(s) for {len(roots)} staged "
            "descriptor root(s); name one per staged root, in the same order, or "
            "none."
        )
    table = read_key_manifest(manifest)
    failures = stamped_root_failures(pack_stamps or [])
    checked = 0
    for root, provenance_root in zip(roots, provenance_roots or [None] * len(roots)):
        for descriptor in descriptor_files(root):
            try:
                doc = json.loads(descriptor.read_text(encoding="utf-8"))
            except (OSError, ValueError, RecursionError) as exc:
                failures.append(f"{descriptor}: cannot read the descriptor: {exc}")
                continue
            objects = embedded_source_objects(doc)
            if not objects:
                continue
            checked += len(objects)
            problems = attach_provenance(descriptor, doc, target, root, provenance_root)
            if problems:
                failures.extend(problems)
                continue
            for obj in objects:
                provenance = obj.get("provenance")
                failures.extend(
                    check_object(
                        obj,
                        provenance if isinstance(provenance, dict) else {},
                        descriptor,
                        target,
                        table,
                        source_roots,
                    )
                )
    return failures, checked, len(table)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="hkp_verify_embedded_sources",
        description=(
            "Check that a binary embeds every kernel source the staged "
            "embedded_source descriptors name, from the authored location each "
            "one records."
        ),
    )
    ap.add_argument(
        "--target",
        required=True,
        help="The build target under check. Named in every diagnostic.",
    )
    ap.add_argument(
        "--key-manifest",
        default=None,
        help=(
            "The 'key<TAB>absolute file' table the build wrote for the target. "
            "An absent file reads as an empty table. Omit it entirely for a target "
            "that registers no kernel for embedding, so that a target with no table "
            "is not spelled as a path to a file nothing writes."
        ),
    )
    ap.add_argument(
        "--staged-descriptor-root",
        action="append",
        default=[],
        dest="staged_descriptor_roots",
        help=(
            "A staged descriptor root the target serves; repeatable. Walked "
            "recursively over every arch shard. An absent root contributes nothing."
        ),
    )
    ap.add_argument(
        "--pack-stamp",
        action="append",
        default=[],
        dest="pack_stamps",
        help=(
            "The stamp file of one wired pack; repeatable. A stamp that is "
            "present asserts that the root holding it -- the stamp's own "
            "directory -- holds at least one descriptor. Omit it for a pack "
            "that is not wired, so a dormant root is not held to the rule."
        ),
    )
    ap.add_argument(
        "--source-root",
        action="append",
        default=[],
        dest="source_roots",
        help=(
            "'<label>=<absolute path>' for one packed authored root; repeatable. "
            "A descriptor resolves its own root through provenance.source_label."
        ),
    )
    ap.add_argument(
        "--provenance-root",
        action="append",
        default=[],
        dest="provenance_roots",
        help=(
            "Where the sidecars of one staged root live when they are not beside "
            "its descriptors; repeatable, paired in order with "
            "--staged-descriptor-root, so give it once per staged root or not at "
            "all. The sidecar of <staged root>/<rel>/foo.kdp.json is "
            "<provenance root>/<rel>/foo.kdp.provenance.json.gz."
        ),
    )
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)

    try:
        source_roots = dict(parse_source_root(text) for text in args.source_roots)
        failures, checked, keys = verify(
            args.target,
            Path(args.key_manifest) if args.key_manifest else None,
            [Path(root) for root in args.staged_descriptor_roots],
            source_roots,
            [Path(stamp) for stamp in args.pack_stamps],
            [Path(root) for root in args.provenance_roots],
        )
    except (OSError, ValueError) as exc:
        print(f"hkp_verify_embedded_sources: {exc}", file=sys.stderr)
        return 1

    if failures:
        for failure in failures:
            print(f"hkp_verify_embedded_sources: {failure}", file=sys.stderr)
        return 1

    # Always, including both counts at zero: the line is the evidence the step ran.
    print(
        f"hkp_verify_embedded_sources: {args.target}: {checked} embedded_source "
        f"descriptors checked against {keys} table keys"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
