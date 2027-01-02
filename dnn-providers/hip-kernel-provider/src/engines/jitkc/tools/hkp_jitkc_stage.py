#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT
"""Stages one jitKC engine's generated catalog into the provider's product arch content root.

cmake/HkpJitkc.cmake runs it after the product pack (which wipes the content root) and after `jitkc hipdnn --aot`
wrote the catalog. The descriptor packer is used as develop ships it; it has no `jitkc` kernel source kind, so the
catalog is split:

1. The AOT half (every KDP whose UKDs are `hsaco` objects, and the UED/UDD/UMD/KMD/UHD) is placed at
   jitkc/<name>/ of a private source root and packed with hkp_pack.py into a private output root, archive group
   jitkc_<name>, so its objects land in a kpack of their own.
2. Each packed arch shard is merged into the content root. A file another pack wrote there is an error, never
   overwritten.
3. The JIT KDPs (every UKD `jitkc`) and the descriptor bundle (*.jitkcd.json, the kernel files, jitkc_modules/**
   and each auxiliary's jitkc_aux/<name>/**) are copied beside the packed KDPs, where the adapter resolves them.
   A JIT KDP goes to each shard whose processor its `arch` names, with its `arch` (and any UKD's own) narrowed to
   that processor, as the packer narrows a prebuilt KDP. A generic target's JIT KDP lists the members, and its
   UKDs carry `jitkc_target` (the generic target), which staging leaves as it is: the adapter compiles each entry
   for its `jitkc_target`, else for the device's processor. A JIT KDP whose `arch` names a generic target
   (--generic-targets-json, the table the packer reads) is an error, so no pack in a shard is stamped with a
   generic target's name.
4. A shard the pack wrote nothing for (no AOT KDP reaches it: an AOT_SELECT none catalog, or an arch with no AOT
   variant) still gets the engine's descriptors (UED, UDD, UMD, KMD, UHD) when a JIT KDP reaches it. The packer
   copies those unchanged, so they are copied here as they are.

The files it wrote are listed in --record (outside the content root): the next run removes them first, so a catalog
change restages without a product repack. The stamp is written last, also outside the content root.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


class StageError(Exception):
    pass


def kernel_sources(kdp):
    return [
        k.get("kernel_source", {}).get("kind") for k in kdp.get("kernelDescriptors", [])
    ]


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise StageError("%s: not readable JSON (%s)" % (path, e))


def is_jit_kdp(path):
    if not path.name.endswith(".kdp.json"):
        return False
    kinds = kernel_sources(read_json(path))
    if kinds and all(kind == "jitkc" for kind in kinds):
        return True
    if "jitkc" in kinds:
        raise StageError(
            "%s mixes jitkc and other kernel sources; jitkc hipdnn writes them apart"
            % path
        )
    return False


def bundle_files(catalog):
    """The descriptor bundle: every .jitkcd.json, the kernel files, jitkc_modules/**, and each auxiliary's
    jitkc_aux/<name>/** (its descriptor, kernel file and its own jitkc_modules/)."""
    out = set(catalog.rglob("*.jitkcd.json")) | set(catalog.rglob("*.jitkc"))
    for tree in ("jitkc_modules", "jitkc_aux"):
        root = catalog / tree
        if root.is_dir():
            out.update(p for p in root.rglob("*") if p.is_file())
    return out


def read_generics(path):
    """{generic target: [member processors]} from the plugin SDK's generic-targets JSON."""
    doc = read_json(path)
    generics = doc.get("generics") if isinstance(doc, dict) else None
    if not isinstance(generics, dict):
        raise StageError("%s has no `generics` object" % path)
    return {name: set(members) for name, members in generics.items()}


def generic_stamps(doc, generics):
    """The generic target names a JIT KDP's `arch` or a UKD's own `arch` carries."""
    lists = [doc.get("arch", [])] + [
        ukd["arch"]
        for ukd in doc.get("kernelDescriptors", [])
        if isinstance(ukd, dict) and isinstance(ukd.get("arch"), list)
    ]
    return sorted({e for arch in lists for e in arch if e in generics})


def narrowed_jit_kdp(doc, shard):
    """The JIT KDP `doc` as staged into `shard`, or None when its `arch` does not name the shard. The KDP's `arch`
    and any UKD's own `arch` become [shard]; a UKD whose own `arch` does not name the shard is left out. Every
    other field, `jitkc_target` among them, stays as it is."""
    if shard not in doc["arch"]:
        return None
    out = dict(doc, arch=[shard])
    ukds = []
    for ukd in doc.get("kernelDescriptors", []):
        if isinstance(ukd, dict) and isinstance(ukd.get("arch"), list) and ukd["arch"]:
            if shard not in ukd["arch"]:
                continue
            ukd = dict(ukd, arch=[shard])
        ukds.append(ukd)
    out["kernelDescriptors"] = ukds
    return out


def unstage(record, content_root):
    """Removes the files the previous run staged (listed in record, relative to the content root)."""
    if not record.is_file():
        return
    for rel in record.read_text(encoding="utf-8").splitlines():
        if rel:
            path = content_root / rel
            if path.is_file():
                path.unlink()
    record.unlink()


def place(source, dest, content_root, written):
    if dest.exists():
        raise StageError(
            "%s exists: another pack wrote it into the content root" % dest
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(source, Path):
        shutil.copy2(source, dest)
    else:
        dest.write_text(source, encoding="utf-8")
    written.append(dest.relative_to(content_root).as_posix())


def stage(a):
    arches = [x for x in a.arches.replace(";", ",").split(",") if x]
    if not arches:
        raise StageError("no arch to stage")
    generics = read_generics(a.generic_targets_json)
    sub = Path("jitkc") / a.name
    src_root = a.work / "src"
    packed = a.work / "packed"
    shutil.rmtree(a.work, ignore_errors=True)
    (src_root / sub).mkdir(parents=True)

    bundle = bundle_files(a.catalog)
    jit_kdps = []
    descriptors = []
    aot_kdps = 0
    for path in sorted(p for p in a.catalog.rglob("*") if p.is_file()):
        if path in bundle or path.name.endswith((".manifest.json", ".d")):
            continue
        if is_jit_kdp(path):
            doc = read_json(path)
            arch = doc.get("arch")
            if not isinstance(arch, list) or not arch:
                raise StageError(
                    "%s has no `arch` list; a JIT KDP ships only to the shards it names"
                    % path
                )
            stamps = generic_stamps(doc, generics)
            if stamps:
                raise StageError(
                    "%s names the generic target(s) %s in `arch`; a JIT KDP lists processors, and a"
                    " generic target's entries name it in jitkc_target"
                    % (path, ", ".join(stamps))
                )
            jit_kdps.append((path, doc))
            continue
        if path.name.endswith(".kdp.json"):
            aot_kdps += 1
        elif path.name.endswith(".json"):
            descriptors.append(path)
        dest = src_root / sub / path.relative_to(a.catalog)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)

    if aot_kdps:
        cmd = [
            a.python,
            str(a.pack_tool),
            "--source-root",
            str(src_root),
            "--out-root",
            str(packed),
            "--inter-root",
            str(a.work / "inter"),
            "--arches",
            ",".join(arches),
            "--group",
            "jitkc_" + a.name,
            "--source-label",
            "jitkc_" + a.name,
            "--generic-targets-json",
            str(a.generic_targets_json),
        ] + [x for x in a.pack_args if x != "--"]
        print("hkp_jitkc_stage: " + " ".join(cmd), flush=True)
        if subprocess.run(cmd).returncode != 0:
            raise StageError("hkp_pack.py failed on %s" % src_root)

    unstage(a.record, a.content_root)
    written = []
    try:
        for arch in arches:
            shard = packed / arch
            dest_shard = a.content_root / arch
            engine_dir = dest_shard / sub
            staged = [
                (path, doc)
                for path, doc in (
                    (path, narrowed_jit_kdp(doc, arch)) for path, doc in jit_kdps
                )
                if doc is not None
            ]
            if shard.is_dir():
                for path in sorted(p for p in shard.rglob("*") if p.is_file()):
                    place(
                        path,
                        dest_shard / path.relative_to(shard),
                        a.content_root,
                        written,
                    )
            elif staged:
                # No AOT KDP reached this shard, so the pack wrote nothing for it; the JIT entries still
                # need the engine's descriptors.
                for path in descriptors:
                    place(
                        path,
                        engine_dir / path.relative_to(a.catalog),
                        a.content_root,
                        written,
                    )
            else:
                raise StageError(
                    "neither the pack nor a JIT KDP reaches %s, which the catalog compiled for"
                    % arch
                )
            for path, doc in staged:
                place(
                    json.dumps(doc, indent=2) + "\n",
                    engine_dir / path.relative_to(a.catalog),
                    a.content_root,
                    written,
                )
            for path in sorted(bundle):
                place(
                    path,
                    engine_dir / path.relative_to(a.catalog),
                    a.content_root,
                    written,
                )
    finally:
        a.record.parent.mkdir(parents=True, exist_ok=True)
        a.record.write_text("".join(r + "\n" for r in written), encoding="utf-8")
    print(
        "hkp_jitkc_stage: jitkc:%s staged %d file(s) for %s"
        % (a.name, len(written), ", ".join(arches))
    )


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--catalog",
        required=True,
        type=Path,
        help="the jitkc hipdnn --aot output directory",
    )
    ap.add_argument("--name", required=True, help="the engine's NAME (jitkc:<name>)")
    ap.add_argument(
        "--arches",
        required=True,
        help="comma-separated processors to stage",
    )
    ap.add_argument(
        "--work", required=True, type=Path, help="a private work directory (wiped)"
    )
    ap.add_argument(
        "--content-root", required=True, type=Path, help="the product arch content root"
    )
    ap.add_argument(
        "--record",
        required=True,
        type=Path,
        help="the list of staged files, outside the root",
    )
    ap.add_argument(
        "--stamp", required=True, type=Path, help="touched last, outside the root"
    )
    ap.add_argument(
        "--generic-targets-json",
        required=True,
        type=Path,
        help="the plugin SDK's generic-targets JSON (also passed to the packer)",
    )
    ap.add_argument("--python", required=True)
    ap.add_argument("--pack-tool", required=True, type=Path)
    ap.add_argument(
        "pack_args",
        nargs=argparse.REMAINDER,
        help="-- then hkp_pack.py's toolchain arguments",
    )
    a = ap.parse_args()
    if a.stamp.exists():
        a.stamp.unlink()
    try:
        stage(a)
    except StageError as e:
        print("hkp_jitkc_stage: jitkc:%s: %s" % (a.name, e), file=sys.stderr)
        return 1
    a.stamp.parent.mkdir(parents=True, exist_ok=True)
    a.stamp.write_text("", encoding="utf-8")
    os.utime(a.stamp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
