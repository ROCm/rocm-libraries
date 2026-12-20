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
3. The JIT KDPs (every UKD `jitkc`), each narrowed to the shard's arch as the packer narrows the KDPs it passes
   through, and the descriptor bundle (*.jitkcd.json, the kernel files, jitkc_modules/**) are copied beside the
   packed KDPs, where the adapter resolves them.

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
    """The descriptor bundle: every .jitkcd.json, the kernel files, jitkc_modules/**."""
    out = set(catalog.rglob("*.jitkcd.json")) | set(catalog.rglob("*.jitkc"))
    modules = catalog / "jitkc_modules"
    if modules.is_dir():
        out.update(p for p in modules.rglob("*") if p.is_file())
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
    sub = Path("jitkc") / a.name
    src_root = a.work / "src"
    packed = a.work / "packed"
    shutil.rmtree(a.work, ignore_errors=True)
    (src_root / sub).mkdir(parents=True)

    bundle = bundle_files(a.catalog)
    jit_kdps = []
    for path in sorted(p for p in a.catalog.rglob("*") if p.is_file()):
        if path in bundle or path.name.endswith((".manifest.json", ".d")):
            continue
        if is_jit_kdp(path):
            arch = read_json(path).get("arch")
            if not isinstance(arch, list) or not arch:
                raise StageError(
                    "%s has no `arch` list; a JIT KDP ships only to the shards it names"
                    % path
                )
            jit_kdps.append(path)
            continue
        dest = src_root / sub / path.relative_to(a.catalog)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)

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
    ] + [x for x in a.pack_args if x != "--"]
    print("hkp_jitkc_stage: " + " ".join(cmd), flush=True)
    if subprocess.run(cmd).returncode != 0:
        raise StageError("hkp_pack.py failed on %s" % src_root)

    unstage(a.record, a.content_root)
    written = []
    try:
        for arch in arches:
            shard = packed / arch
            if not shard.is_dir():
                raise StageError("the pack wrote no %s shard" % arch)
            dest_shard = a.content_root / arch
            for path in sorted(p for p in shard.rglob("*") if p.is_file()):
                place(
                    path, dest_shard / path.relative_to(shard), a.content_root, written
                )
            engine_dir = dest_shard / sub
            for kdp in jit_kdps:
                doc = read_json(kdp)
                if arch not in doc["arch"]:
                    continue
                doc["arch"] = [arch]
                place(
                    json.dumps(doc, indent=2) + "\n",
                    engine_dir / kdp.relative_to(a.catalog),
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
        help="comma-separated arches the catalog compiled for",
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
