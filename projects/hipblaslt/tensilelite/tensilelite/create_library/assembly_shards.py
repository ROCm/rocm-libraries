# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Divide a complete gfx1250 link plan among independent assembly workers."""

import gzip
import hashlib
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Shard:
    outputs: set[str] = field(default_factory=set)
    kernels: set[str] = field(default_factory=set)

    def include(self, other):
        self.outputs.update(other.outputs)
        self.kernels.update(other.kernels)


def partition(links, count):
    """Keep all outputs sharing an input together, including transitive aliases."""
    owners = {}
    components = {}
    for output, kernels in sorted(links.items()):
        parents = {owners[k] for k in kernels if k in owners}
        component = Shard({output}, set(kernels))
        for parent in parents:
            component.include(components.pop(parent))
        components[output] = component
        for kernel in component.kernels:
            owners[kernel] = output

    if not 2 <= count <= len(components):
        raise ValueError(f"Cannot split {len(components)} independent groups into {count} shards")
    parts = [Shard() for _ in range(count)]
    for component in sorted(components.values(), key=lambda c: -len(c.kernels)):
        min(parts, key=lambda p: len(p.kernels)).include(component)
    return parts


def _fileDigest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(buildId, args, logicFiles, toolchain, groups, links):
    """Bind results to the CI source revision, inputs and placement on any checkout path."""
    local = {
        "CpuThreads",
        "PrintLevel",
        "KeepBuildTmp",
        "LogicPath",
        "OutputPath",
        "CxxCompiler",
        "CCompiler",
        "OffloadBundler",
        "Assembler",
    }
    options = {key: value for key, value in args.items() if key not in local}
    versions = [(str(tool.version), str(tool.rocm_version)) for tool in toolchain]
    digest = hashlib.sha256(
        json.dumps([buildId, options, versions, links], sort_keys=True).encode()
    )
    for filename in logicFiles:
        path = Path(filename)
        digest.update(path.relative_to(args["LogicPath"]).as_posix().encode())
        digest.update(_fileDigest(path).encode())
    for group in sorted(groups, key=lambda g: g.baseName):
        digest.update(json.dumps([group.baseName, group.key]).encode())
    return digest.hexdigest()


def writeShard(output, signature, index, count, part, results):
    directory = output / "library" / "gfx1250"
    records = {result.name: result._asdict() for result in results}
    if (
        records.keys() != part.kernels
        or len(records) != len(results)
        or any(r.err for r in results)
    ):
        raise RuntimeError(f"Failed or missing kernels in shard {index}")
    if {p.name for p in directory.glob("*.co")} != part.outputs:
        raise RuntimeError(f"Unexpected code object set in shard {index}")
    hashes = {name: _fileDigest(directory / name) for name in sorted(part.outputs)}
    manifest = {"build": [signature, index, count], "objects": hashes, "results": records}
    temporary = output / "shard.json.gz.tmp"
    with gzip.open(temporary, "wt", compresslevel=1) as stream:
        json.dump(manifest, stream)
    temporary.replace(output / "shard.json.gz")


def readShards(root, destination, signature, parts):
    """Check every shard against our own plan before installing any code objects."""
    records = {}
    sources = []
    for index, part in enumerate(parts):
        directory = root / f"shard-{index}"
        with gzip.open(directory / "shard.json.gz", "rt") as stream:
            manifest = json.load(stream)
        if manifest["build"] != [signature, index, len(parts)]:
            raise ValueError(f"Build or plan mismatch for shard {index}")
        results = manifest["results"]
        if results.keys() != part.kernels or any(
            r["err"] or r["name"] != key for key, r in results.items()
        ):
            raise ValueError(f"Kernel coverage mismatch for shard {index}")
        if manifest["objects"].keys() != part.outputs:
            raise ValueError(f"Code object coverage mismatch for shard {index}")
        records.update(results)
        for name in sorted(part.outputs):
            source = directory / "library" / "gfx1250" / name
            if not source.stat().st_size or _fileDigest(source) != manifest["objects"][name]:
                raise ValueError(f"Damaged code object in shard {index}: {name}")
            sources.append(source)
    for source in sources:
        shutil.copyfile(source, destination / source.name)
    return records
