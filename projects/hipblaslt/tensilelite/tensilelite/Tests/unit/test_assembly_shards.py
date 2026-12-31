# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import pytest

from tensilelite.create_library import assembly_shards as shards
from tensilelite.create_library.run import KernelCodeGenResult

pytestmark = pytest.mark.unit


def test_shared_objects_join_components_independent_of_discovery_order():
    links = {"a": ["x"], "b": ["y"], "c": ["x", "y"], "d": ["z"]}
    parts = shards.partition(links, 2)
    assert parts == [
        shards.Shard({"a", "b", "c"}, {"x", "y"}),
        shards.Shard({"d"}, {"z"}),
    ]
    assert parts == shards.partition(dict(reversed(links.items())), 2)
    with pytest.raises(ValueError, match="independent groups"):
        shards.partition(links, 3)


@pytest.fixture
def assembly(tmp_path):
    parts = shards.partition({"a.co": ["x"], "b.co": ["y"]}, 2)
    for index, part in enumerate(parts):
        root = tmp_path / f"shard-{index}"
        directory = root / "library" / "gfx1250"
        directory.mkdir(parents=True)
        (name,) = part.kernels
        (output,) = part.outputs
        (directory / output).write_bytes(name.encode())
        result = KernelCodeGenResult(0, None, None, name, output, (12, 5, 0), 32, 1, 2, 3)
        shards.writeShard(root, "signature", index, 2, part, [result])
    dest = tmp_path / "joined"
    dest.mkdir()
    return tmp_path, dest, parts


def test_shards_restore_per_kernel_results_and_linked_files(assembly):
    root, dest, parts = assembly
    results = shards.readShards(root, dest, "signature", parts)
    assert {name: r["targetObjFilename"] for name, r in results.items()} == {
        "x": "a.co",
        "y": "b.co",
    }
    assert {p.name: p.read_bytes() for p in dest.iterdir()} == {"a.co": b"x", "b.co": b"y"}


@pytest.mark.parametrize("failure", ["missing", "damaged", "stale", "wrong-shard"])
def test_invalid_assembly_fails_before_installing_any_output(assembly, failure):
    root, dest, parts = assembly
    signature = "signature"
    if failure == "missing":
        (root / "shard-1" / "shard.json.gz").unlink()
    elif failure == "damaged":
        (root / "shard-1" / "library" / "gfx1250" / "b.co").write_bytes(b"other code")
    elif failure == "stale":
        signature = "different-build"
    else:
        first = root / "shard-0" / "shard.json.gz"
        (root / "shard-1" / "shard.json.gz").write_bytes(first.read_bytes())
    with pytest.raises((ValueError, FileNotFoundError)):
        shards.readShards(root, dest, signature, parts)
    assert not list(dest.iterdir())


def test_fingerprint_allows_relocation_but_requires_identical_logic_and_build(tmp_path):
    def signature(directory, jobs, build="revision-a", contents="logic"):
        directory.mkdir(exist_ok=True)
        logic = directory / "input.yaml"
        logic.write_text(contents)
        args = {"LogicPath": str(directory), "CpuThreads": jobs}
        return shards.fingerprint(build, args, [logic], [], [], {})

    expected = signature(tmp_path / "worker", 80)
    assert signature(tmp_path / "finalizer", 40) == expected
    assert signature(tmp_path / "worker", 80, build="revision-b") != expected
    assert signature(tmp_path / "worker", 80, contents="other logic") != expected
