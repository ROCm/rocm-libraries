# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Generate or audit the optional AOTriton gfx1250 SDPA backward decode pack.

Install aotriton/requirements.txt to generate with pinned Triton. --check
only needs msgpack and audits existing artifacts without Triton or a GPU.
The padded MHA zero-tail candidate is omitted unless --include-padded-mha
is supplied to both generation and audit. It shares the existing decode engine.
--out-dir is the descriptor root (the directory containing AOTriton/).

Padded MHA contract: B=4, Hq=Hkv=Hv=9, Sq=1, Sk=147, Dqk=Dv=59/111,
packed BSHD BF16/FP16, packed natural-log FP32 Stats and per-batch i32 lengths.
The seven PADDED_COHORT combinations are full or top-left causal, without
ragged offsets, dropout or bias. The segment grid is (10,9,4); reduce is
(36,ceil(D/16),1). Each uses 128 threads. Segment uses 512/256 dynamic LDS
bytes for D59/D111; reduce uses 256 bytes.
Workspace is FP32 [36,10,next_power_of_two(D)], 92160/184320 bytes, under
the native 256 KiB cap and the caller's workspace limit. Both stages overwrite
all their consumed/output elements, including zero inactive gradient tails.
Generation/audit proves only payload and ABI integrity; promotion requires
new clean-install eager and independently poisoned captured-replay evidence.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import multiprocessing
from pathlib import Path
import re
import struct
import sys
from tempfile import TemporaryDirectory
from uuid import NAMESPACE_URL, UUID, uuid5

HERE = Path(__file__).resolve().parent
BACKWARD = HERE.parent
AOTRITON = BACKWARD.parent
sys.path.insert(0, str(AOTRITON))
import gen_sdpa_gfx1250 as common  # noqa: E402

ARCH = common.ARCH
OP = "sdpa_bwd_gfx1250_decode"
ENGINE_KEY = f"hipkernel:aotriton_{OP}"
DEST = Path("AOTriton/sdpa_bwd_gfx1250/decode") / ARCH
OPTIONS = {"num_warps": 4, "num_stages": 1}
THREADS = OPTIONS["num_warps"] * common.WAVE_SIZE
# The KMD has one field set for both catalog modes, including the defaulted
# padded fields on a dense-only catalog. Deriving this from selected rows
# would leave the specialization contract incomplete during packing.
MATCHER_ONLY_FIELDS = sorted((
    "heads_q", "heads_kv", "keys", "head_width", "padded_mha_zero_tails",
    "batch", "dtype", "causal_type", "kv_tile", "workspace_cap_bytes",
    "grouped_shared_bytes", "reduce_shared_bytes",
))
SYMBOLS = {"grouped": "bwd_decode_grouped", "reduce": "bwd_decode_reduce"}
PARAMS = {
    "grouped": {
        "Q": "*bf16",
        "K": "*bf16",
        "V": "*bf16",
        "O": "*bf16",
        "DO": "*bf16",
        "Stats": "*fp32",
        "DK": "*bf16",
        "DV": "*bf16",
        "Partial": "*fp32",
        "scale": "fp32",
    },
    "reduce": {"Partial": "*fp32", "DQ": "*bf16"},
}
# Every object in the protected cohort has these launch sizes. The compiler's
# dynamic LDS size is not present in the ELF note, so enforce it at generation.
SHARED_BYTES = {"grouped": 16384, "reduce": 256}
SCRATCH = ("global_scratch_size", "profile_scratch_size")
for dtype in ("bf16", "fp16"):
    segment = f"padded_{dtype}"
    reduce = f"padded_reduce_{dtype}"
    SYMBOLS[segment] = "bwd_decode_padded_mha"
    SYMBOLS[reduce] = "bwd_decode_padded_mha_reduce"
    PARAMS[segment] = {
        **dict.fromkeys(("Q", "K", "V", "O", "DO"), f"*{dtype}"),
        "Stats": "*fp32",
        **dict.fromkeys(("DQ", "DK", "DV"), f"*{dtype}"),
        "Partial": "*fp32", "QL": "*i32", "KL": "*i32", "scale": "fp32",
    }
    PARAMS[reduce] = {"Partial": "*fp32", "DQ": f"*{dtype}", "QL": "*i32"}
    SHARED_BYTES[segment] = SHARED_BYTES[reduce] = 256

# The seven zero-tail private replay witnesses, not a graph-ID dispatch rule.
# An unmeasured eighth combination (BF16 D59 top-left) is deliberately absent.
PADDED_COHORT = {
    ("bf16", 111, False): "ce372caaa75338ea",
    ("fp16", 111, False): "55a62b0ddc17bdf6",
    ("bf16", 111, True): "22bfe07faa8a57af",
    ("fp16", 111, True): "6b84e9e533af0ce0",
    ("bf16", 59, False): "94bd2db26ea508f1",
    ("fp16", 59, False): "f4706bb7b0cf744b",
    ("fp16", 59, True): "11cf4e66dc729218",
}
PADDED_WORKSPACE_CAP = 256 * 1024


def _padded_name(dtype: str, dim: int, top_left: bool) -> str:
    return f"bwd_decode_padded_mha_{dtype}_b4_h9_s147_d{dim}_{'tl' if top_left else 'full'}"


def _padded_reduce_file(dtype: str, dim: int) -> str:
    return f"bwd_decode_padded_mha_reduce_{dtype}_d{dim}.hsaco"

# Exact (Hq, Hkv, keys) tuples from the 17 offline-compiled cases in
# ../gfx1250-sdpa-tuning/decode_backward_trial.py (sibling of the checkout).
# Case IDs are the keys in the prototype's cohort manifest, not dispatch keys.
PROTOTYPE_SHA256 = "687fbe1c227c842fbc96a81e15f3c887ad28dc6a306a4fae92ba754f6a45bc06"
COHORT = {
    (32, 4, 512): "d906a8d7a0d320e0",
    (32, 8, 512): "e47f8f1855419f35",
    (64, 8, 512): "ed241bdfa2807ecd",
    (32, 4, 1024): "8657eb9f0dd96c9b",
    (64, 4, 1024): "36e9ba10da9e1779",
    (32, 8, 4096): "86c912dcaf948147",
    (64, 8, 4096): "87b312544f83a2a0",
    (32, 4, 16384): "e9441adc5c3308bd",
    (32, 8, 16384): "88422e36e2af8d27",
    (64, 4, 16384): "172865f45b195627",
    (64, 8, 16384): "b1961a776ea67d98",
    (128, 8, 16384): "072069f3ba2afd15",
    (32, 4, 32768): "075b987da56301eb",
    (32, 8, 32768): "8e9ab9eced987806",
    (64, 4, 32768): "469b3b2def8a77a9",
    (64, 8, 32768): "cf1740d03e2bbbe3",
    (128, 8, 32768): "d62d0ffb6a39dc97",
}
WIDE_COHORT = {
    (16, 16, 2048): "b722fc8e141aa631",
    (16, 2, 2048): "95d1e0f2834dd622",
    (16, 2, 16384): "62fbf1c4f6bc65d1",
}
WIDE_PROTOTYPE_SHA256 = "8970d2415c8b40715f24025332d63175014218c5a8d751588e2819bce85cb502"


def variants():
    for width, tile, cohort in ((128, 32, COHORT), (256, 16, WIDE_COHORT)):
        for hq, hkv, keys in cohort:
            yield width, tile, hq, hkv, keys


def _id(role: str) -> str:
    return str(uuid5(NAMESPACE_URL, f"{ENGINE_KEY}:{role}"))


def _name(hq: int, hkv: int, keys: int, width: int) -> str:
    suffix = "_d256" if width == 256 else ""
    return f"bwd_decode_bf16_h{hq}_hk{hkv}_s{keys}{suffix}"


def _reduce_file(keys: int, width: int) -> str:
    suffix = "_d256" if width == 256 else ""
    return f"bwd_decode_reduce_s{keys}{suffix}.hsaco"


def _jobs(include_padded_mha: bool = False) -> dict[str, tuple[str, dict[str, int | bool]]]:
    jobs = {}
    for width, tile, hq, hkv, keys in variants():
        constants = {"S": keys, "N": tile, "WIDTH": width}
        jobs[f"{_name(hq, hkv, keys, width)}_grouped.hsaco"] = (
            "grouped", {"H": hq, "G": hq // hkv, **constants}
        )
        # Reduction has no head-count specialization; share it across geometries.
        jobs.setdefault(_reduce_file(keys, width), ("reduce", constants))
    if include_padded_mha:
        for dtype, dim, top_left in PADDED_COHORT:
            width = 1 << (dim - 1).bit_length()
            jobs[f"{_padded_name(dtype, dim, top_left)}_grouped.hsaco"] = (
                f"padded_{dtype}",
                {"H": 9, "S": 147, "D": dim, "WIDTH": width, "N": 16, "TOP_LEFT": top_left},
            )
            jobs.setdefault(_padded_reduce_file(dtype, dim), (
                f"padded_reduce_{dtype}", {"D": dim, "WIDTH": width, "P": 10, "NP": 16},
            ))
    return jobs

def _shared_bytes(launch: str, constants: dict[str, int | bool]) -> int:
    if launch in ("padded_bf16", "padded_fp16") and constants["D"] == 59:
        return 512
    return SHARED_BYTES[launch]



def _inspect(file: str, launch: str, blob: bytes, constants: dict[str, int | bool]) -> dict:
    symbol = SYMBOLS[launch]
    elf = common.elf_metadata.amdgcn_object(blob, file)
    machine = struct.unpack_from("<H", elf, 18)[0]
    flags = struct.unpack_from("<I", elf, 48)[0]
    if elf != blob or machine != 224 or flags & 0xFF != common.ELF_MACH_GFX1250 or flags >> 24:
        raise common.GenerationError(f"{file}: expected a concrete {ARCH} ELF")
    note = common.elf_metadata._metadata_document(elf, file)
    if not re.search(r"-gfx1250(?::[^ ]+)?$", str(note.get("amdhsa.target"))):
        raise common.GenerationError(f"{file}: unexpected ELF target {note.get('amdhsa.target')!r}")
    kernels = note.get("amdhsa.kernels") or []
    if (
        len(kernels) != 1
        or kernels[0].get(".name") != symbol
        or kernels[0].get(".symbol") != f"{symbol}.kd"
    ):
        raise common.GenerationError(f"{file}: expected exactly one {symbol} kernel")
    kernel = kernels[0]
    wave = kernel.get(".wavefront_size")
    threads = kernel.get(".max_flat_workgroup_size")
    if (wave, threads) != (common.WAVE_SIZE, THREADS) or kernel.get(".reqd_workgroup_size") not in (
        None,
        [THREADS, 1, 1],
    ):
        raise common.GenerationError(f"{file}: unexpected wave/workgroup metadata")
    zero_fields = (
        ".group_segment_fixed_size",
        ".private_segment_fixed_size",
        ".sgpr_spill_count",
        ".vgpr_spill_count",
    )
    if any(kernel.get(field) != 0 for field in zero_fields) or kernel.get(".uses_dynamic_stack") is not False:
        raise common.GenerationError(f"{file}: unexpected fixed LDS, spill or private scratch storage")

    # Triton 3.9 reserves two explicit pointer slots even when both scratch
    # allocations have size zero. The native dispatch always passes nulls.
    expected = common._layout(PARAMS[launch] | dict.fromkeys(common.SCRATCH_PARAMS, "*i8"))
    actual = common.elf_metadata.kernel_signature(elf, symbol, file)
    fields = ("kind", "offset", "size")
    if [tuple(a[k] for k in fields) for a in actual] != [tuple(a[k] for k in fields) for a in expected]:
        raise common.GenerationError(f"{file}: explicit ABI mismatch\nexpected {expected}\nELF {actual}")
    if any(a.get("name", e["name"]) != e["name"] for a, e in zip(actual, expected)):
        raise common.GenerationError(f"{file}: unexpected explicit argument name")
    explicit_size = expected[-1]["offset"] + expected[-1]["size"]
    if (
        kernel.get(".kernarg_segment_size") != explicit_size
        or kernel.get(".kernarg_segment_align") != 8
        or len(kernel[".args"]) != len(expected)
    ):
        raise common.GenerationError(f"{file}: unexpected kernarg segment or hidden arguments")
    return {
        "file": file,
        "symbol": symbol,
        "bytes": len(blob),
        "sha256": sha256(blob).hexdigest(),
        "wavefront_size": wave,
        "max_flat_workgroup_size": threads,
        "group_segment_fixed_size": 0,
        "shared_bytes": _shared_bytes(launch, constants),
        "private_segment_fixed_size": 0,
        **dict.fromkeys(SCRATCH, 0),
        "kernarg_size": explicit_size,
        "kernarg_segment_size": explicit_size,
        "args": expected,
    }


def _compile(job: tuple[str, tuple[str, dict[str, int | bool]]]) -> tuple[bytes, dict]:
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    sys.path.insert(0, str(BACKWARD))
    try:
        import kernel
    finally:
        sys.path.pop(0)
    file, (launch, constants) = job
    entry = getattr(kernel, SYMBOLS[launch])
    params = PARAMS[launch]
    if tuple(entry.arg_names) != (*params, *constants):
        raise common.GenerationError(f"{file}: Triton entrypoint does not match the native ABI")
    try:
        obj = triton.compile(
            ASTSource(fn=entry, signature=params | dict.fromkeys(constants, "constexpr"), constexprs=constants),
            target=GPUTarget("hip", ARCH, common.WAVE_SIZE),
            options=OPTIONS,
        )
    except Exception as exc:
        raise common.GenerationError(f"{file}: offline Triton compilation failed: {exc}") from exc
    info = obj.metadata
    if info.num_ctas != 1 or info.launch_cooperative_grid or any(getattr(info, k) != 0 for k in SCRATCH):
        raise common.GenerationError(f"{file}: unsupported Triton scratch allocation or launch options")
    if info.shared != _shared_bytes(launch, constants):
        raise common.GenerationError(f"{file}: unexpected dynamic LDS size {info.shared}")
    return obj.kernel, _inspect(file, launch, obj.kernel, constants)


def _documents(objects: dict[str, dict], include_padded_mha: bool = False) -> dict:
    pack_id = _id("pack")
    descriptors = []
    for width, _, hq, hkv, keys in variants():
        name = _name(hq, hkv, keys, width)
        records = {"grouped": objects[f"{name}_grouped.hsaco"],
                   "reduce": objects[_reduce_file(keys, width)]}
        descriptors.append(
            {
                "version": "1.1",
                "id": str(uuid5(UUID(pack_id), name)),
                "name": name,
                "arch": [ARCH],
                "sources": {
                    launch: {"kind": "hsaco", "file": rec["file"], "symbol": rec["symbol"]}
                    for launch, rec in records.items()
                },
                "metadata": {
                    "heads_q": hq,
                    "heads_kv": hkv,
                    "keys": keys,
                    "head_width": width,
                    **{f"{launch}_shared_bytes": rec["shared_bytes"] for launch, rec in records.items()},
                },
                "priority": 100,
            }
        )
    if include_padded_mha:
        for dtype, dim, top_left in PADDED_COHORT:
            name = _padded_name(dtype, dim, top_left)
            records = {
                "grouped": objects[f"{name}_grouped.hsaco"],
                "reduce": objects[_padded_reduce_file(dtype, dim)],
            }
            descriptors.append({
                "version": "1.1",
                "id": str(uuid5(UUID(pack_id), name)),
                "name": name,
                "arch": [ARCH],
                "sources": {
                    launch: {"kind": "hsaco", "file": rec["file"], "symbol": rec["symbol"]}
                    for launch, rec in records.items()
                },
                "metadata": {
                    "padded_mha_zero_tails": 1, "batch": 4,
                    "heads_q": 9, "heads_kv": 9, "keys": 147,
                    "head_width": dim, "dtype": dtype,
                    "causal_type": int(top_left), "kv_tile": 16,
                    "workspace_cap_bytes": PADDED_WORKSPACE_CAP,
                    **{f"{launch}_shared_bytes": rec["shared_bytes"] for launch, rec in records.items()},
                },
                "priority": 100,
            })
    return {
        "version": "1.1",
        "id": pack_id,
        "name": f"AOTriton SDPA backward decode ({ARCH})",
        "arch": [ARCH],
        "engine": _id("engine"),
        "dispatch": _id("dispatch"),
        "matchers": [_id("matcher")],
        "provenance": {
            "specialization_contract": {
                "schema_version": 1,
                "consumers": [
                    {
                        "engine_id": _id("engine"),
                        "kmd_id": _id("kmd"),
                        "metadata_fields": [],
                        "matcher_only_fields": MATCHER_ONLY_FIELDS,
                        "bindings": {},
                        "vocabulary": {},
                    }
                ],
            }
        },
        "kernelDescriptors": descriptors,
    }


def _source_identity() -> dict:
    digest = sha256()
    for path in (
        AOTRITON / "requirements.txt",
        Path(common.__file__),
        BACKWARD / "bwd_kernel.py",
        HERE / "kernel.py",
        Path(__file__).resolve(),
    ):
        digest.update(path.relative_to(AOTRITON).as_posix().encode() + b"\0")
        digest.update(sha256(path.read_bytes()).digest())
    return {
        "aotriton_commit": common.AOTRITON_COMMIT,
        "triton_version": common.TRITON_VERSION,
        "compile_target": ARCH,
        "compile_options": OPTIONS,
        "disable_line_info": True,
        "prototype_sha256": PROTOTYPE_SHA256,
        "prototype_case_ids": list(COHORT.values()),
        "wide_prototype_sha256": WIDE_PROTOTYPE_SHA256,
        "wide_prototype_case_ids": list(WIDE_COHORT.values()),
        "padded_mha_prototype_sha256": "bca43bd1d9a9ebcdd18686e2f62d9cb3c4756b60e7a17dfcd12567221ed69864",
        "padded_mha_qualification_sha256": "8f27ef71d061b23a24cb7db9687b0abef107666b64fcc293350b0ee54d1f81fb",
        "padded_mha_prototype_case_ids": list(PADDED_COHORT.values()),
        "inputs_sha256": digest.hexdigest(),
    }


def generate(output: Path, jobs: int, include_padded_mha: bool = False) -> None:
    if output.exists():
        raise common.GenerationError(f"{output} already exists; use a clean --out-dir or --check")
    pinned = common._provenance()
    toolchain = _source_identity() | {
        key: pinned[key] for key in ("amd_codegen_revision", "triton_distribution_record_sha256")
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{ARCH}-", dir=output.parent) as staging:
        stage = Path(staging) / ARCH
        stage.mkdir()
        objects = {}
        with ProcessPoolExecutor(max_workers=jobs, mp_context=multiprocessing.get_context("spawn")) as workers:
            work = _jobs(include_padded_mha).items()
            for blob, record in (map(_compile, work) if jobs == 1 else workers.map(_compile, work)):
                file = record["file"]
                (stage / file).write_bytes(blob)
                objects[file] = record
                print(f"verified {file}", flush=True)
        manifest = {
            "manifest_version": 1,
            "arch": ARCH,
            "op": OP,
            "toolchain": toolchain,
            "objects": list(objects.values()),
        }
        (stage / "manifest.json").write_text(common._dump(manifest), encoding="utf-8")
        (stage / common.KDP).write_text(
            common._dump(_documents(objects, include_padded_mha)), encoding="utf-8"
        )
        stage.rename(output)
    print(f"wrote {len(objects)} verified objects and {common.KDP} to {output}")


def check(output: Path, include_padded_mha: bool = False) -> None:
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("manifest_version"), manifest.get("arch"), manifest.get("op")) != (1, ARCH, OP):
        raise common.GenerationError(f"{output}: incorrect manifest identity")
    toolchain = manifest["toolchain"]
    if any(toolchain.get(key) != value for key, value in _source_identity().items()):
        raise common.GenerationError(f"{output}: stale or inconsistent source/compiler provenance")
    if not toolchain.get("amd_codegen_revision") or not re.fullmatch(
        r"[0-9a-f]{64}", toolchain.get("triton_distribution_record_sha256", "")
    ):
        raise common.GenerationError(f"{output}: missing wheel/codegen provenance")
    jobs = _jobs(include_padded_mha)
    records = manifest["objects"]
    if [rec.get("file") for rec in records] != list(jobs):
        raise common.GenerationError(f"{output}: missing, unexpected, or out-of-order code objects")
    if {p.name for p in output.iterdir()} != {common.KDP, "manifest.json", *jobs}:
        raise common.GenerationError(f"{output}: unexpected or missing payload files")
    objects = {}
    for (file, (launch, constants)), record in zip(jobs.items(), records):
        # Re-read the ELF, and compare the manifest's launch values to the
        # pinned zero Triton scratch and dynamic LDS requirements.
        actual = _inspect(file, launch, (output / file).read_bytes(), constants)
        if actual != record:
            raise common.GenerationError(f"{output / file}: manifest record does not match object and ABI")
        objects[file] = actual
    if (output / common.KDP).read_text(encoding="utf-8") != common._dump(_documents(objects, include_padded_mha)):
        raise common.GenerationError(f"{output / common.KDP}: stale inline descriptor pack")
    print(f"verified {len(objects)} code objects and {common.KDP} in {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=common.CONTENT.parent, help="provider descriptor root")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--check", action="store_true", help="audit existing products without Triton")
    parser.add_argument("--include-padded-mha", action="store_true",
                        help="include the seven measured padded MHA zero-tail candidates")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    try:
        output = args.out_dir / DEST
        if args.check:
            check(output, args.include_padded_mha)
        else:
            generate(output, args.jobs, args.include_padded_mha)
    except (common.GenerationError, common.HkpPackError, OSError, ValueError,
            AttributeError, TypeError, KeyError, ImportError, struct.error) as exc:
        parser.exit(1, f"error: {exc}\n")


if __name__ == "__main__":
    main()
