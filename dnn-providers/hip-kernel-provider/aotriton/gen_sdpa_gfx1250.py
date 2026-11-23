# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Compile or audit the dense hipDNN gfx1250 attention pack, without a GPU."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from hashlib import sha256
from importlib import metadata
import json
import multiprocessing
import os
from pathlib import Path
import re
import struct
import sys
from tempfile import TemporaryDirectory
from uuid import UUID, uuid5

from _schedule import (
    GRID_CU_MULTIP,
    OPTIONS,
    SEQ_BINS,
    TUNED_WARPS,
    Instance,
    instances,
)

HERE = Path(__file__).resolve().parent
PROVIDER = HERE.parent
CONTENT = PROVIDER / "src/engines/kernel_ingestor_engine/descriptors/AOTriton"
PACKAGING = PROVIDER / "descriptor-packaging/python"
sys.path.insert(0, str(PACKAGING))
from hkp_pack import kernel_signature as elf_metadata
from hkp_pack.errors import HkpPackError

ARCH = "gfx1250"
OP = "sdpa_gfx1250"
AOTRITON_COMMIT = "a363e56bfbb1a208b9af6cc21915e4fdb17d1320"
TRITON_VERSION = "3.9.0"
WAVE_SIZE = 32
MAX_LDS = 320 * 1024
ELF_MACH_GFX1250 = 0x49
KDP = "inline.kdp.json"
PACK_ID = "653348a3-18f2-5664-b566-6b26b0905a71"
ENGINE_ID = "7a780385-4512-5bbd-8125-a6009ac01b72"
DISPATCH_ID = "fc197010-edb0-5cb7-a800-3a29da65044e"
MATCHER_ID = "9cfe3ebc-061e-5a34-9f6e-5f4ac69c02a9"
KMD_ID = "533b1a66-e6a7-53d3-b124-97d855fc6b0a"

STRIDES = tuple(
    f"stride_{tensor}{axis}"
    for tensor, axes in (("q", "zhm"), ("k", "zhn"), ("v", "zhk"), ("o", "zhm"))
    for axis in axes
)
LSE_STRIDES = ("stride_lz", "stride_lh", "stride_lm")
SCRATCH_PARAMS = ("global_scratch", "profile_scratch")


class GenerationError(RuntimeError):
    pass


def _params(row: Instance) -> dict[str, str]:
    ptr = "*" + row.dtype
    params = {
        "Q": ptr,
        "K": ptr,
        "V": ptr,
        "Sm_scale": "fp32",
        "L": "*fp32",
        "Out": ptr,
    }
    params.update(dict.fromkeys(STRIDES, "i64"))
    params.update(
        dict.fromkeys(
            ("Num_head_q", "Num_head_k", "Max_seqlen_q", "Max_seqlen_k"), "i32"
        )
    )
    if row.padded_head:
        params.update(Hdim_qk="i32", Hdim_vo="i32")
    if row.persistent_type:
        params.update(persistent_atomic_counter="*i32", Batch="i32")
    params.update(dict.fromkeys(LSE_STRIDES, "i64"))
    return params


def _constants(row: Instance) -> dict[str, int | bool]:
    const = dict.fromkeys(
        """B A Q_descale K_descale P_scale P_descale V_descale
        stride_bz stride_bh stride_bm stride_bn stride_az stride_ah
        Varlen_bits seqinfo_q0 seqinfo_k0 seqinfo_q1 seqinfo_k1
        dropout_p philox_seed_ptr philox_offset1 philox_offset2 philox_seed_output
        philox_offset_output encoded_softmax Window_left Window_right Num_CU""".split(),
        0,
    )
    const.update(
        dict.fromkeys(
            ("stride_qk", "stride_kk", "stride_vn", "stride_on", "NUM_XCDS"), 1
        )
    )
    const.update(
        BLOCK_DMODEL=row.head_dim_max,
        PADDED_HEAD=bool(row.padded_head),
        ENABLE_DROPOUT=False,
        RETURN_ENCODED_SOFTMAX=False,
        CAUSAL_TYPE=row.causal_type,
        BIAS_TYPE=0,
        USE_ALIBI=False,
        INT8=False,
        INT8_KV=False,
        USE_P_SCALE=False,
        PERSISTENT_TYPE=row.persistent_type,
        GRID_CU_MULTIP=GRID_CU_MULTIP,
        BLOCK_M=row.block_m,
        BLOCK_N=row.block_n,
        PRE_LOAD_V=True,
        HIPDNN_DENSE=True,
    )
    if not row.padded_head:
        const.update(Hdim_qk=row.head_dim_max, Hdim_vo=row.head_dim_max)
    if not row.persistent_type:
        const.update(persistent_atomic_counter=0, Batch=0)
    return const


def _layout(params: dict[str, str]) -> list[dict]:
    result = []
    offset = 0
    for name, ty in params.items():
        pointer = ty.startswith("*")
        size = 8 if pointer or ty == "i64" else 4
        offset = (offset + size - 1) & -size
        result.append(
            {
                "name": name,
                "kind": "global_buffer" if pointer else "by_value",
                "size": size,
                "offset": offset,
            }
        )
        offset += size
    return result


def _inspect(row: Instance, blob: bytes, shared: int) -> dict:
    where = f"{ARCH}/{row.name}.hsaco"
    elf = elf_metadata.amdgcn_object(blob, where)
    machine = struct.unpack_from("<H", elf, 18)[0]
    flags = struct.unpack_from("<I", elf, 48)[0]
    # EM_AMDGPU and e_flags: machine in the low byte, generic ISA version in the high byte.
    if machine != 224 or flags & 0xFF != ELF_MACH_GFX1250 or flags >> 24:
        raise GenerationError(
            f"{where}: expected concrete gfx1250 ELF, got machine={machine}, flags={flags:#x}"
        )
    note = elf_metadata._metadata_document(elf, where)
    target = note.get("amdhsa.target")
    if target is not None and not re.search(r"-gfx1250(?::[^ ]+)?$", str(target)):
        raise GenerationError(f"{where}: unexpected ELF note target {target!r}")
    kernels = note.get("amdhsa.kernels") or []
    if len(kernels) != 1 or kernels[0].get(".name") != "attn_fwd":
        raise GenerationError(f"{where}: expected a single exported attn_fwd kernel")
    kernel = kernels[0]
    wave = kernel.get(".wavefront_size")
    threads = kernel.get(".max_flat_workgroup_size")
    required = kernel.get(".reqd_workgroup_size")
    block_size = WAVE_SIZE * row.num_warps
    if (
        wave != WAVE_SIZE
        or threads != block_size
        or required not in (None, [block_size, 1, 1])
    ):
        raise GenerationError(
            f"{where}: unexpected wave/workgroup {wave}/{threads}/{required}"
        )
    static_lds = kernel.get(".group_segment_fixed_size")
    if type(shared) is not int or not 0 <= shared <= MAX_LDS or static_lds != 0:
        raise GenerationError(
            f"{where}: expected zero fixed LDS and valid dynamic LDS, got {static_lds}/{shared}"
        )
    if row.num_warps == TUNED_WARPS and (
        kernel[".private_segment_fixed_size"]
        or kernel[".vgpr_spill_count"]
        or kernel[".sgpr_spill_count"]
    ):
        raise GenerationError(f"{where}: tuned schedule must not spill")

    # Triton 3.9 exposes both scratch pointers as ordinary kernargs; _compile
    # verifies zero scratch allocations, so native dispatch passes nulls.
    expected = _layout(_params(row) | dict.fromkeys(SCRATCH_PARAMS, "*i8"))
    actual = elf_metadata.kernel_signature(elf, "attn_fwd", where)
    actual_layout = [{k: a[k] for k in ("kind", "size", "offset")} for a in actual]
    expected_layout = [{k: a[k] for k in ("kind", "size", "offset")} for a in expected]
    if actual_layout != expected_layout:
        raise GenerationError(
            f"{where}: explicit ABI mismatch\nexpected {expected}\nELF {actual}"
        )
    explicit_size = expected[-1]["offset"] + expected[-1]["size"]
    segment_size = kernel.get(".kernarg_segment_size")
    hidden = [
        a
        for a in kernel.get(".args", ())
        if a[".value_kind"].startswith(elf_metadata._HIDDEN_KIND_PREFIX)
    ]
    if (
        type(segment_size) is not int
        or explicit_size > segment_size
        or any(
            a[".offset"] < explicit_size or a[".offset"] + a[".size"] > segment_size
            for a in hidden
        )
    ):
        raise GenerationError(
            f"{where}: kernarg segment {segment_size} cannot hold verified explicit/hidden arguments"
        )
    fields = asdict(row)
    del fields["num_warps"]  # represented by block_size in the launch metadata
    return {
        "name": row.name,
        "metadata": fields
        | {
            "persistent_type": row.persistent_type,
            "grid_cu_multip": GRID_CU_MULTIP,
            "block_size": block_size,
            "shared_bytes": shared,
            "kernarg_size": explicit_size,
        },
        "file": where.split("/", 1)[1],
        "symbol": "attn_fwd",
        "bytes": len(blob),
        "sha256": sha256(blob).hexdigest(),
        "args": expected,
        "kernarg_segment_size": segment_size,
        "group_segment_fixed_size": static_lds,
        "wavefront_size": wave,
        "max_flat_workgroup_size": threads,
    }


def _input_digest() -> str:
    digest = sha256()
    inputs = [
        HERE / "LICENSE",
        HERE / "requirements.txt",
        *HERE.glob("*.py"),
        *(HERE / "kernels").glob("*.py"),
    ]
    for path in sorted(inputs):
        digest.update(path.relative_to(HERE).as_posix().encode() + b"\0")
        digest.update(sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _provenance() -> dict:
    # Otherwise debug sections embed absolute source paths.
    os.environ["TRITON_DISABLE_LINE_INFO"] = "1"
    triton_dist = metadata.distribution("triton")
    import triton
    from triton import knobs
    from triton.backends.amd.compiler import get_amd_codegen_revision

    if triton_dist.version != TRITON_VERSION or triton.__version__ != TRITON_VERSION:
        raise GenerationError(
            f"Triton {TRITON_VERSION} required, found {triton_dist.version}/{triton.__version__}"
        )
    if (
        knobs.compilation.override
        or knobs.amd.swap_mir
        or knobs.compilation.enable_asan
        or knobs.compilation.instrumentation_mode
    ):
        raise GenerationError(
            "Triton kernel overrides and instrumentation are not allowed for this pack"
        )
    record = triton_dist.read_text("RECORD")
    if not record:
        raise GenerationError("Triton wheel RECORD is required for compiler provenance")
    return {
        "aotriton_commit": AOTRITON_COMMIT,
        "triton_version": TRITON_VERSION,
        "triton_distribution_record_sha256": sha256(record.encode()).hexdigest(),
        "amd_codegen_revision": str(get_amd_codegen_revision()),
        "compile_target": ARCH,
        "compile_options": OPTIONS,
        "tuned_num_warps": TUNED_WARPS,
        "disable_line_info": True,
        "inputs_sha256": _input_digest(),
    }


def _compile(row: Instance) -> tuple[bytes, dict]:
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    sys.path.insert(0, str(HERE / "kernels"))
    try:
        from fwd_kernel import attn_fwd
    finally:
        sys.path.pop(0)

    params, constants = _params(row), _constants(row)
    signature = {name: params.get(name, "constexpr") for name in attn_fwd.arg_names}
    ordered_runtime = tuple(
        name for name in signature if signature[name] != "constexpr"
    )
    if (
        ordered_runtime != tuple(params)
        or set(constants) != set(signature) - params.keys()
    ):
        raise GenerationError(
            f"{row.name}: Python entrypoint no longer agrees with the native ABI"
        )
    attrs = {}
    if row.vector_aligned:
        # AOTriton promises 16-byte base alignment. The native matcher also
        # requires each FP16/BF16 row pitch to be a multiple of 8 elements.
        attrs = {
            (index,): [
                ("tt.divisibility", 16 if name in ("Q", "K", "V", "L", "Out") else 8)
            ]
            for index, name in enumerate(signature)
            if name in ("Q", "K", "V", "L", "Out") or name in STRIDES
        }
    src = ASTSource(fn=attn_fwd, constexprs=constants, signature=signature, attrs=attrs)
    try:
        compiled = triton.compile(
            src,
            target=GPUTarget("hip", ARCH, WAVE_SIZE),
            options=OPTIONS | {"num_warps": row.num_warps},
        )
    except Exception as exc:
        raise GenerationError(f"{row.name}: Triton compilation failed: {exc}") from exc
    info = compiled.metadata
    if (
        info.global_scratch_size
        or info.profile_scratch_size
        or info.num_ctas != 1
        or info.launch_cooperative_grid
    ):
        raise GenerationError(
            f"{row.name}: unsupported Triton scratch or grid options: {info}"
        )
    blob = compiled.kernel
    return blob, _inspect(row, blob, info.shared)


def _documents(records: list[dict]) -> dict:
    fields = list(records[0]["metadata"])
    return {
        "version": "1.0",
        "id": PACK_ID,
        "name": f"aotriton {OP} kernels ({ARCH})",
        "arch": [ARCH],
        "matchers": [MATCHER_ID],
        "engine": ENGINE_ID,
        "dispatch": DISPATCH_ID,
        "provenance": {
            "specialization_contract": {
                "schema_version": 1,
                "consumers": [
                    {
                        "engine_id": ENGINE_ID,
                        "kmd_id": KMD_ID,
                        "metadata_fields": [],
                        "matcher_only_fields": fields,
                        "bindings": {},
                        "vocabulary": {},
                    }
                ],
            }
        },
        "kernelDescriptors": [
            {
                "version": "1.0",
                "id": str(uuid5(UUID(PACK_ID), rec["name"])),
                "name": rec["name"],
                "arch": [ARCH],
                "kernel_source": {
                    "kind": "hsaco",
                    "file": rec["file"],
                    "symbol": rec["symbol"],
                },
                "metadata": rec["metadata"],
                "priority": (
                    200
                    if rec["metadata"]["block_size"] == WAVE_SIZE * TUNED_WARPS
                    else 100
                ),
            }
            for rec in records
        ],
    }


def _dump(doc: dict) -> str:
    return json.dumps(doc, indent=2) + "\n"


def _source_note(toolchain: dict, count: int) -> str:
    return f"""# AOTriton gfx1250 forward source

The {count} code objects in `gfx1250/` are ahead-of-time Triton kernels. The
upstream source is [ROCm/aotriton@{AOTRITON_COMMIT[:12]}](https://github.com/ROCm/aotriton/tree/{AOTRITON_COMMIT})
(`modules/flash/kernel/`), vendored with its MIT license under `aotriton/`.
The local changes specialize dense addressing, mask K/V loads outside a
causal workgroup's visible prefix, and support strided FP32 LSE with `-inf`
for fully masked rows.
The generator specializes the dense/no-bias/no-dropout functional and retains
the upstream gfx1250 exact-head tile LUT (sequence bounds {', '.join(map(str, SEQ_BINS))},
clamped to the final bin), including dynamic persistence for causal work.
Runtime (including unequal) head widths use the corresponding most frequent LUT tile.
Exact BF16/FP16 candidates include a vector-aligned form, selected only with
16-byte operand bases and Q/K/V/O strides divisible by eight elements.
Guarded four-wave candidates use static scheduling and 64-key tiles for
aligned exact D=64 short causal and D=128 long dense workloads; the upstream
LUT remains the fallback.

Compiler: Triton {TRITON_VERSION}, `{ARCH}` / wave32, {OPTIONS['num_warps']} or
{TUNED_WARPS} warps, {OPTIONS['num_stages']} stage, waves_per_eu={OPTIONS['waves_per_eu']}.
Line info is disabled to avoid embedding absolute source paths.
AMD codegen revision: `{toolchain['amd_codegen_revision']}`.
Triton distribution RECORD SHA-256: `{toolchain['triton_distribution_record_sha256']}`.
Generator inputs SHA-256: `{toolchain['inputs_sha256']}`.
Each object's hash, ELF launch geometry and argument layout are in `gfx1250/manifest.json`.

From the repository root in a clean generator environment:

```sh
python -m pip install -r dnn-providers/hip-kernel-provider/aotriton/requirements.txt
python dnn-providers/hip-kernel-provider/aotriton/gen_sdpa_gfx1250.py --arch gfx1250
python dnn-providers/hip-kernel-provider/aotriton/gen_sdpa_gfx1250.py --arch gfx1250 --check
```

Use `--out-dir` to regenerate under a clean producer root without replacing the
checked-in DVC payload. Validation does not need Triton or a GPU.
"""


def generate(root: Path, jobs: int) -> Path:
    toolchain = _provenance()
    rows = instances()
    op_dir = root / OP
    output = op_dir / ARCH
    if output.exists():
        raise GenerationError(
            f"{output} already exists; use a clean --out-dir or --check"
        )
    op_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{ARCH}-", dir=op_dir) as staging:
        stage = Path(staging) / ARCH
        stage.mkdir()
        with ProcessPoolExecutor(
            max_workers=jobs, mp_context=multiprocessing.get_context("spawn")
        ) as workers:
            builds = map(_compile, rows) if jobs == 1 else workers.map(_compile, rows)
            records = []
            for blob, record in builds:
                (stage / record["file"]).write_bytes(blob)
                records.append(record)
                print(f"verified {record['file']}", flush=True)
        manifest = {
            "manifest_version": 1,
            "arch": ARCH,
            "op": OP,
            "toolchain": toolchain,
            "instances": records,
        }
        (stage / "manifest.json").write_text(_dump(manifest), encoding="utf-8")
        (stage / KDP).write_text(_dump(_documents(records)), encoding="utf-8")
        stage.rename(output)
    (op_dir / f"{ARCH}.SOURCE.md").write_text(
        _source_note(toolchain, len(records)), encoding="utf-8"
    )
    print(f"wrote {len(records)} verified code objects and {KDP} to {output}")
    return output


def check(root: Path) -> None:
    output = root / OP / ARCH
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("manifest_version"), manifest.get("arch"), manifest.get("op")) != (
        1,
        ARCH,
        OP,
    ):
        raise GenerationError(f"{output}: incorrect manifest identity")
    toolchain = manifest["toolchain"]
    expected_toolchain = {
        "aotriton_commit": AOTRITON_COMMIT,
        "triton_version": TRITON_VERSION,
        "compile_target": ARCH,
        "compile_options": OPTIONS,
        "tuned_num_warps": TUNED_WARPS,
        "disable_line_info": True,
        "inputs_sha256": _input_digest(),
    }
    if any(toolchain.get(k) != v for k, v in expected_toolchain.items()):
        raise GenerationError(
            f"{output}: stale or inconsistent source/compiler provenance"
        )
    if not toolchain.get("amd_codegen_revision") or not re.fullmatch(
        r"[0-9a-f]{64}", toolchain.get("triton_distribution_record_sha256", "")
    ):
        raise GenerationError(f"{output}: missing wheel/codegen provenance")
    rows = instances()
    records = manifest["instances"]
    if [row.name for row in rows] != [record.get("name") for record in records]:
        raise GenerationError(
            f"{output}: missing, unexpected, or out-of-order kernel rows"
        )
    for row, record in zip(rows, records):
        path = output / f"{row.name}.hsaco"
        obj = _inspect(row, path.read_bytes(), record["metadata"]["shared_bytes"])
        if obj != record:
            raise GenerationError(
                f"{path}: manifest record does not match object and pinned variant"
            )
    expected_files = {KDP, "manifest.json", *(r["file"] for r in records)}
    if {p.name for p in output.iterdir()} != expected_files:
        raise GenerationError(f"{output}: unexpected or missing payload files")
    if (output / KDP).read_text(encoding="utf-8") != _dump(_documents(records)):
        raise GenerationError(f"{output / KDP}: stale inline descriptor pack")
    source = output.parent / f"{ARCH}.SOURCE.md"
    if source.read_text(encoding="utf-8") != _source_note(toolchain, len(records)):
        raise GenerationError(f"{source}: stale source note")
    print(f"verified {len(records)} code objects and {KDP} in {output}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", required=True, choices=(ARCH,))
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=CONTENT,
        help="producer root, not the op or arch subdirectory",
    )
    parser.add_argument("--jobs", type=int, default=1)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check", action="store_true", help="audit the pack, without Triton"
    )
    mode.add_argument(
        "--list", action="store_true", help="list all variant names, without Triton"
    )
    mode.add_argument(
        "--probe",
        metavar="NAME",
        help="compile and print one verified manifest record; do not write a pack",
    )
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    try:
        if args.list:
            print("\n".join(row.name for row in instances()))
        elif args.probe:
            row = next((row for row in instances() if row.name == args.probe), None)
            if row is None:
                parser.error(f"unknown variant {args.probe!r}; use --list")
            _provenance()
            _, record = _compile(row)
            print(_dump(record), end="")
        elif args.check:
            check(args.out_dir)
        else:
            generate(args.out_dir, args.jobs)
    except (
        GenerationError,
        HkpPackError,
        OSError,
        ValueError,
        KeyError,
        ImportError,
    ) as error:
        parser.exit(1, f"error: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
