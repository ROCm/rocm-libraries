# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Compile/audit dense and padded backward, including exact BF16 D111 direct dQ."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import product
import json
import multiprocessing
from pathlib import Path
import re
import struct
import sys
from tempfile import TemporaryDirectory
from uuid import NAMESPACE_URL, UUID, uuid5

HERE = Path(__file__).resolve().parent
AOTRITON = HERE.parent
sys.path.insert(0, str(AOTRITON))
import gen_sdpa_gfx1250 as common

ARCH = common.ARCH
OP = "sdpa_bwd_gfx1250"
ENGINE_KEY = "hipkernel:aotriton_sdpa_bwd_gfx1250"
OPTIONS = {"num_warps": 4, "num_stages": 1, "waves_per_eu": 2}
THREADS = common.WAVE_SIZE * OPTIONS["num_warps"]
SYMBOLS = {"prep": "bwd_preprocess", "dkdv": "bwd_kernel_dk_dv", "dq": "bwd_kernel_dq"}
SCRATCH = ("global_scratch_size", "profile_scratch_size")
GenerationError = common.GenerationError


def _id(role: str) -> str:
    return str(uuid5(NAMESPACE_URL, f"{ENGINE_KEY}:{role}"))


@dataclass(frozen=True)
class Variant:
    dtype: str
    head_dim_max: int
    causal_type: int
    short_dense: bool = False
    padded: bool = False
    # Exact packed B4/H8/S2048/D111 padded BF16 M64/N32 direct dQ.
    padded_direct_d111: bool = False
    compact_fp32: bool = False
    # Exact packed BSHD S512 cohorts: 1 = H8/D128, 2 = H16/D32.
    compact_fp32_case: int = 0
    # 1: B1 MHA; 2: runtime heads; 3: wide batch pitch; 4/5: exact rectangles.
    long_dense: int = 0

    @property
    def rect_q(self) -> int:
        return {4: 985, 5: 1024}.get(self.long_dense, 0)

    @property
    def block(self) -> int:
        wide = self.head_dim_max == 256 or (
            self.dtype == "fp32" and self.head_dim_max >= 128
        )
        return 16 if wide else 32

    def stage_block(self, stage: str) -> int:
        if self.padded_direct_d111 and stage == "dq":
            return 64
        if self.long_dense:
            if stage == "prep":
                return 128
            if self.head_dim_max == 256:
                return 16 if stage == "dkdv" else 32
            return 32 if self.causal_type and stage == "dkdv" else 64
        # The small BF16 cohort has few Q and KV CTAs. Keep the 32-key
        # dK/dV schedule, but reuse K/V over 64 query rows in dQ.
        if self.compact_fp32 and stage == "dq":
            return 32
        # S512 keeps the generic CTA tile; D32 widens only the inner reduction.
        return 64 if self.short_dense and stage == "dq" else self.block

    def options(self, stage: str) -> dict[str, int]:
        if self.padded_direct_d111 and stage == "dkdv":
            return OPTIONS | {"waves_per_eu": 0}
        if self.long_dense and not self.causal_type and stage == "dkdv":
            return OPTIONS | {"waves_per_eu": 1}
        return OPTIONS

    @property
    def name(self) -> str:
        stem = f"attn_bwd_{self.dtype}_d{self.head_dim_max}_c{self.causal_type}"
        if self.padded_direct_d111:
            return stem + "_padded_direct_d111"
        if self.short_dense:
            return stem + "_short_dense"
        if self.rect_q:
            return stem + f"_rect_q{self.rect_q}_kv62208"
        if self.long_dense:
            return stem + {1: "_long_dense", 2: "_long_gqa", 3: "_long_wide_batch"}[self.long_dense]
        if self.compact_fp32:
            return stem + "_compact_fp32"
        if self.compact_fp32_case:
            return stem + "_compact_fp32_s512"
        return stem + ("_padded" if self.padded else "")

    def filename(self, stage: str) -> str:
        # Preprocessing is identical for all three causal modes.
        if self.padded_direct_d111 and stage == "prep":
            return replace(self, padded_direct_d111=False).filename(stage)
        if stage == "prep" and self.long_dense and (self.long_dense != 1 or self.causal_type):
            return replace(self, long_dense=1, causal_type=0).filename(stage)
        stem = (
            f"attn_bwd_{self.dtype}_d{self.head_dim_max}"
            if stage == "prep" and not (self.short_dense or self.long_dense)
            else self.name
        )
        if stage == "prep" and self.padded:
            stem += "_padded"
        return f"{stem}_{stage}.hsaco"

    def symbol(self, stage: str) -> str:
        if self.padded_direct_d111 and stage != "prep":
            return SYMBOLS[stage] + "_padded_direct_d111"
        if self.long_dense and stage == "prep":
            return "bwd_preprocess_long_dense"
        if stage != "prep":
            if self.compact_fp32:
                return SYMBOLS[stage] + "_compact_fp32"
            if self.compact_fp32_case:
                return SYMBOLS[stage] + "_compact_fp32_s512"
        return SYMBOLS[stage]


def variants(include_long_dense: bool = False, include_padded_direct_d111: bool = False) -> list[Variant]:
    lowp = ("bf16", "fp16")
    widths = (32, 64, 128, 256)
    dense = [Variant(*args) for args in product((*lowp, "fp32"), widths, range(3))]
    padded = [
        Variant(*args, padded=True) for args in product(lowp, widths, range(3))
    ]
    return dense + [
        Variant("bf16", 64, 0, short_dense=True),
        Variant("fp32", 128, 0, compact_fp32=True),
        Variant("fp32", 128, 0, compact_fp32_case=1),
        Variant("fp32", 32, 0, compact_fp32_case=2),
    ] + padded + (
        [
            *(Variant("bf16", 128, 0, long_dense=k) for k in (1, 2, 3)),
            Variant("bf16", 128, 1, long_dense=2),
            Variant("bf16", 256, 1, long_dense=2),
            Variant("bf16", 256, 2, long_dense=2),
            *(Variant("bf16", 128, 0, long_dense=k) for k in (4, 5)),
        ] if include_long_dense else []
    ) + ([Variant("bf16", 128, 0, padded=True, padded_direct_d111=True)]
         if include_padded_direct_d111 else [])


def _params(row: Variant, stage: str) -> dict[str, str]:
    ptr = "*" + row.dtype
    if stage == "prep":
        return (
            {"O": ptr, "DO": ptr, "Stats": "*fp32", "L": "*fp32", "Delta": "*fp32"}
            | {
                f"stride_{tensor}{axis}": "i64"
                for tensor in ("o", "do", "stats")
                for axis in "zhm"
            }
            | dict.fromkeys(("Sq", "Dv"), "i32")
            | ({"QLengths": "*i32"} if row.padded else {})
        )
    outputs = ("DK", "DV") if stage == "dkdv" else ("DQ",)
    return (
        {"Q": ptr, "K": ptr, "V": ptr, "sm_scale": "fp32", "DO": ptr}
        | dict.fromkeys(outputs, ptr)
        | {"L": "*fp32", "Delta": "*fp32"}
        | {
            f"stride_{tensor.lower()}{axis}": "i64"
            for tensor in ("Q", "K", "V", "DO", *outputs)
            for axis in "zhm"
        }
        | dict.fromkeys(("Hq", "Hkv", "Sq", "Sk", "Dq", "Dv"), "i32")
        | ({"QLengths": "*i32", "KvLengths": "*i32"} if row.padded else {})
    )


def _inspect(row: Variant, stage: str, blob: bytes, shared: int, scratch: dict) -> dict:
    file = row.filename(stage)
    symbol = row.symbol(stage)
    elf = common.elf_metadata.amdgcn_object(blob, file)
    machine = struct.unpack_from("<H", elf, 18)[0]
    flags = struct.unpack_from("<I", elf, 48)[0]
    if machine != 224 or flags & 0xFF != common.ELF_MACH_GFX1250 or flags >> 24:
        raise GenerationError(
            f"{file}: expected concrete gfx1250 ELF, got {machine}/{flags:#x}"
        )
    note = common.elf_metadata._metadata_document(elf, file)
    target = note.get("amdhsa.target")
    if target is not None and not re.search(r"-gfx1250(?::[^ ]+)?$", str(target)):
        raise GenerationError(f"{file}: unexpected ELF note target {target!r}")
    kernels = note.get("amdhsa.kernels") or []
    if len(kernels) != 1 or kernels[0].get(".name") != symbol:
        raise GenerationError(f"{file}: expected exactly one {symbol} kernel")
    kernel = kernels[0]
    wave = kernel.get(".wavefront_size")
    threads = kernel.get(".max_flat_workgroup_size")
    required = kernel.get(".reqd_workgroup_size")
    if (wave, threads) != (common.WAVE_SIZE, THREADS) or required not in (
        None,
        [THREADS, 1, 1],
    ):
        raise GenerationError(
            f"{file}: unexpected wave/workgroup {wave}/{threads}/{required}"
        )
    fixed_lds = kernel.get(".group_segment_fixed_size")
    private = kernel.get(".private_segment_fixed_size")
    if fixed_lds != 0 or type(shared) is not int or not 0 <= shared <= common.MAX_LDS:
        raise GenerationError(
            f"{file}: invalid static/dynamic LDS {fixed_lds}/{shared}"
        )
    # HIP allocates ELF private-segment spill storage; unlike the two Triton
    # scratch buffers it is not passed as an explicit argument.
    if type(private) is not int or private < 0 or scratch != dict.fromkeys(SCRATCH, 0):
        raise GenerationError(
            f"{file}: invalid private or nonzero Triton scratch: {private}/{scratch}"
        )

    expected = common._layout(
        _params(row, stage) | dict.fromkeys(common.SCRATCH_PARAMS, "*i8")
    )
    actual = common.elf_metadata.kernel_signature(elf, symbol, file)
    keys = ("kind", "size", "offset")
    if [tuple(a[k] for k in keys) for a in actual] != [
        tuple(a[k] for k in keys) for a in expected
    ]:
        raise GenerationError(
            f"{file}: explicit ABI mismatch\nexpected {expected}\nELF {actual}"
        )
    explicit_size = expected[-1]["offset"] + expected[-1]["size"]
    segment_size = kernel.get(".kernarg_segment_size")
    if type(segment_size) is not int or segment_size < explicit_size:
        raise GenerationError(f"{file}: invalid kernarg segment size {segment_size}")
    hidden = sorted(
        (
            {"kind": arg[".value_kind"], "offset": arg[".offset"], "size": arg[".size"]}
            for arg in kernel.get(".args", ())
            if arg[".value_kind"].startswith("hidden_")
        ),
        key=lambda arg: arg["offset"],
    )
    end = explicit_size
    for arg in hidden:
        if (
            type(arg["offset"]) is not int
            or type(arg["size"]) is not int
            or arg["offset"] < end
            or arg["size"] <= 0
        ):
            raise GenerationError(
                f"{file}: invalid or overlapping hidden argument {arg}"
            )
        end = arg["offset"] + arg["size"]
        if end > segment_size:
            raise GenerationError(
                f"{file}: hidden argument exceeds kernarg segment: {arg}"
            )
    return {
        "file": file,
        "symbol": symbol,
        "bytes": len(blob),
        "sha256": sha256(blob).hexdigest(),
        "wavefront_size": wave,
        "max_flat_workgroup_size": threads,
        "reqd_workgroup_size": required,
        "group_segment_fixed_size": fixed_lds,
        "shared_bytes": shared,
        "private_segment_fixed_size": private,
        **scratch,
        "kernarg_size": explicit_size,
        "kernarg_segment_size": segment_size,
        "args": expected,
        "hidden_args": hidden,
    }


def _input_digest() -> str:
    digest = sha256()
    paths = (
        AOTRITON / "requirements.txt",
        AOTRITON / "LICENSE",
        Path(common.__file__),
        AOTRITON / "_schedule.py",
        *HERE.glob("*.py"),
        *(AOTRITON / "kernels").glob("*.py"),
    )
    for path in sorted(paths):
        digest.update(path.relative_to(AOTRITON).as_posix().encode() + b"\0")
        digest.update(sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _source_provenance(include_long_dense: bool = False, include_padded_direct_d111: bool = False) -> dict:
    return {
        "aotriton_commit": "ebcd732348ed216d98e71a18c0ae341c7742a935",
        "triton_version": common.TRITON_VERSION,
        "compile_target": ARCH,
        "compile_options": OPTIONS,
        **(
            {
                "long_dense_compile_options": {
                    stage: Variant("bf16", 128, 0, long_dense=True).options(stage)
                    for stage in SYMBOLS
                }
            }
            if include_long_dense
            else {}
        ),
        **({"padded_direct_d111_compile_options": {
            stage: Variant("bf16", 128, 0, padded=True, padded_direct_d111=True).options(stage)
            for stage in SYMBOLS
        }} if include_padded_direct_d111 else {}),
        "disable_line_info": True,
        "inputs_sha256": _input_digest(),
    }


def _provenance(include_long_dense: bool = False, include_padded_direct_d111: bool = False) -> dict:
    info = common._provenance()
    return _source_provenance(include_long_dense, include_padded_direct_d111) | {
        key: info[key]
        for key in ("amd_codegen_revision", "triton_distribution_record_sha256")
    }


def _compile(job: tuple[Variant, str]) -> tuple[bytes, dict]:
    row, stage = job
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    sys.path.insert(0, str(AOTRITON / "kernels"))
    try:
        if row.long_dense or (row.short_dense and stage != "prep"):
            import bwd_short_dense as bwd_kernel
        else:
            import bwd_kernel
    finally:
        sys.path.pop(0)
    entry = getattr(bwd_kernel, row.symbol(stage))
    params = _params(row, stage)
    constants = {"HEAD_DIM_MAX": row.head_dim_max}
    if stage == "prep":
        constants["NATURAL_STATS"] = row.short_dense or bool(row.long_dense)
    else:
        constants["CAUSAL_TYPE"] = row.causal_type
        constants["BLOCK"] = row.stage_block(stage)
        if row.short_dense or row.long_dense:
            constants["LONG_GQA"] = row.long_dense in (2, 3)
            constants["WIDE_BATCH"] = row.long_dense == 3
            constants["RECT_Q"] = row.rect_q
    # Dense variants specialize away the optional lengths, retaining their ABI.
    for name in ("QLengths", "KvLengths"):
        if name in entry.arg_names and not row.padded:
            constants[name] = None
    signature = {name: params.get(name, "constexpr") for name in entry.arg_names}
    if (
        tuple(n for n in signature if n in params) != tuple(params)
        or set(signature) != params.keys() | constants.keys()
    ):
        raise GenerationError(
            f"{row.filename(stage)}: Python entrypoint does not agree with the native ABI"
        )
    attrs = {}
    if row.padded_direct_d111 and stage != "prep":
        # Match the validated direct prototype's FP32 statistics alignment.
        attrs = {
            (i,): [("tt.divisibility", 16)]
            for i, name in enumerate(signature)
            if name in ("L", "Delta")
        }
    if row.long_dense:
        # Native dispatch verifies every operand base. Gradient matching also
        # proves packed BSHD row pitches; O/Stats retain their prep strides.
        attrs = {
            (i,): [("tt.divisibility", 16 if ty.startswith("*") else 8)]
            for i, (name, ty) in enumerate(signature.items())
            if ty.startswith("*") or (stage != "prep" and name.startswith("stride_"))
        }
    try:
        compiled = triton.compile(
            ASTSource(fn=entry, constexprs=constants, signature=signature, attrs=attrs),
            target=GPUTarget("hip", ARCH, common.WAVE_SIZE),
            options=row.options(stage),
        )
    except Exception as exc:
        raise GenerationError(
            f"{row.filename(stage)}: Triton compilation failed: {exc}"
        ) from exc
    info = compiled.metadata
    if info.num_ctas != 1 or info.launch_cooperative_grid:
        raise GenerationError(
            f"{row.filename(stage)}: unsupported Triton launch options: {info}"
        )
    blob = compiled.kernel
    return blob, _inspect(
        row, stage, blob, info.shared, {k: getattr(info, k) for k in SCRATCH}
    )


def _jobs(rows: list[Variant]) -> list[tuple[Variant, str]]:
    jobs = []
    seen = set()
    for row in rows:
        for stage in SYMBOLS:
            if stage == "prep" and (row.compact_fp32 or row.compact_fp32_case):
                continue
            filename = row.filename(stage)
            if filename not in seen:
                jobs.append((row, stage))
                seen.add(filename)
    return jobs


def _documents(rows: list[Variant], objects: dict[str, dict]) -> dict:
    descriptors = []
    pack_id = _id("pack")
    for row in rows:
        records = {stage: objects[row.filename(stage)] for stage in SYMBOLS}
        descriptors.append(
            {
                "version": "1.1",
                "id": str(uuid5(UUID(pack_id), row.name)),
                "name": row.name,
                "arch": [ARCH],
                "sources": {
                    stage: {
                        "kind": "hsaco",
                        "file": rec["file"],
                        "symbol": rec["symbol"],
                    }
                    for stage, rec in records.items()
                },
                "metadata": {
                    "dtype": row.dtype,
                    "head_dim_max": row.head_dim_max,
                    "causal_type": row.causal_type,
                    "padded": int(row.padded),
                    "block_m": row.stage_block("dq"),
                    "block_n": row.stage_block("dkdv"),
                    "block_size": THREADS,
                    **(
                        {"padded_direct_d111": 1}
                        if row.padded_direct_d111
                        else {}
                    ),
                    **(
                        {"compact_fp32_case": row.compact_fp32_case}
                        if row.compact_fp32_case
                        else {}
                    ),
                    **(
                        {"long_dense": row.long_dense, "prep_rows": row.stage_block("prep")}
                        if row.long_dense
                        else {}
                    ),
                    **{
                        f"{stage}_shared_bytes": rec["shared_bytes"]
                        for stage, rec in records.items()
                    },
                },
                "priority": 512 - row.head_dim_max
                + int(bool(row.short_dense or row.compact_fp32 or row.compact_fp32_case
                           or row.long_dense or row.padded_direct_d111))
                + int(bool(row.rect_q)),
            }
        )
    return {
        "version": "1.1",
        "id": pack_id,
        "name": f"aotriton {OP} kernels ({ARCH})",
        "arch": [ARCH],
        "matchers": [_id("matcher")],
        "engine": _id("engine"),
        "dispatch": _id("dispatch"),
        "provenance": {
            "specialization_contract": {
                "schema_version": 1,
                "consumers": [
                    {
                        "engine_id": _id("engine"),
                        "kmd_id": _id("kmd"),
                        "metadata_fields": [],
                        "matcher_only_fields": [
                            *descriptors[0]["metadata"],
                            "compact_fp32_case",
                            "long_dense",
                            "prep_rows",
                            "padded_direct_d111",
                        ],
                        "bindings": {},
                        "vocabulary": {},
                    }
                ],
            }
        },
        "kernelDescriptors": descriptors,
    }


def generate(root: Path, jobs: int, include_long_dense: bool = False,
             include_padded_direct_d111: bool = False) -> None:
    toolchain = _provenance(include_long_dense, include_padded_direct_d111)
    rows = variants(include_long_dense, include_padded_direct_d111)
    output = root / OP / ARCH
    if output.exists():
        raise GenerationError(
            f"{output} already exists; use a clean --out-dir or --check"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{ARCH}-", dir=output.parent) as staging:
        stage = Path(staging) / ARCH
        stage.mkdir()
        objects = {}
        with ProcessPoolExecutor(
            max_workers=jobs, mp_context=multiprocessing.get_context("spawn")
        ) as workers:
            builds = (
                map(_compile, _jobs(rows))
                if jobs == 1
                else workers.map(_compile, _jobs(rows))
            )
            for blob, record in builds:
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
            common._dump(_documents(rows, objects)), encoding="utf-8"
        )
        stage.rename(output)
    print(f"wrote {len(objects)} verified code objects and {common.KDP} to {output}")


def check(root: Path, include_long_dense: bool = False, include_padded_direct_d111: bool = False) -> None:
    output = root / OP / ARCH
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("manifest_version"), manifest.get("arch"), manifest.get("op")) != (
        1,
        ARCH,
        OP,
    ):
        raise GenerationError(f"{output}: incorrect manifest identity")
    toolchain = manifest["toolchain"]
    if any(toolchain.get(k) != v for k, v in
           _source_provenance(include_long_dense, include_padded_direct_d111).items()):
        raise GenerationError(
            f"{output}: stale or inconsistent source/compiler provenance"
        )
    if not toolchain.get("amd_codegen_revision") or not re.fullmatch(
        r"[0-9a-f]{64}", toolchain.get("triton_distribution_record_sha256", "")
    ):
        raise GenerationError(f"{output}: missing wheel/codegen provenance")
    rows = variants(include_long_dense, include_padded_direct_d111)
    jobs = _jobs(rows)
    records = manifest["objects"]
    if [row.filename(stage) for row, stage in jobs] != [
        rec.get("file") for rec in records
    ]:
        raise GenerationError(
            f"{output}: missing, unexpected, or out-of-order code objects"
        )
    objects = {}
    for (row, stage), record in zip(jobs, records):
        path = output / row.filename(stage)
        # Triton global/profile allocation sizes and dynamic LDS are compiler
        # metadata, not recoverable from the ELF note. Check their manifest
        # constraints and independently re-inspect the actual code object.
        actual = _inspect(
            row,
            stage,
            path.read_bytes(),
            record["shared_bytes"],
            {k: record[k] for k in SCRATCH},
        )
        if actual != record:
            raise GenerationError(
                f"{path}: manifest record does not match object and pinned ABI"
            )
        objects[path.name] = actual
    if {p.name for p in output.iterdir()} != {common.KDP, "manifest.json", *objects}:
        raise GenerationError(f"{output}: unexpected or missing payload files")
    if (output / common.KDP).read_text(encoding="utf-8") != common._dump(
        _documents(rows, objects)
    ):
        raise GenerationError(f"{output / common.KDP}: stale inline descriptor pack")
    print(f"verified {len(objects)} code objects and {common.KDP} in {output}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", required=True, choices=(ARCH,))
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=common.CONTENT,
        help="producer root, not op or architecture directory",
    )
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument(
        "--include-long-dense",
        action="store_true",
        help="include the narrow BF16 D128 B1 MHA candidate for private qualification",
    )
    parser.add_argument(
        "--include-padded-direct-d111",
        action="store_true",
        help="include the exact padded D111 candidate in a qualification pack",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--list", action="store_true", help="list variant names without Triton"
    )
    mode.add_argument(
        "--check", action="store_true", help="audit the pack without Triton"
    )
    mode.add_argument(
        "--probe",
        metavar="NAME",
        help="compile all stages for one variant without writing a pack",
    )
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    cohort = (args.include_long_dense, args.include_padded_direct_d111)
    try:
        if args.list:
            print("\n".join(row.name for row in variants(*cohort)))
        elif args.check:
            check(args.out_dir, *cohort)
        elif args.probe:
            row = next(
                (r for r in variants(*cohort) if r.name == args.probe), None
            )
            if row is None:
                parser.error(f"unknown variant {args.probe!r}; use --list")
            _provenance(*cohort)
            print(
                common._dump({stage: _compile((row, stage))[1] for stage in SYMBOLS}),
                end="",
            )
        else:
            generate(args.out_dir, args.jobs, *cohort)
    except (
        GenerationError,
        common.HkpPackError,
        OSError,
        ValueError,
        KeyError,
        ImportError,
    ) as exc:
        parser.exit(1, f"error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
