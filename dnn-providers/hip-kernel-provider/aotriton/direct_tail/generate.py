# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Generate gfx1250 direct-tail HSACOs on a CPU, then pack with the ordinary ingestor.

From the repository root:
  python -m pip install -r dnn-providers/hip-kernel-provider/aotriton/requirements.txt
  python dnn-providers/hip-kernel-provider/aotriton/direct_tail/generate.py --jobs 4

Use --out-dir for an alternate *descriptor root* (not the AOTriton producer
root); copy the authored descriptors there before packaging. This writes a new
pack alongside, not over, the existing AOTriton forward manifest and KDP.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
import json
import multiprocessing
from pathlib import Path
import re
import struct
import sys
from tempfile import TemporaryDirectory
from uuid import UUID, uuid5

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from gen_sdpa_gfx1250 import (  # noqa: E402
    ARCH,
    CONTENT,
    DISPATCH_ID,
    ELF_MACH_GFX1250,
    KDP,
    MATCHER_ID,
    MAX_LDS,
    SCRATCH_PARAMS,
    TRITON_VERSION,
    WAVE_SIZE,
    GenerationError,
    HkpPackError,
    _dump,
    _layout,
    _provenance,
    elf_metadata,
)

ABI = "direct_tail_v1"
SYMBOL = "attn_fwd_direct_tail"
PACK_ID = "84f2b3e9-87de-539a-af06-eb601e523cdd"
ENGINE_ID = "2aee5541-9bf1-56d9-8fc6-30ad23cde49c"
KMD_ID = "27ab21d4-ad39-592b-9104-031e9e4f5da3"
DEST = Path("AOTriton/sdpa_gfx1250/direct_tail") / ARCH
OPTIONS = {"num_stages": 1, "enable_fp_fusion": True}


@dataclass(frozen=True)
class Variant:
    dtype: str
    head_dim: int
    causal_type: int  # 0: none; 1: top-left; 2: bottom-right
    layout: str
    heads_q: int
    group: int  # query heads per KV head
    max_batch: int
    seq_q: tuple[int, int]
    seq_kv: tuple[int, int]
    tile: tuple[int, int, int]  # query rows, key rows, waves

    @property
    def single_tile(self) -> bool:
        cap = (
            min(self.seq_q[1], self.seq_kv[1])
            if self.causal_type == 1
            else self.seq_kv[1]
        )
        return cap <= self.tile[1]

    @property
    def name(self) -> str:
        m, n, w = self.tile
        return (
            f"{SYMBOL}_{self.dtype}_{self.layout}_d{self.head_dim}_g{self.group}"
            f"_h{self.heads_q}_c{self.causal_type}_m{m}_n{n}_w{w}_s{int(self.single_tile)}"
        )

    def metadata(self, shared: int, kernarg_bytes: int) -> dict:
        m, n, w = self.tile
        return dict(
            abi=ABI,
            dtype=self.dtype,
            layout=self.layout,
            head_dim=self.head_dim,
            group=self.group,
            causal_type=self.causal_type,
            heads_q=self.heads_q,
            max_batch=self.max_batch,
            min_seq_q=self.seq_q[0],
            max_seq_q=self.seq_q[1],
            min_seq_kv=self.seq_kv[0],
            max_seq_kv=self.seq_kv[1],
            single_tile=int(self.single_tile),
            block_m=m,
            block_n=n,
            block_size=w * WAVE_SIZE,
            shared_bytes=shared,
            kernarg_size=kernarg_bytes,
        )


# Variants are admitted only for compact operands matching these geometry bounds.
SHORT_Q = (97, 128)
SHORT_K = (193, 256)
Q256 = (256, 256)
K512 = (512, 512)
BSHD = "bshd"
BHSD = "bhsd"
M16N128 = (16, 128, 4)
M16N64_W2 = (16, 64, 2)
M16N64_W4 = (16, 64, 4)

VARIANTS = (
    Variant("fp16", 8, 0, BHSD, 10, 5, 1, (1, 16), (1, 32), (16, 32, 1)),
    Variant("fp16", 8, 0, BHSD, 10, 5, 4, (129, 160), (2048, 2048), M16N128),
    Variant("bf16", 32, 0, BSHD, 6, 1, 5, SHORT_Q, SHORT_K, M16N128),
    Variant("fp16", 32, 0, BSHD, 6, 1, 5, SHORT_Q, SHORT_K, M16N128),
    Variant("bf16", 59, 1, BSHD, 6, 1, 4, SHORT_Q, SHORT_K, M16N128),
    Variant("fp16", 59, 1, BSHD, 6, 1, 5, SHORT_Q, SHORT_K, M16N128),
    Variant("bf16", 59, 0, BSHD, 6, 1, 5, (512, 512), (256, 256), M16N64_W2),
    Variant("fp16", 59, 1, BSHD, 6, 1, 5, Q256, K512, M16N64_W2),
    Variant("fp16", 64, 0, BSHD, 6, 1, 5, Q256, K512, M16N64_W4),
    Variant("fp16", 64, 0, BSHD, 20, 1, 2, Q256, (256, 256), M16N64_W4),
    Variant("bf16", 111, 0, BSHD, 6, 1, 4, SHORT_Q, SHORT_K, M16N128),
    Variant("bf16", 111, 1, BSHD, 6, 1, 5, SHORT_Q, SHORT_K, M16N128),
    Variant("bf16", 111, 1, BSHD, 6, 1, 4, Q256, K512, M16N64_W2),
    Variant("fp16", 111, 0, BSHD, 6, 1, 5, Q256, K512, M16N64_W2),
    Variant("bf16", 128, 1, BSHD, 28, 7, 1, (1024, 1024), (1024, 1024), (16, 32, 2)),
    Variant("bf16", 128, 1, BSHD, 32, 4, 1, (1024, 1024), (1024, 1024), (16, 32, 2)),
    Variant("fp16", 128, 1, BSHD, 28, 7, 1, (1024, 1024), (1024, 1024), (16, 32, 2)),
    Variant("bf16", 128, 2, BSHD, 28, 7, 1, (512, 512), (8192, 8192), (64, 64, 4)),
    Variant("fp16", 203, 0, BHSD, 16, 2, 4, (2048, 2048), (579, 579), (64, 32, 4)),
    Variant("fp16", 256, 0, BSHD, 6, 1, 5, SHORT_Q, SHORT_K, M16N64_W4),
)


def _params(row: Variant) -> dict[str, str]:
    return dict.fromkeys(("Q", "K", "V", "O"), f"*{row.dtype}") | dict(
        HQ="i32", HK="i32", SQ="i32", SK="i32", scale="fp32"
    )


def _inspect(row: Variant, blob: bytes, shared: int) -> dict:
    where = f"{row.name}.hsaco"
    elf = elf_metadata.amdgcn_object(blob, where)
    machine = struct.unpack_from("<H", elf, 18)[0]
    flags = struct.unpack_from("<I", elf, 48)[0]
    if machine != 224 or flags & 0xFF != ELF_MACH_GFX1250 or flags >> 24:
        raise GenerationError(f"{where}: expected a concrete {ARCH} ELF")
    note = elf_metadata._metadata_document(elf, where)
    target = note.get("amdhsa.target")
    if target is not None and not re.search(r"-gfx1250(?::[^ ]+)?$", str(target)):
        raise GenerationError(f"{where}: unexpected ELF note target {target!r}")
    kernels = note.get("amdhsa.kernels") or []
    if len(kernels) != 1 or kernels[0].get(".name") != SYMBOL:
        raise GenerationError(f"{where}: unexpected exported kernel")
    kernel = kernels[0]
    threads = row.tile[2] * WAVE_SIZE
    if (
        kernel.get(".wavefront_size") != WAVE_SIZE
        or kernel.get(".max_flat_workgroup_size") != threads
        or kernel.get(".reqd_workgroup_size") not in (None, [threads, 1, 1])
        or kernel.get(".group_segment_fixed_size") != 0
        or type(shared) is not int
        or not 0 <= shared <= MAX_LDS
    ):
        raise GenerationError(
            f"{where}: wave, workgroup or LDS metadata does not match launch"
        )

    expected = _layout(_params(row) | dict.fromkeys(SCRATCH_PARAMS, "*i8"))
    actual = elf_metadata.kernel_signature(elf, SYMBOL, where)
    fields = ("kind", "offset", "size")
    if [tuple(a[f] for f in fields) for a in actual] != [
        tuple(a[f] for f in fields) for a in expected
    ]:
        raise GenerationError(
            f"{where}: explicit kernel ABI mismatch\nexpected {expected}\nELF {actual}"
        )
    explicit_bytes = expected[-1]["offset"] + expected[-1]["size"]
    segment_bytes = kernel[".kernarg_segment_size"]
    if explicit_bytes > segment_bytes or any(
        a[".offset"] < explicit_bytes or a[".offset"] + a[".size"] > segment_bytes
        for a in kernel[".args"]
        if a[".value_kind"].startswith(elf_metadata._HIDDEN_KIND_PREFIX)
    ):
        raise GenerationError(f"{where}: invalid hidden arguments or kernarg segment")
    return dict(
        name=row.name,
        file=where,
        symbol=SYMBOL,
        sha256=sha256(blob).hexdigest(),
        bytes=len(blob),
        args=expected,
        kernarg_segment_size=segment_bytes,
        private_bytes=kernel.get(".private_segment_fixed_size", 0),
        metadata=row.metadata(shared, explicit_bytes),
    )


def _compile(row: Variant) -> tuple[bytes, dict]:
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from kernel import attn_fwd_direct_tail

    m, n, w = row.tile
    width = triton.next_power_of_2(row.head_dim)
    constants = dict(
        D=row.head_dim,
        GROUP=row.group,
        MASK=row.causal_type,
        Q_HEADS=row.heads_q,
        Q_ROWS=row.seq_q[0] if row.seq_q[0] == row.seq_q[1] else 0,
        KV_ROWS=row.seq_kv[0] if row.seq_kv[0] == row.seq_kv[1] else 0,
        BSHD=row.layout == BSHD,
        SINGLE_TILE=row.single_tile,
        BM=m,
        BN=n,
        BD=max(32, width),
        BV=max(16, width),
    )
    params = _params(row)
    fn = attn_fwd_direct_tail
    if tuple(fn.arg_names) != (*params, *constants):
        raise GenerationError(
            "direct-tail entrypoint no longer matches the native C++ ABI"
        )
    signatures = params | dict.fromkeys(constants, "constexpr")
    # Match Triton's HIP tensor specialization. The native matcher bounds
    # the entire compact operand in bytes before enabling 32-bit addressing.
    attrs = {
        (i,): [("tt.divisibility", 16), ("tt.pointer_range", 32)]
        for i, name in enumerate(params)
        if params[name].startswith("*")
    }
    try:
        compiled = triton.compile(
            ASTSource(fn, signatures, constants, attrs=attrs),
            target=GPUTarget("hip", ARCH, WAVE_SIZE),
            options=OPTIONS | {"num_warps": w},
        )
    except Exception as exc:
        raise GenerationError(
            f"{row.name}: offline Triton compilation failed: {exc}"
        ) from exc
    info = compiled.metadata
    if (
        info.global_scratch_size
        or info.profile_scratch_size
        or info.num_ctas != 1
        or info.launch_cooperative_grid
    ):
        raise GenerationError(
            f"{row.name}: object needs unsupported scratch or grid settings"
        )
    return compiled.kernel, _inspect(row, compiled.kernel, info.shared)


def _documents(records: list[dict]) -> dict:
    return {
        "version": "1.0",
        "id": PACK_ID,
        "name": f"SDPA direct tails ({ARCH})",
        "arch": [ARCH],
        "engine": ENGINE_ID,
        "dispatch": DISPATCH_ID,
        "matchers": [MATCHER_ID],
        "provenance": {
            "specialization_contract": {
                "schema_version": 1,
                "consumers": [
                    {
                        "engine_id": ENGINE_ID,
                        "kmd_id": KMD_ID,
                        "metadata_fields": [],
                        "matcher_only_fields": list(records[0]["metadata"]),
                        "bindings": {},
                        "vocabulary": {},
                    }
                ],
            }
        },
        "kernelDescriptors": [
            {
                "version": "1.0",
                "id": str(uuid5(UUID(PACK_ID), record["name"])),
                "name": record["name"],
                "arch": [ARCH],
                "kernel_source": {
                    "kind": "hsaco",
                    "file": record["file"],
                    "symbol": SYMBOL,
                },
                "metadata": record["metadata"],
                "priority": 100,
            }
            for record in records
        ],
    }


def _source_identity() -> dict:
    return dict(
        arch=ARCH,
        abi=ABI,
        triton_version=TRITON_VERSION,
        compile_options=OPTIONS,
        disable_line_info=True,
        generator_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        source_sha256=sha256((HERE / "kernel.py").read_bytes()).hexdigest(),
    )


def generate(output: Path, jobs: int) -> None:
    baseline_toolchain = _provenance()
    toolchain = _source_identity() | {
        field: baseline_toolchain[field]
        for field in ("triton_distribution_record_sha256", "amd_codegen_revision")
    }
    if output.exists():
        raise GenerationError(
            f"{output} already exists; use a clean --out-dir or --check"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{ARCH}-", dir=output.parent) as staging:
        stage = Path(staging) / ARCH
        stage.mkdir()
        with ProcessPoolExecutor(
            max_workers=jobs, mp_context=multiprocessing.get_context("spawn")
        ) as workers:
            builds = (
                map(_compile, VARIANTS)
                if jobs == 1
                else workers.map(_compile, VARIANTS)
            )
            records = []
            for blob, record in builds:
                (stage / record["file"]).write_bytes(blob)
                records.append(record)
                print(f"verified {record['file']}", flush=True)
        (stage / "manifest.json").write_text(
            _dump(dict(toolchain=toolchain, instances=records)), encoding="utf-8"
        )
        (stage / KDP).write_text(_dump(_documents(records)), encoding="utf-8")
        stage.rename(output)
    print(f"wrote {len(records)} verified gfx1250 direct-tail code objects to {output}")


def check(output: Path) -> None:
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    toolchain = manifest["toolchain"]
    if (
        any(toolchain.get(k) != v for k, v in _source_identity().items())
        or not toolchain.get("amd_codegen_revision")
        or not re.fullmatch(
            r"[0-9a-f]{64}", toolchain.get("triton_distribution_record_sha256", "")
        )
    ):
        raise GenerationError(
            f"{output}: stale or incomplete offline compiler provenance"
        )
    records = manifest["instances"]
    if [r["name"] for r in records] != [row.name for row in VARIANTS]:
        raise GenerationError(f"{output}: missing or unexpected code objects")
    for row, record in zip(VARIANTS, records):
        payload = output / f"{row.name}.hsaco"
        if (
            _inspect(row, payload.read_bytes(), record["metadata"]["shared_bytes"])
            != record
        ):
            raise GenerationError(f"{payload}: blob does not match manifest")
    if {p.name for p in output.iterdir()} != {
        KDP,
        "manifest.json",
        *(r["file"] for r in records),
    }:
        raise GenerationError(f"{output}: missing or unexpected files")
    if (output / KDP).read_text(encoding="utf-8") != _dump(_documents(records)):
        raise GenerationError(f"{output}: stale inline KDP")
    print(f"verified {len(records)} code objects and {KDP} in {output}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--out-dir", type=Path, default=CONTENT.parent, help="provider descriptor root"
    )
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument(
        "--check", action="store_true", help="audit existing objects without Triton"
    )
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    output = args.out_dir / DEST
    try:
        if args.check:
            check(output)
        else:
            generate(output, args.jobs)
    except (
        GenerationError,
        HkpPackError,
        OSError,
        ValueError,
        KeyError,
        ImportError,
    ) as exc:
        parser.exit(1, f"error: {exc}\n")


if __name__ == "__main__":
    main()
