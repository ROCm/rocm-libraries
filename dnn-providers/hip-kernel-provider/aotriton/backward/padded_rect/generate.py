#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Generate or audit the gfx1250 padded rectangular FP16 backward pack."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from uuid import NAMESPACE_URL, uuid5

HERE = Path(__file__).resolve().parent
BACKWARD = HERE.parent
AOTRITON = BACKWARD.parent
sys.path[:0] = [str(BACKWARD), str(AOTRITON)]
import gen_sdpa_gfx1250 as common

ARCH = common.ARCH
OP = "sdpa_bwd_gfx1250_d59"
ENGINE = "hipkernel:aotriton_" + OP
DEST = Path("AOTriton/sdpa_bwd_gfx1250/padded_rect") / ARCH
NAME = "attn_bwd_fp16_b1_h8_hkv1_q1023_kv1024_d59_padded_rect_p8_kd32x32_dq16x32"
OPTIONS = {"num_warps": 4, "num_stages": 1, "waves_per_eu": 2}
BASE = dict.fromkeys(("Q", "K", "V", "DO"), "*fp16") | {
    "Stats": "*fp32", "Delta": "*fp32", "QLengths": "*i32", "KvLengths": "*i32",
}
# launch name -> symbol, dynamic LDS, constants, explicit argument types.
STAGES = {
    "prep": ("d59_prep", 256, {}, {"O": "*fp16", "DO": "*fp16", "Delta": "*fp32", "QLengths": "*i32"}),
    "dkdv": ("d59_dkdv", 4096, {"M": 32, "N": 32, "PARTS": 8}, BASE | {"DK": "*fp32", "DV": "*fp32", "sm_scale": "fp32"}),
    "dq": ("d59_dq", 4096, {"M": 16, "N": 32}, BASE | {"DQ": "*fp16", "sm_scale": "fp32"}),
    "reduce": ("d59_kv_reduce", 512, {"PARTS": 8}, {"PartK": "*fp32", "PartV": "*fp32", "DK": "*fp16", "DV": "*fp16", "KvLengths": "*i32", "sm_scale": "fp32"}),
}
SCRATCH = ("global_scratch_size", "profile_scratch_size")


def descriptor_id(role):
    return str(uuid5(NAMESPACE_URL, f"{ENGINE}:{role}"))


def source_identity():
    paths = (AOTRITON / "requirements.txt", Path(common.__file__), BACKWARD / "bwd_kernel.py",
             HERE / "bwd_padded_rect_d59.py", Path(__file__))
    inputs = {p.relative_to(AOTRITON).as_posix(): sha256(p.read_bytes()).hexdigest() for p in paths}
    return {"target": ARCH, "triton_version": common.TRITON_VERSION, "compile_options": OPTIONS,
            "inputs": inputs, "disable_line_info": True, "default_fp_fusion": True,
            "operand_alignment": 16, "length_alignment": 4}


def inspect(stage, blob):
    symbol, lds, const, params = STAGES[stage]
    name = symbol + ".hsaco"
    obj = common.elf_metadata.amdgcn_object(blob, name)
    note = common.elf_metadata._metadata_document(obj, name)
    expected = common._layout(params | dict.fromkeys(common.SCRATCH_PARAMS, "*i8"))
    actual = common.elf_metadata.kernel_signature(obj, symbol, name)
    keys = ("kind", "size", "offset")
    if [tuple(a[k] for k in keys) for a in actual] != [tuple(a[k] for k in keys) for a in expected]:
        raise common.GenerationError(f"{name}: explicit ABI does not match the dispatch signature")
    kernels = note.get("amdhsa.kernels", [])
    segment = expected[-1]["offset"] + expected[-1]["size"]
    flags = int.from_bytes(obj[48:52], "little")
    if (obj != blob or int.from_bytes(obj[18:20], "little") != 224
        or flags & 0xFF != common.ELF_MACH_GFX1250 or flags >> 24 or len(kernels) != 1):
        raise common.GenerationError(f"{name}: expected one gfx1250 ELF kernel")
    k = kernels[0]
    if (k.get(".name") != symbol or k.get(".wavefront_size") != 32
        or k.get(".max_flat_workgroup_size") != 128 or k.get(".reqd_workgroup_size") not in (None, [128,1,1])
        or k.get(".kernarg_segment_size") != segment
        or k.get(".private_segment_fixed_size") != 0 or k.get(".group_segment_fixed_size") != 0
        or any(k.get(field, 0) != 0 for field in (".vgpr_spill_count", ".sgpr_spill_count"))):
        raise common.GenerationError(f"{name}: invalid launch geometry or private storage")
    return {"file":name, "symbol":symbol, "shared_bytes":lds, "sha256":sha256(blob).hexdigest(),
            "constants":const, "threads":128, "wavefront_size":32, "kernarg_size":segment, "args":expected}


def documents(records):
    metadata = {"layout_version":1} | {f"{stage}_shared_bytes":rec["shared_bytes"] for stage,rec in records.items()}
    return {"version":"1.1", "id":descriptor_id("pack"), "name":"AOTriton FP16 padded rectangular backward",
            "arch":[ARCH], "engine":descriptor_id("engine"), "dispatch":descriptor_id("dispatch"),
            "matchers":[descriptor_id("matcher")],
            "provenance":{"specialization_contract":{"schema_version":1, "consumers":[{
                "engine_id":descriptor_id("engine"), "kmd_id":descriptor_id("kmd"), "metadata_fields":[],
                "matcher_only_fields":sorted(metadata), "bindings":{}, "vocabulary":{},
            }]}},
            "kernelDescriptors":[{"version":"1.1", "id":str(uuid5(NAMESPACE_URL,NAME)), "name":NAME,
                "arch":[ARCH], "priority":100, "metadata":metadata,
                "sources":{stage:{"kind":"hsaco", "file":rec["file"], "symbol":rec["symbol"]} for stage,rec in records.items()}}]}


def generate(out):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    import bwd_padded_rect_d59 as source

    pin = common._provenance()
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".gfx1250-", dir=out.parent) as scratch:
        staging = Path(scratch) / ARCH
        staging.mkdir()
        records = {}
        for stage, (symbol, lds, const, params) in STAGES.items():
            fn = getattr(source, symbol)
            if tuple(fn.arg_names) != (*params, *const):
                raise common.GenerationError(f"{symbol}: frontend signature disagrees with dispatch")
            sig = params | dict.fromkeys(const, "constexpr")
            attrs = {(i,): [("tt.divisibility", 4 if ty == "*i32" else 16)]
                     for i,ty in enumerate(sig.values()) if ty.startswith("*")}
            obj = triton.compile(ASTSource(fn, sig, const, attrs=attrs), options=OPTIONS,
                                 target=GPUTarget("hip", ARCH, 32))
            info = obj.metadata
            if (info.shared != lds or info.num_ctas != 1 or info.launch_cooperative_grid
                or any(getattr(info, n) for n in SCRATCH)):
                raise common.GenerationError(f"{symbol}: invalid compiled resource requirements")
            blob = obj.asm["hsaco"]
            rec = inspect(stage, blob)
            (staging / rec["file"]).write_bytes(blob)
            records[stage] = rec
        provenance = source_identity() | {k:pin[k] for k in ("triton_distribution_record_sha256","amd_codegen_revision")}
        (staging / "manifest.json").write_text(common._dump({"manifest_version":1,"op":OP,"arch":ARCH,
                                                             "toolchain":provenance,"objects":records}))
        (staging / common.KDP).write_text(common._dump(documents(records)))
        staging.rename(out)


def check(out):
    manifest = json.loads((out / "manifest.json").read_text())
    toolchain = manifest["toolchain"]
    if ((manifest["manifest_version"],manifest["op"],manifest["arch"]) != (1,OP,ARCH)
        or not toolchain.get("amd_codegen_revision")
        or len(toolchain.get("triton_distribution_record_sha256", "")) != 64
        or any(toolchain.get(k) != v for k,v in source_identity().items())):
        raise common.GenerationError(f"{out}: wrong compiler provenance or manifest identity")
    records = {stage:inspect(stage, (out / (data[0] + ".hsaco")).read_bytes()) for stage,data in STAGES.items()}
    if records != manifest["objects"] or json.loads((out / common.KDP).read_text()) != documents(records):
        raise common.GenerationError(f"{out}: stale object or descriptor metadata")
    if {p.name for p in out.iterdir()} != {"manifest.json", common.KDP, *(rec["file"] for rec in records.values())}:
        raise common.GenerationError(f"{out}: unexpected payload")
    print(f"verified {len(records)} audited code objects and descriptor in {out}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--arch", required=True, choices=(ARCH,))
    cli.add_argument("--out-dir", required=True, type=Path, help="authored root containing AOTriton/")
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    out = args.out_dir / DEST
    if args.check:
        check(out)
    else:
        if out.exists():
            cli.error(f"{out} already exists; use a fresh output or --check")
        os.environ["TRITON_DISABLE_LINE_INFO"] = "1"
        # These are offline codegen options, not runtime dispatch settings.
        os.environ["TRITON_DEFAULT_FP_FUSION"] = "1"
        generate(out)


if __name__ == "__main__":
    main()
