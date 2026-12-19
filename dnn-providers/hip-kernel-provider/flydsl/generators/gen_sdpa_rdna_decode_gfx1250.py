# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Compile the concrete gfx1250 split-KV decode pair offline with FlyDSL."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from . import _gfx1250_env as env
from ._codeobject import GeneratorError, arg_records, describe, kernel_names
from ._extract_hsaco import hsaco_from_compiled
from ._gfx1250_codeobject import verify_launch, verify_layout, verify_target
from ._instances import Instance
from ._manifest import (
    MANIFEST_VERSION,
    _dumps,
    generator_modules,
    refresh_source_md,
    sha256,
)

# Packed op and entry-point names are shared with the existing decode dispatch.
OP = "sdpa_rdna_decode"
TARGET = env.TARGET
MAIN_SYMBOL = "flash_attn_decode_rdna_kernel_0"
MERGE_SYMBOL = "flash_attn_decode_merge_rdna_kernel_1"
MAIN_THREADS = 128
MERGE_THREADS = 64
MAIN_LDS_BYTES_BY_HEAD_DIM = {64: 17408, 128: 33792, 256: 33792}
_KERNEL_PACKAGE = Path("kernels_src/kernels")
_KERNEL_DIR = "attention_gfx1250_decode"

# Main and merge use the existing packed decode ABI, including arguments not
# consumed by the exact gfx1250 BF16 cohort.
_DECODE_ARG_NAMES = (
    "Q",
    "K",
    "V",
    "O",
    "LSE",
    "WS_O",
    "WS_MAX_SUM",
    "seq_len_q",
    "seq_len_kv",
    "num_heads",
    "kv_group",
    "right_bound",
    "left_bound",
    "align_bottom_right",
    "flags",
    "num_splits",
    "scale",
    *(f"{t}_stride_{a}" for t in ("q", "k", "v", "o", "lse") for a in ("b", "s", "h")),
    "BIAS",
    "bias_stride_b",
    "bias_stride_h",
    "bias_stride_q",
    "bias_stride_k",
    "head_dim_rt",
    "SINK",
    "sink_stride",
    "SEQLEN_Q",
    "SEQLEN_KV",
    "ROW_OFF_Q",
    "ROW_OFF_KV",
)
_DECODE_SIGNATURE = (
    *(("global_buffer", 8, 8 * i) for i in range(7)),
    *(("by_value", 4, 56 + 4 * i) for i in range(10)),
    *(("by_value", 8, 96 + 8 * i) for i in range(15)),
    ("global_buffer", 8, 216),
    *(("by_value", 8, 224 + 8 * i) for i in range(4)),
    ("by_value", 4, 256),
    ("global_buffer", 8, 264),
    ("by_value", 8, 272),
    *(("global_buffer", 8, 280 + 8 * i) for i in range(4)),
)
_DECODE_KERNARG_SEGMENT_SIZE = 312
_DECODE_GRID_RULE = "batch_x_kvheads_x_splits_x_dv_split_by_row_tiles"
_MERGE_ARG_NAMES = (
    "O",
    "LSE",
    "WS_O",
    "WS_MAX_SUM",
    "seq_len_q",
    "num_heads",
    "flags",
    "num_splits",
    *(f"{t}_stride_{a}" for t in ("o", "lse") for a in ("b", "s", "h")),
    "head_dim_rt",
    "SINK",
    "sink_stride",
    "SEQLEN_Q",
)
_MERGE_SIGNATURE = (
    *(("global_buffer", 8, 8 * i) for i in range(4)),
    *(("by_value", 4, 32 + 4 * i) for i in range(4)),
    *(("by_value", 8, 48 + 8 * i) for i in range(6)),
    ("by_value", 4, 96),
    ("global_buffer", 8, 104),
    ("by_value", 8, 112),
    ("global_buffer", 8, 120),
)
_MERGE_KERNARG_SEGMENT_SIZE = 128


def instances() -> list[Instance]:
    """Exact gfx1250 decode cohort (BF16/F16, D=64/128/256, causal=0/1)."""
    specs = [
        ("bf16", 128, 0),
        ("bf16", 256, 0),
        ("f16", 128, 0),
        ("f16", 256, 0),
        ("bf16", 64, 0),
        ("f16", 64, 0),
        ("bf16", 128, 1),
        ("bf16", 256, 1),
    ]
    return [
        Instance(
            op=OP,
            dtype=dtype,
            priority=150,
            knobs={
                "head_dim": dim,
                "causal": causal,
                "block_m": 16,
                "block_n": 32,
                "dv_split": 1 if dim <= 128 else dim // 128,
                "has_bias": 0,
                "head_dim_max": dim,
                "merge_symbol": MERGE_SYMBOL,
                "bias_q": 0,
                "head_dim_v": dim,
                "has_sink": 0,
            },
        )
        for dtype, dim, causal in specs
    ]


def cohort_digest(root: Path = env.GENERATORS_DIR.parent) -> str:
    """Hash the concrete sources and rows without depending on generic decode."""
    package = root / _KERNEL_PACKAGE
    paths = {
        package / "__init__.py",
        package / _KERNEL_DIR / "flash_attn_decode_gfx1250.py",
        *(
            path
            for path in generator_modules(root, f"{OP}_{TARGET}")
            if path.name not in {"_instances.py", "_ops.py"}
        ),
    }
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    digest.update(
        json.dumps([row.to_record() for row in instances()], sort_keys=True).encode()
    )
    return digest.hexdigest()


def abi_fields(
    blob: bytes, merge_symbol: str, where: str, head_dim: int | None = None
) -> dict:
    """Derive the metadata from both entries; also used by descriptor --check."""
    if set(kernel_names(blob, where)) != {MAIN_SYMBOL, merge_symbol}:
        raise GeneratorError(f"{where}: expected exactly the main and merge symbols")
    main = describe(blob, where, MAIN_SYMBOL)
    merge = describe(blob, where, merge_symbol)
    verify_target(blob, main, where)
    verify_layout(
        main, _DECODE_SIGNATURE, _DECODE_KERNARG_SEGMENT_SIZE, where, "decode"
    )
    verify_layout(merge, _MERGE_SIGNATURE, _MERGE_KERNARG_SEGMENT_SIZE, where, "merge")
    launch = verify_launch(blob, MAIN_SYMBOL, MAIN_THREADS, where)
    verify_launch(blob, merge_symbol, MERGE_THREADS, where)
    lds = main["group_segment_fixed_size"]
    allowed_lds = (
        {MAIN_LDS_BYTES_BY_HEAD_DIM[head_dim]}
        if head_dim is not None
        else set(MAIN_LDS_BYTES_BY_HEAD_DIM.values())
    )
    if lds not in allowed_lds or merge["group_segment_fixed_size"] != 0:
        raise GeneratorError(f"{where}: unexpected decode/merge LDS allocation ({lds})")
    return {
        **launch,
        "symbol": MAIN_SYMBOL,
        "block": [MAIN_THREADS, 1, 1],
        "grid_rule": _DECODE_GRID_RULE,
        "args": arg_records(_DECODE_ARG_NAMES, main["signature"]),
        "merge_args": arg_records(_MERGE_ARG_NAMES, merge["signature"]),
        "kernarg_segment_size": main["kernarg_segment_size"],
        "lds_bytes": lds,
        "vgprs": main["vgpr_count"],
        "merge_vgprs": merge["vgpr_count"],
        "named_args": main["named_args"],
    }


def _build_decode(instance: Instance) -> tuple[bytes, dict]:
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from flydsl.compiler.kernel_function import CompilationContext
    from kernels.attention_gfx1250_decode import flash_attn_decode_gfx1250

    launch = flash_attn_decode_gfx1250.build_flash_attn_decode_gfx1250_module(
        instance.knobs["head_dim"],
        causal=bool(instance.knobs["causal"]),
        dtype_str=instance.dtype,
    )
    if launch.dv_split != instance.knobs["dv_split"]:
        raise GeneratorError(
            f"{instance.name}: builder and dispatch disagree on dv_split"
        )

    # Null pointers and scalar placeholders carry the runtime types, not values.
    null = flyc.from_c_void_p(fx.Uint8, 0)
    args = [null] * 7 + [1, 1, 1, 1, 1, 0, -1, 0, 0, 1, 1.0] + [1] * 15
    args += [null] + [1] * 4 + [1, null, 0] + [null] * 4
    options = launch.compile_hints["llvm_options"]
    with CompilationContext.compile_hints({"llvm_options": options}):
        compiled = flyc.compile(launch, *args, fx.Stream(None), compile_only=True)
    return hsaco_from_compiled(compiled, instance.name), options


def generate(out_root: Path) -> Path:
    env.prepare(TARGET)
    env.set_dump_dir(None)
    provenance = env.provenance(TARGET)
    rows = []
    for instance in instances():
        try:
            blob, options = _build_decode(instance)
        except Exception as exc:
            raise GeneratorError(f"{instance.name}: {exc}") from exc
        rows.append((instance, blob, options))
    return _write_catalog(out_root, provenance, rows)


def _write_catalog(out_root: Path, provenance: dict, rows: list) -> Path:
    folder = out_root / OP / TARGET
    records = []
    for instance, blob, options in rows:
        filename = f"{instance.name}.hsaco"
        records.append(
            {
                **instance.to_record(),
                **abi_fields(
                    blob,
                    instance.knobs["merge_symbol"],
                    filename,
                    head_dim=instance.knobs["head_dim"],
                ),
                "file": filename,
                "bytes": len(blob),
                "sha256": sha256(blob),
                "llvm_options": options,
            }
        )
    folder.mkdir(parents=True, exist_ok=True)
    for (_, blob, _), record in zip(rows, records, strict=True):
        (folder / record["file"]).write_bytes(blob)
    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "arch": TARGET,
        "op": OP,
        "toolchain": {**provenance, "inputs_sha256": cohort_digest()},
        "instances": records,
    }
    (folder / "manifest.json").write_text(_dumps(manifest) + "\n", encoding="utf-8")
    source_md = refresh_source_md(folder)
    text = (
        source_md.read_text(encoding="utf-8")
        .replace(f" (stored with DVC, pointer `{TARGET}.dvc`)", "")
        .replace(
            f"generators.gen_{OP} --arch {TARGET}",
            f"generators.gen_{OP}_{TARGET} --arch {TARGET}",
        )
    )
    source_md.write_text(text, encoding="utf-8")
    print(f"wrote {len(records)} object(s) to {folder}")
    return folder


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=[TARGET], default=TARGET)
    parser.add_argument("--out-dir", type=Path, default=env.CONTENT_DIR)
    args = parser.parse_args()
    try:
        generate(args.out_dir)
    except (GeneratorError, env.FlydslEnvError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
