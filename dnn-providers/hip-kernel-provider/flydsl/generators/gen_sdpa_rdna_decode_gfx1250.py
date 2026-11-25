# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Compile the concrete gfx1250 split-KV decode pair with FlyDSL 0.5.0."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

from . import _gfx1250_env as env
from ._codeobject import GeneratorError, arg_records, describe, kernel_names
from ._gfx1250_codeobject import verify_launch, verify_target
from ._instances import Instance, sdpa_rdna_decode_instances
from ._manifest import (
    MANIFEST_VERSION,
    _dumps,
    _input_files,
    generator_modules,
    refresh_source_md,
    sha256,
)
from ._sdpa_rdna_build import verify_layout
from .gen_sdpa_rdna_decode import (
    OP,
    _DECODE_ARG_NAMES,
    _DECODE_GRID_RULE,
    _DECODE_KERNARG_SEGMENT_SIZE,
    _DECODE_SIGNATURE,
    _MERGE_ARG_NAMES,
    _MERGE_KERNARG_SEGMENT_SIZE,
    _MERGE_SIGNATURE,
    _build_decode,
)

TARGET = env.TARGET
MAIN_SYMBOL = "flash_attn_decode_rdna_kernel_0"
MAIN_THREADS = 128
MERGE_THREADS = 64
MAIN_LDS_BYTES = 33792


def instances() -> list[Instance]:
    """The plain exact BF16 D=128 and D=256 rows; shared descriptor vocabulary."""
    return [
        row
        for row in sdpa_rdna_decode_instances()
        if row.dtype == "bf16"
        and row.knobs["head_dim"] in (128, 256)
        and row.knobs["head_dim"] == row.knobs["head_dim_v"]
        and not any(row.knobs[k] for k in ("causal", "has_bias", "has_sink"))
    ]


def cohort_digest(root: Path = env.GENERATORS_DIR.parent) -> str:
    """Include the concrete source/toolchain without changing any generic digest."""
    paths = {
        *_input_files(root, OP),
        *(path for path in generator_modules(root, f"{OP}_{TARGET}")
          if path.name not in {"_instances.py", "_ops.py"}),
        root / "kernels_src/kernels/attention_gfx1250_decode/flash_attn_decode_rdna.py",
    }
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    digest.update(json.dumps([row.to_record() for row in instances()], sort_keys=True).encode())
    return digest.hexdigest()


def abi_fields(blob: bytes, merge_symbol: str, where: str) -> dict:
    """Derive the metadata from both entries; also used by descriptor --check."""
    if set(kernel_names(blob, where)) != {MAIN_SYMBOL, merge_symbol}:
        raise GeneratorError(f"{where}: expected exactly the main and merge symbols")
    main = describe(blob, where, MAIN_SYMBOL)
    merge = describe(blob, where, merge_symbol)
    verify_target(blob, main, where)
    verify_layout(main, _DECODE_SIGNATURE, _DECODE_KERNARG_SEGMENT_SIZE, where, "decode")
    verify_layout(merge, _MERGE_SIGNATURE, _MERGE_KERNARG_SEGMENT_SIZE, where, "merge")
    launch = verify_launch(blob, MAIN_SYMBOL, MAIN_THREADS, where)
    verify_launch(blob, merge_symbol, MERGE_THREADS, where)
    lds = main["group_segment_fixed_size"]
    if lds != MAIN_LDS_BYTES or merge["group_segment_fixed_size"] != 0:
        raise GeneratorError(f"{where}: unexpected decode/merge LDS allocation")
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


def generate(out_root: Path) -> Path:
    env.prepare(TARGET)
    from kernels.attention_gfx1250_decode import flash_attn_decode_rdna

    provenance = env.provenance(TARGET)
    rows = []
    for instance in instances():
        with tempfile.TemporaryDirectory(prefix=f"flydsl-{instance.name}-") as tmp:
            blob, options = _build_decode(flash_attn_decode_rdna, instance, Path(tmp), {})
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
                **abi_fields(blob, instance.knobs["merge_symbol"], filename),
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
        .replace(f"generators.gen_{OP} --arch {TARGET}", f"generators.gen_{OP}_{TARGET} --arch {TARGET}")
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
