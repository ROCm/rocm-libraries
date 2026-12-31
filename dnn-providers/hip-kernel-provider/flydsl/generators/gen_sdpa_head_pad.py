# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Compile the SDPA head-dim padding copy for one target.

    python -m generators.gen_sdpa_head_pad --arch gfx942

Writes ``<content>/sdpa_head_pad/<arch>/<instance>.hsaco`` for the one row of
``_instances.sdpa_head_pad_instances()``, its ``manifest.json`` and
``<content>/sdpa_head_pad/<arch>.SOURCE.md``. One object per target: gfx11-generic and
gfx12-generic (the RDNA prefill and aiw engines), gfx90a, gfx942 and gfx950 (CDNA), and gfx1250.

The kernel (``kernels_src/kernels/head_pad/sdpa_head_pad.py``) copies an operand's rows into a
workspace padded to a multiple of 8 elements, the tail zeroed, and back; a packed operand's
sequences at their table entries, or compactly at ``b * seq_len`` on either side, each for its
per-batch length when the graph gives one, and it can write the compact token table. It is not an
attention axis: the SDPA natives launch it around an attention launch only for a graph whose head
dim is not a multiple of 8 (FlydslSdpaHeadPad.hpp), so no attention object changes. Its engine
(``hipkernel:flydsl_sdpa_head_pad``) serves no graph; the descriptors exist so the packer packs
the object and the natives can find it.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import _flydsl_env as env
from . import _gfx1250_env
from . import _gfx1250_parallel
from . import _parallel
from ._codeobject import (
    GeneratorError,
    arg_records,
    describe,
    verify_arch,
    verify_generic,
)
from ._extract_hsaco import hsaco_from_compiled
from ._gfx1250_codeobject import verify_launch, verify_target
from ._instances import Instance, instances_for
from ._manifest import refresh_source_md, sha256, write_op_manifest
from ._sdpa_rdna_build import verify_layout

OP = "sdpa_head_pad"

# The targets whose SDPA engines pad odd head dims.
TARGETS = ("gfx11-generic", "gfx12-generic", "gfx90a", "gfx942", "gfx950", "gfx1250")

_SEMANTIC_ARG_NAMES = (
    "SRC",
    "DST",
    "ROW_OFF",
    "LEN",
    "TABLE_OUT",
    "batch",
    "heads",
    "seq_len",
    "copy_units",
    "dst_units",
    "compact",
    "src_stride_b",
    "src_stride_h",
    "src_stride_s",
    "dst_stride_b",
    "dst_stride_h",
    "dst_stride_s",
    "offset_mul",
)
_KERNARG_SEGMENT_SIZE = 120
_EXPECTED_SIGNATURE = (
    ("global_buffer", 8, 0),
    ("global_buffer", 8, 8),
    ("global_buffer", 8, 16),
    ("global_buffer", 8, 24),
    ("global_buffer", 8, 32),
    ("by_value", 4, 40),
    ("by_value", 4, 44),
    ("by_value", 4, 48),
    ("by_value", 4, 52),
    ("by_value", 4, 56),
    ("by_value", 4, 60),
    ("by_value", 8, 64),
    ("by_value", 8, 72),
    ("by_value", 8, 80),
    ("by_value", 8, 88),
    ("by_value", 8, 96),
    ("by_value", 8, 104),
    ("by_value", 8, 112),
)

# One thread per chunk of 8 destination 16-bit units, `block_threads` to a workgroup: a grid
# of cdiv(seq_len * cdiv(dst_units, 8), block_threads) by heads by batch workgroups.
_GRID_RULE = "row_chunks_over_block_threads_by_heads_by_batch"


def _build_one(kernel_module, instance: Instance) -> bytes:
    import flydsl.compiler as flyc  # noqa: PLC0415  (after prepare())
    import flydsl.expr as fx  # noqa: PLC0415

    launch = kernel_module.build_sdpa_head_pad_module(
        block_threads=instance.knobs["block_threads"]
    )
    if launch.block_size != instance.knobs["block_threads"]:
        raise GeneratorError(
            f"{instance.name}: kernel built with {launch.block_size} threads, "
            f"the instance declares {instance.knobs['block_threads']}"
        )
    # Placeholders only: every value is a runtime argument, and COMPILE_ONLY never
    # dispatches through the null pointers.
    null = flyc.from_c_void_p(fx.Uint8, 0)
    cf = flyc.compile(
        launch,
        null,
        null,
        null,
        null,
        null,
        1,
        1,
        1,
        1,
        8,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        1,
        fx.Stream(None),
        compile_only=True,
    )
    return hsaco_from_compiled(cf, instance.name)


def _compile(task: tuple) -> bytes:
    """One instance's code object, in a ``_parallel`` worker or this process."""
    from kernels.head_pad import sdpa_head_pad  # noqa: PLC0415

    instance, arch, keep_ir = task
    if arch == _gfx1250_env.TARGET:
        _gfx1250_env.set_dump_dir(
            keep_ir / instance.name if keep_ir is not None else None
        )
    try:
        return _build_one(sdpa_head_pad, instance)
    except Exception as exc:
        raise GeneratorError(f"{instance.name}: {exc}") from exc


def generate(arch: str, out_root: Path, keep_ir: Path | None = None) -> Path:
    is_gfx1250 = arch == _gfx1250_env.TARGET
    if is_gfx1250:
        _gfx1250_env.prepare(arch)
        provenance = _gfx1250_env.provenance(arch)
        compile_all = _gfx1250_parallel.compile_all
    else:
        env.assert_flydsl_version()
        env.prepare(arch)
        provenance = env.provenance(arch)
        compile_all = _parallel.compile_all

    op_dir = out_root / OP / arch
    op_dir.mkdir(parents=True, exist_ok=True)

    instances = instances_for(OP)
    records: list[dict] = []
    blobs = compile_all(
        _compile,
        [(instance, arch, keep_ir) for instance in instances],
        arch,
        lambda t: t[0].name,
    )
    for instance, blob in zip(instances, blobs):
        filename = f"{instance.name}.hsaco"
        where = f"{arch}/{OP}/{filename}"
        described = describe(blob, where)
        verify_arch(described, arch, where)
        verify_layout(
            described,
            _EXPECTED_SIGNATURE,
            _KERNARG_SEGMENT_SIZE,
            where,
            repr(instance.name),
        )
        launch_metadata: dict = {}
        if is_gfx1250:
            verify_target(blob, described, where)
            launch_metadata = verify_launch(
                blob, described["symbol"], instance.knobs["block_threads"], where
            )
        else:
            verify_generic(blob, arch, where)

        (op_dir / filename).write_bytes(blob)

        record = instance.to_record()
        record.update(launch_metadata)
        record.update(
            {
                "file": filename,
                "symbol": described["symbol"],
                "bytes": len(blob),
                "sha256": sha256(blob),
                "kernarg_segment_size": described["kernarg_segment_size"],
                "lds_bytes": described["group_segment_fixed_size"],
                "vgprs": described["vgpr_count"],
                "block": [instance.knobs["block_threads"], 1, 1],
                "grid_rule": _GRID_RULE,
                "named_args": described["named_args"],
                "args": arg_records(_SEMANTIC_ARG_NAMES, described["signature"]),
            }
        )
        records.append(record)

    write_op_manifest(op_dir, arch, OP, provenance, records)
    source_md = refresh_source_md(op_dir)
    print(f"wrote {len(records)} object(s) to {op_dir}")
    print(f"refreshed {source_md}")
    return op_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--arch",
        required=True,
        choices=TARGETS,
        help="one target per invocation: FlyDSL reads ARCH from the environment at each "
        "compile, so a multi-target run could file an object under the wrong name",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=env.CONTENT_DIR,
        help=f"FlyDSL content root to write <op>/<arch>/ under (default: {env.CONTENT_DIR})",
    )
    parser.add_argument(
        "--keep-ir",
        type=Path,
        default=None,
        help="keep the IR dump under this directory (gfx1250 debugging)",
    )
    args = parser.parse_args(argv)
    try:
        generate(args.arch, args.out_dir, args.keep_ir)
    except (GeneratorError, env.FlydslEnvError, _gfx1250_env.FlydslEnvError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
