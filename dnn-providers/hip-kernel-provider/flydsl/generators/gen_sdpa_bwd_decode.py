# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Build the qualified gfx1250 backward decode producer and merge objects."""

from __future__ import annotations

from pathlib import Path

from . import _gfx1250_env as env
from ._codeobject import GeneratorError, describe, hkp_pack_module
from ._extract_hsaco import hsaco_from_compiled
from ._gfx1250_codeobject import verify_launch, verify_target
from ._gfx1250_parallel import compile_all
from ._instances import Instance, instances_for
from ._manifest import inputs_digest, sha256, write_op_manifest

OP = "sdpa_bwd_decode"


def verify_object(blob, symbol, threads, pointers, scalars, where):
    metadata = describe(blob, where, symbol)
    verify_target(blob, metadata, where)
    verify_launch(blob, metadata["symbol"], threads, where)
    expected = [("global_buffer", 8, i * 8) for i in range(pointers)]
    expected.extend(("by_value", 4, pointers * 8 + i * 4) for i in range(scalars))
    if metadata["signature"] != tuple(expected):
        raise GeneratorError(f"{where}: decode launch signature disagrees with ELF")
    pack = hkp_pack_module()
    (kernel,) = pack._metadata_document(pack.amdgcn_object(blob, where), where)[
        "amdhsa.kernels"
    ]
    if kernel[".private_segment_fixed_size"] or kernel.get(".vgpr_spill_count", 0):
        raise GeneratorError(f"{where}: decode kernel uses scratch")
    return metadata


def _compile_object(
    builder, filename, symbol, threads, alignments, scalar, *, runtime_width=False
):
    import flydsl.compiler as flyc
    import flydsl.expr as fx

    # These null pointers trace the launch; they do not allocate device buffers.
    args = [
        flyc.from_c_void_p(fx.Uint8, 0, assumed_align=value) for value in alignments
    ]
    if scalar:
        args.append(0.0)
    if runtime_width:
        args.append(fx.Int32(1))
    args.append(fx.Stream(None))

    compiled = flyc.compile(builder, *args, compile_only=True)
    blob = hsaco_from_compiled(compiled, filename)
    metadata = verify_object(
        blob,
        symbol,
        threads,
        len(alignments),
        int(scalar) + int(runtime_width),
        filename,
    )
    return blob, dict(
        file=filename,
        symbol=metadata["symbol"],
        bytes=len(blob),
        sha256=sha256(blob),
        lds_bytes=metadata["group_segment_fixed_size"],
        vgprs=metadata["vgpr_count"],
    )


def _compile(row: Instance):
    from kernels.attention_bwd_gfx1250.fmha_bwd_decode import (
        build_merge,
        build_producer,
        build_streamed_producer,
    )

    k = row.knobs
    h, hk, s, d = (k[name] for name in ("heads_q", "heads_kv", "keys", "width"))
    tiles, threads = k["tiles"], k["producer_threads"]
    waves = threads // 32
    if d in (59, 111) or d < 0:
        from kernels.attention_bwd_gfx1250 import fmha_bwd_decode_odd as odd

        causal = bool(k["causal"])
        per_wave = 4 if causal else 1
        return (
            _compile_object(
                odd.build_producer(row.dtype, 4, h, s, d, causal, per_wave),
                f"{row.name}.hsaco",
                "q1_tail_kv_0" if d < 0 else "q1_odd_kv_0",
                threads,
                (2, 2, 2, 2, 2, 4, 2, 2, 16, 4, 4),
                True,
                runtime_width=d < 0,
            ),
            _compile_object(
                odd.build_merge(row.dtype, 4, h, d, tiles),
                f"{row.name}_merge.hsaco",
                "q1_tail_dq_0" if d < 0 else "q1_odd_dq_0",
                128,
                (16, 2),
                False,
                runtime_width=d < 0,
            ),
        )
    builder = build_streamed_producer if k["streamed_q"] else build_producer
    producer = builder(h, hk, s, d, waves, s // (tiles * waves))
    merge = build_merge(h, d, tiles, 4)
    return (
        _compile_object(
            producer,
            f"{row.name}.hsaco",
            "q1_kv_streamed_0" if k["streamed_q"] else "q1_kv_0",
            threads,
            (16, 16, 16, 16, 16, None, 16, 16, None),
            True,
        ),
        _compile_object(
            merge, f"{row.name}_merge.hsaco", "q1_dq_0", 128, (None, 16), False
        ),
    )


def generate(content: Path, provenance: dict) -> None:
    """Generate into the split-backward generator's isolated staging tree."""
    directory = content / OP / env.TARGET
    directory.mkdir(parents=True)
    digest = inputs_digest(OP, env.TARGET)
    rows = instances_for(OP, env.TARGET)
    built = compile_all(_compile, rows, env.TARGET, lambda row: row.name)
    records = []
    for row, ((producer, primary), (merge, companion)) in zip(rows, built, strict=True):
        (directory / primary["file"]).write_bytes(producer)
        (directory / companion["file"]).write_bytes(merge)
        records.append({**row.to_record(), **primary, "merge": companion})
    if inputs_digest(OP, env.TARGET) != digest:
        raise GeneratorError("backward decode sources changed during generation; rerun")
    write_op_manifest(
        directory, env.TARGET, OP, {**provenance, "inputs_sha256": digest}, records
    )
    from ._manifest import refresh_source_md

    refresh_source_md(directory)
