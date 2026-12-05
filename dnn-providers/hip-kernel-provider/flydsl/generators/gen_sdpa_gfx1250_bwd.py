# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Build the complete concrete gfx1250 split SDPA BWD cohort offline.

The donor table supplies the functional rows and compiler pins, not objects.
Generate all three slots into a fresh FlyDSL content root; publish it only after
checking the objects and running the normal descriptor/packer authoring gates.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import tempfile
from dataclasses import asdict, replace
from pathlib import Path

from . import _gfx1250_env as env
from . import _sdpa_bwd_cdna_build as abi
from . import _sdpa_bwd_rdna_build as donor
from ._codeobject import GeneratorError, arg_records, describe
from ._extract_hsaco import hsaco_from_dump
from ._gfx1250_codeobject import verify_launch, verify_target
from ._gfx1250_parallel import compile_all
from ._instances import DTYPES, SDPA_BWD_GFX11_TARGET, Instance, instances_for
from ._manifest import (
    FLYDSL_DIR,
    MANIFEST_NAME,
    MANIFEST_VERSION,
    _dumps,
    generator_modules,
    inputs_digest,
    sha256,
)
from ._sdpa_bwd_spec import U2_SYMBOLS
from .gen_sdpa_bwd_tailzero import PARAMS as TAILZERO_PARAMS
from .gen_sdpa_bwd_tailzero import PARAMS_HV as TAILZERO_HV_PARAMS
from .gen_sdpa_bwd_tailzero import SYMBOL_HV as TAILZERO_HV_SYMBOLS

OPS = tuple(f"sdpa_bwd_{kind}" for kind in abi.SPLIT_KERNELS)
LDS_LIMIT = 320 * 1024
_SYMBOLS = {
    "prep": "fmha_bwd_prep_gfx11_kernel_0",
    "dkdv": "fmha_bwd_dkdv_gfx1250_kernel_0",
    "dq": "fmha_bwd_dq_gfx1250_kernel_0",
    "dbias_reduce": "fmha_bwd_dbias_reduce_gfx11_kernel_0",
    "tailzero": "fmha_bwd_tailzero_gfx11_kernel_0",
    "tailzero_hv": TAILZERO_HV_SYMBOLS[SDPA_BWD_GFX11_TARGET],
    "c2_producer": "fmha_bwd_dkdv_c2_gfx1250_kernel_0",
    "c2_merge": "fmha_bwd_c2_merge_gfx1250",
    "c3_merge": "fmha_bwd_c2_merge_gfx1250",
    "c4_merge": "fmha_bwd_c2_merge_gfx1250",
}
_FP32_SYMBOLS = {
    "prep": "fmha_bwd_prep_f32_gfx11_kernel_0",
    "dkdv": "fmha_bwd_dkdv_f32_gfx1250_kernel_0",
    "dq": "fmha_bwd_dq_f32_gfx1250_kernel_0",
    "dbias_reduce": "fmha_bwd_dbias_reduce_f32_gfx11_kernel_0",
}


def _functional_key(instance: Instance, donor_tile: int | None = None) -> tuple:
    k = instance.knobs
    return (
        instance.dtype,
        donor_tile or k["head_dim"],
        k["causal"],
        k["has_bias"],
        k["has_dropout"],
        k["padded"],
        k.get("store_db", -1),
        k.get("bias_f32", -1),
        k.get("u2", "auto"),
    )


def _rows(op: str) -> list[tuple[Instance, donor.Spec]]:
    kind = op.removeprefix("sdpa_bwd_")
    pins = {
        _functional_key(instance): spec
        for instance, spec in zip(
            instances_for(op, SDPA_BWD_GFX11_TARGET),
            donor.specs_for(kind, SDPA_BWD_GFX11_TARGET),
            strict=True,
        )
        if spec.hdv in (None, 0, -1)
    }
    rows = []
    for instance in instances_for(op, env.TARGET):
        policy = instance.knobs.get("gfx1250_long_causal_bshd", 0)
        fp32_wmma = policy in (1000, 1001, 1002)
        guarded = fp32_wmma or policy in (
            1,
            2,
            3,
            4,
            6,
            7,
            8,
            9,
            13,
            15,
            16,
            17,
            18,
            19,
        )
        lookup = (
            replace(instance, knobs=instance.knobs | {"padded": 1})
            if guarded
            else instance
        )
        spec = pins[_functional_key(lookup, min(instance.knobs["head_dim"], 256))]
        if guarded:
            spec = replace(spec, padded=0, floor="tail")
            if fp32_wmma:
                tiling = (
                    dict(
                        block_q=instance.knobs["block_q"],
                        block_kv=instance.knobs["block_kv"],
                    )
                    if kind == "dkdv"
                    else dict(
                        block_m=instance.knobs["block_m"],
                        block_n=instance.knobs["block_n"],
                    )
                )
                spec = replace(spec, **tiling)
            elif kind == "dkdv":
                spec = replace(spec, block_q=32)
            elif policy == 16:
                spec = replace(
                    spec,
                    block_m=32,
                    block_n=16,
                    num_waves=4,
                    contraction_shards=2,
                    kt_lds_layout=None,
                    waves_per_eu=2,
                )
            else:
                spec = replace(
                    spec,
                    block_m=64,
                    block_n=32,
                    num_waves=4 if policy in (4, 13, 15) else 8,
                    contraction_shards=1 if policy in (4, 13, 15) else 2,
                )
        elif policy == 5:
            spec = replace(spec, num_waves=4, block_q=32)
        rows.append((instance, spec))
    return rows


def cohort_digest(op: str) -> str:
    """Extend the unchanged legacy digest for this target only.

    The reused prep/companion and donor dependencies are covered by the base;
    concrete source files, compiler generator and compile pins are additional.
    """
    digest = hashlib.sha256(bytes.fromhex(inputs_digest(op, env.TARGET)))
    root = env.KERNELS_SRC_DIR / "kernels" / "attention_bwd_gfx1250"
    if not root.is_dir():
        raise GeneratorError(f"missing concrete backward kernels: {root}")
    paths = set(generator_modules(FLYDSL_DIR, "sdpa_gfx1250_bwd"))
    paths.update(
        p
        for p in root.rglob("*")
        if p.suffix in (".py", ".json", ".hip") and p.is_file()
    )
    for path in sorted(paths):
        if path.parent.name == "generators" and path.name in (
            "_instances.py",
            "_ops.py",
        ):
            continue
        digest.update(path.relative_to(FLYDSL_DIR).as_posix().encode() + b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    for _, spec in _rows(op):
        digest.update(spec.key().encode() + b"\0")
    return digest.hexdigest()


def companion_specs(op: str) -> tuple[str, ...]:
    if op == "sdpa_bwd_dkdv":
        return tuple(f"c{count}_merge,bf16;arch=gfx1250" for count in (2, 3, 4))
    if op != "sdpa_bwd_dq":
        return ()
    return (
        *(
            f"{role},{dtype};arch={env.TARGET}"
            for role in ("dbias_reduce", "tailzero")
            for dtype in (*DTYPES, "fp32")
        ),
        *(f"tailzero_hv,{dtype};arch={env.TARGET}" for dtype in DTYPES),
    )


def _expected_arguments(kind: str, u2: bool = False) -> tuple[tuple, int, list[dict]]:
    if kind == "c2_producer":
        signature, _, args = _expected_arguments("dkdv")
        extra = (("global_buffer", 8, 440), ("global_buffer", 8, 448))
        return signature + extra, 456, args + arg_records(("part_k", "part_v"), extra)
    if kind in ("c2_merge", "c3_merge", "c4_merge"):
        names = (
            "partK",
            "partV",
            "dk",
            "dv",
            "batchK",
            "headK",
            "rowK",
            "batchV",
            "headV",
            "rowV",
            "scale",
            "length",
        )
        signature = tuple(
            ("global_buffer" if i < 4 else "by_value", 8, i * 8) for i in range(10)
        ) + (("by_value", 4, 80), ("by_value", 4, 84))
        return signature, 88, arg_records(names, signature)
    if kind == "tailzero":
        params = TAILZERO_PARAMS
    elif kind == "tailzero_hv":
        params = TAILZERO_HV_PARAMS
    else:
        params = abi._PARAMS[f"{kind}_u2" if u2 else kind]
    signature, names = abi._signature(params)
    size = signature[-1][1] + signature[-1][2]
    return signature, size, arg_records(names, signature)


def _threads(kind: str, knobs: dict) -> int:
    if kind in ("c2_merge", "c3_merge", "c4_merge"):
        return 128
    if kind == "c2_producer":
        return 256
    if kind in ("dkdv", "dq"):
        threads = knobs.get("block_threads")
        allowed = (
            (64,)
            if knobs.get("gfx1250_long_causal_bshd") in (1000, 1001, 1002)
            else (128, 256, 512)
        )
        if type(threads) is not int or threads not in allowed:
            raise GeneratorError(
                f"{kind}: invalid concrete split block size {threads!r}"
            )
        return threads
    return 256


def verify_record(
    kind: str, record: dict, blob: bytes, described: dict, where: str
) -> None:
    """Check every slot or companion against the native dispatch wire contract."""
    if kind == "dkdv" and record.get("knobs", {}).get("gfx1250_long_causal_bshd") in (
        2,
        6,
        7,
        9,
    ):
        kind = "c2_producer"
    verify_target(blob, described, where)
    u2 = record.get("knobs", {}).get("u2") in ("dk", "dv", "dq")
    signature, size, args = _expected_arguments(kind, u2)
    if described["signature"] != signature or described["kernarg_segment_size"] != size:
        raise GeneratorError(
            f"{where}: {kind} ELF kernarg layout disagrees with the split ABI"
        )
    if record.get("args") != args or record.get("kernarg_segment_size") != size:
        raise GeneratorError(
            f"{where}: {kind} manifest argument layout disagrees with the split ABI"
        )
    dtype = record.get("dtype")
    if dtype is None:
        dtype = record.get("spec", "").split(";")[0].split(",")[-1]
    if u2:
        expected_symbol = U2_SYMBOLS[env.TARGET, kind]
    else:
        expected_symbol = (
            _FP32_SYMBOLS.get(kind, _SYMBOLS[kind])
            if dtype == "fp32"
            else _SYMBOLS[kind]
        )
    if (
        record.get("symbol") != expected_symbol
        or described["symbol"] != expected_symbol
    ):
        raise GeneratorError(f"{where}: expected the {kind} symbol {expected_symbol!r}")
    threads = _threads(kind, record.get("knobs", {}))
    if record.get("block") != [threads, 1, 1]:
        raise GeneratorError(
            f"{where}: manifest declares a different launch block than {threads}"
        )
    grid = (
        donor._GRID_RULE_DVONLY
        if record.get("knobs", {}).get("u2") == "dv"
        else donor._GRID_RULE.get(kind)
    )
    if kind in abi.SPLIT_KERNELS and record.get("grid_rule") != grid:
        raise GeneratorError(
            f"{where}: manifest grid disagrees with the split dispatch"
        )
    launch = verify_launch(blob, described["symbol"], threads, where)
    if any(record.get(field) != value for field, value in launch.items()):
        raise GeneratorError(
            f"{where}: manifest wave/workgroup facts disagree with ELF"
        )
    if described["group_segment_fixed_size"] > LDS_LIMIT:
        raise GeneratorError(f"{where}: LDS usage exceeds the gfx1250 limit")


def _launcher(
    kind: str,
    dtype: str,
    spec: donor.Spec | None = None,
    *,
    tile=None,
    transpose_load=False,
    split_kv=False,
    policy=0,
):
    if kind in ("tailzero", "tailzero_hv"):
        from kernels.attention_bwd_rdna import fmha_bwd_tailzero_gfx11 as mod

        build = (
            mod.build_fmha_bwd_tailzero_hv_gfx11_module_primary
            if kind == "tailzero_hv"
            else mod.build_fmha_bwd_tailzero_gfx11_module_primary
        )
        return build(dtype), mod._COMPILE_HINTS, None
    if kind == "dbias_reduce":
        mod, builder = donor._family(
            abi.dbias_reduce_spec(dtype, SDPA_BWD_GFX11_TARGET), kind
        )
        return builder(dtype), mod._COMPILE_HINTS, None
    tile = spec.tile if tile is None else tile
    if kind == "prep":
        if tile != spec.tile:
            mod, builder = donor._family(spec, kind)
            return (
                builder(dtype, tile, bool(spec.padded)),
                abi._hints_of(mod, spec),
                None,
            )
        built = donor.build(spec)
        return built.jf, built.hints, None

    if dtype == "fp32":
        from kernels.attention_bwd_gfx1250 import (
            fmha_bwd_dkdv_f32_gfx11,
            fmha_bwd_dq_f32_gfx11,
        )

        built = donor.build(spec)
        if kind == "dkdv":
            mod = fmha_bwd_dkdv_f32_gfx11
            builder = mod.build_fmha_bwd_dkdv_f32_gfx11_module_primary
        else:
            mod = fmha_bwd_dq_f32_gfx11
            builder = mod.build_fmha_bwd_dq_f32_gfx11_module_primary
        knobs = replace(built.knobs, arch=env.TARGET)
        meta = replace(built.meta, tile=tile, hdim_qk=tile, hdim_vo=tile)
        if kind == "dkdv":
            knobs = replace(knobs, block_dmodel=tile, block_dmodel_v=tile)
        else:
            knobs = replace(knobs, tile=tile)
        fp32_wmma = policy in (1000, 1001, 1002)
        if fp32_wmma:
            knobs = replace(knobs, num_waves=2)
        return builder(meta, knobs, fp32_wmma=fp32_wmma), built.hints, knobs

    from kernels.attention_bwd_gfx1250 import (
        fmha_bwd_dkdv_gfx11,
        fmha_bwd_dq_gfx11,
        tuning,
    )

    meta = donor.Meta(
        dtype,
        spec.tile,
        spec.cls,
        spec.dropout,
        spec.padded,
        spec.tile,
        128 if policy == 5 else spec.tile,
    )
    if kind == "dkdv":
        mod, resolve = fmha_bwd_dkdv_gfx11, tuning.bwd_dkdv_knobs
        builder = mod.build_fmha_bwd_dkdv_gfx11_module_primary
    else:
        mod, resolve = fmha_bwd_dq_gfx11, tuning.bwd_dq_knobs
        builder = mod.build_fmha_bwd_dq_gfx11_module_primary
    overrides = {"split_head_dim": False} if policy == 5 else {}
    if policy in (8, 19):
        overrides = {"num_waves": 4, "transposed_source": "derived"}
    if policy in (13, 15, 17, 18):
        overrides = {"score_relay": True} if kind == "dkdv" else {"single_shard": True}
    knobs = resolve(
        env.TARGET,
        meta.dtype,
        meta.tile,
        meta.cls,
        meta.dropout,
        meta.padded,
        meta.hdim_qk,
        meta.hdim_vo,
        transpose_load=transpose_load,
        **(spec.knobs | overrides),
    )
    if policy in (8, 19):
        # Match the measured four-wave Q32/KV16 ownership without changing dQ.
        layout = tuning.dkdv_lds_layout(
            knobs.block_q,
            256,
            256,
            knobs.num_waves,
            knobs.split_head_dim,
            knobs.transposed_source,
            True,
        )
        knobs = tuning.BwdDkDvKnobs(
            **(
                asdict(knobs)
                | dict(
                    transpose_load=True,
                    lds_bytes=layout.total * 2,
                )
            )
        )
        if knobs.lds_bytes > LDS_LIMIT:
            raise GeneratorError("D256 Q32 dK/dV exceeds the concrete LDS limit")
    if not knobs.legal or knobs.arch != env.TARGET:
        raise GeneratorError(f"illegal concrete tuning for {spec.key()}: {knobs}")
    if tile != spec.tile:
        from kernels.attention_bwd_rdna import (
            fmha_tuning_bwd_dkdv_gfx11 as dkdv_tuning,
            fmha_tuning_bwd_dq_gfx11 as dq_tuning,
        )

        meta = replace(meta, tile=tile, hdim_qk=tile, hdim_vo=tile)
        if kind == "dkdv":
            knobs = replace(
                knobs,
                block_dmodel=tile,
                block_dmodel_v=tile,
                lds_bytes=dkdv_tuning.lds_bytes(
                    knobs.block_q,
                    tile,
                    tile,
                    knobs.num_waves,
                    knobs.split_head_dim,
                    knobs.transposed_source,
                ),
            )
        else:
            knobs = replace(
                knobs,
                tile=tile,
                slice=tile // knobs.contraction_shards,
                lds_bytes=dq_tuning.lds_bytes(
                    tile,
                    knobs.num_waves,
                    knobs.contraction_shards,
                    knobs.block_n,
                    knobs.kt_lds_layout,
                ),
            )
        if knobs.lds_bytes > LDS_LIMIT:
            raise GeneratorError(f"{kind}: widened tile exceeds the concrete LDS limit")
    if policy == 4:
        launch = builder(meta, knobs, runtime_axes=(), native_k32=True, transport="tdm")
    elif policy in (5, 16):
        launch = builder(meta, knobs, runtime_axes=(), native_k32=True)
    elif policy in (13, 15, 17, 18):
        if kind == "dkdv":
            launch = builder(
                meta,
                knobs,
                runtime_axes=(),
                score_relay=True,
                paired_score_relay=policy in (17, 18),
            )
        else:
            launch = builder(
                meta, knobs, runtime_axes=(), native_k32=True, single_shard=True
            )
    elif split_kv:
        # Keep the legacy C2 call intact; C3/C4 use the identical producer ABI.
        split_options = {"split_count": policy - 3} if policy in (6, 7) else {}
        if policy == 9:
            split_options["prefix_keys"] = 896
        launch = builder(meta, knobs, runtime_axes=(), split_kv=True, **split_options)
    else:
        launch = builder(meta, knobs, runtime_axes=())
    hints = abi._hints_of(mod, spec)
    if policy == 5:
        # The bundled scheduler regresses the mixed-width K32 loop with trackers enabled.
        hints = hints | {
            "llvm_options": hints["llvm_options"]
            | {"amdgpu-use-amdgpu-trackers": False}
        }
    return launch, hints, knobs


def _compile_c2_merge(kind: str) -> tuple[bytes, dict]:
    sdk = Path(os.environ["ROCM_PATH"])
    src = env.KERNELS_SRC_DIR / "kernels/attention_bwd_gfx1250/c2_merge.hip"
    with tempfile.TemporaryDirectory(prefix="flydsl-c2-merge-") as scratch:
        bundle = Path(scratch) / "merge.bundle"
        obj = Path(scratch) / "merge.hsaco"
        subprocess.run(
            [
                str(sdk / "llvm/bin/clang++"),
                "-x",
                "hip",
                "--cuda-device-only",
                "--offload-arch=gfx1250",
                "-O3",
                "-fno-fast-math",
                "-ffp-contract=off",
                f"--rocm-path={sdk}",
                f"-DHIPDNN_BWD_GRADIENT_SPLITS={kind[1]}",
                str(src),
                "-o",
                str(bundle),
            ],
            check=True,
        )
        subprocess.run(
            [
                str(sdk / "llvm/bin/clang-offload-bundler"),
                "--type=o",
                f"--input={bundle}",
                "--targets=hipv4-amdgcn-amd-amdhsa--gfx1250",
                f"--output={obj}",
                "--unbundle",
            ],
            check=True,
        )
        blob = obj.read_bytes()
    _, size, args = _expected_arguments("c2_merge")
    symbol = _SYMBOLS["c2_merge"]
    record = dict(
        spec=f"{kind},bf16;arch=gfx1250",
        dtype="bf16",
        file=f"sdpa_bwd_dkdv_{kind}.hsaco",
        symbol=symbol,
        args=args,
        kernarg_segment_size=size,
        block=[128, 1, 1],
        sha256=sha256(blob),
        bytes=len(blob),
        **verify_launch(blob, symbol, 128, str(src)),
    )
    verify_record(kind, record, blob, describe(blob, str(src)), str(src))
    return blob, record


def _compile(task: tuple) -> tuple[bytes, dict]:
    import flydsl.compiler as flyc
    from flydsl.compiler.jit_function import JitFunction
    from flydsl.compiler.kernel_function import CompilationContext

    kind, dtype, instance, spec = task
    if kind in ("c2_merge", "c3_merge", "c4_merge"):
        return _compile_c2_merge(kind)
    policy = instance.knobs.get("gfx1250_long_causal_bshd", 0) if instance else 0
    split_kv = policy in (2, 6, 7, 9)
    label = instance.name if instance else f"{kind},{dtype};arch={env.TARGET}"
    try:
        tile = instance.knobs["head_dim"] if instance is not None else None
        launch, hints, tuning = _launcher(
            kind,
            dtype,
            spec,
            tile=tile,
            transpose_load=policy in (1, 2, 3, 4, 6, 7, 9, 13, 15, 17, 18),
            split_kv=split_kv,
            policy=policy,
        )
        jit = launch if isinstance(launch, JitFunction) else abi._single_jit(launch)
        if tuning is not None:
            resolved = donor.geometry_of(
                abi.Built(spec, jit, None, None, tuning, hints)
            )
            if any(
                instance.knobs.get(name) != value for name, value in resolved.items()
            ):
                raise GeneratorError(
                    f"concrete launch geometry {resolved} disagrees with the catalog"
                )
        with tempfile.TemporaryDirectory(prefix=f"flydsl-bwd-{kind}-") as scratch:
            dump = Path(scratch)
            env.set_dump_dir(dump)
            with CompilationContext.compile_hints(hints):
                flyc.compile(jit, *abi.synth_compile_args(jit))
            blob, _ = hsaco_from_dump(dump)
        described = describe(blob, label)
        threads = _threads(kind, instance.knobs if instance is not None else {})
        _, size, args = _expected_arguments(
            "c2_producer" if split_kv else kind, bool(spec and spec.u2)
        )
        record = instance.to_record() if instance else {"spec": label}
        if instance:
            record.update(
                grid_rule=instance.knobs["grid"],
                build_status="ok",
                donor_spec=spec.key(),
            )
        record.update(
            file=f"{instance.name if instance else sha256(label.encode())[:12]}.hsaco",
            symbol=described["symbol"],
            args=args,
            kernarg_segment_size=size,
            block=[threads, 1, 1],
            sha256=sha256(blob),
            bytes=len(blob),
            lds_bytes=described["group_segment_fixed_size"],
            vgprs=described["vgpr_count"],
            vgpr_spills=described.get("vgpr_spill_count", 0),
            **verify_launch(blob, described["symbol"], threads, label),
        )
        verify_record(kind, record, blob, described, label)
        return blob, record
    except Exception as exc:
        raise GeneratorError(f"{label}: {exc}") from exc


def generate(out_root: Path, shared_descriptor_root: Path | None = None) -> None:
    if out_root.exists() or out_root.is_symlink():
        raise GeneratorError(
            f"{out_root} already exists; select a fresh FlyDSL content root"
        )
    env.prepare(env.TARGET)
    provenance = env.provenance(env.TARGET)
    # These upstream pins identify the forward port, not Brian's backward code.
    provenance.pop("aiter_kernels_commit")
    provenance.pop("rdna_source_commit")
    digests = {op: cohort_digest(op) for op in OPS}
    out_root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".flydsl-gfx1250-bwd-", dir=out_root.parent
    ) as scratch:
        stage = Path(scratch) / "FlyDSL"
        for op in OPS:
            kind = op.removeprefix("sdpa_bwd_")
            tasks = [(kind, row.dtype, row, spec) for row, spec in _rows(op)]
            row_count = len(tasks)
            for spec_key in companion_specs(op):
                role, dtype = spec_key.split(";")[0].split(",")
                tasks.append((role, dtype, None, None))
            built = compile_all(
                _compile,
                tasks,
                env.TARGET,
                lambda t: t[2].name if t[2] else f"{t[0]},{t[1]}",
            )
            directory = stage / op / env.TARGET
            directory.mkdir(parents=True)
            for blob, record in built:
                (directory / record["file"]).write_bytes(blob)
            manifest = {
                "manifest_version": MANIFEST_VERSION,
                "arch": env.TARGET,
                "op": op,
                "toolchain": {**provenance, "inputs_sha256": digests[op]},
                "instances": [record for _, record in built[:row_count]],
            }
            if len(built) > row_count:
                manifest["companions"] = [record for _, record in built[row_count:]]
            (directory / MANIFEST_NAME).write_text(
                _dumps(manifest) + "\n", encoding="utf-8"
            )
        if any(cohort_digest(op) != digests[op] for op in OPS):
            raise GeneratorError("backward sources changed during generation; rerun")
        command = [
            sys.executable,
            str(FLYDSL_DIR / "gen_descriptors.py"),
            "--arch",
            env.TARGET,
            "--content-dir",
            str(stage),
        ]
        subprocess.run(command, check=True)
        subprocess.run([*command, "--check"], check=True)
        # Verify the shared KMD/UED/UDD/UMD are unchanged before handing these
        # slot packs to a caller who may overlay them on a legacy product.
        for shared in stage.glob("*/*.json"):
            incumbent = (
                shared_descriptor_root or env.CONTENT_DIR
            ) / shared.relative_to(stage)
            if shared_descriptor_root is not None and not incumbent.is_file():
                raise GeneratorError(
                    f"missing shared descriptor reference: {incumbent}"
                )
            if incumbent.is_file() and shared.read_bytes() != incumbent.read_bytes():
                raise GeneratorError(
                    f"{shared.name}: concrete cohort changes a shared descriptor"
                )
        stage.rename(out_root)
    print(f"Wrote verified split backward content to {out_root}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=[env.TARGET], default=env.TARGET)
    parser.add_argument(
        "--out-root", type=Path, required=True, help="fresh FlyDSL content root"
    )
    parser.add_argument(
        "--shared-descriptor-root",
        type=Path,
        help="reference FlyDSL root with standard regenerated shared schemas",
    )
    args = parser.parse_args()
    try:
        generate(
            args.out_root.resolve(),
            (
                args.shared_descriptor_root.resolve()
                if args.shared_descriptor_root
                else None
            ),
        )
    except (
        GeneratorError,
        env.FlydslEnvError,
        subprocess.CalledProcessError,
        OSError,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
