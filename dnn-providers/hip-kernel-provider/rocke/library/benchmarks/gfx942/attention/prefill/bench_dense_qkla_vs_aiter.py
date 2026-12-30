#!/usr/bin/env python3
"""gfx942 BF16 D128 causal prefill: production dispatch vs the QK-lookahead knob
pin vs AITER's asm FMHA v3 forward, in one process on one HIP stream.

Arms (all on the same shared inputs, all on one dedicated HIP stream):

   production      rocKE production dispatch (``spec_id`` gfx942_dense, no knobs)
   xcd_local       rocKE default body with ``persist_decode="xcd_local"``
   qkla_off        same six knobs as ``QKLA_KNOBS`` with ``qk_lookahead=False``
   qk_lookahead    rocKE ``spec_id`` gfx942_dense pinned to ``QKLA_KNOBS``
   aiter_shipped   AITER ``flash_attn_func(..., causal=True)``: its shipped selection,
                   the default ``how_v3_bf16_cvt`` (RTNA bf16 output rounding)
   aiter_rtne      the same with ``how_v3_bf16_cvt=0``: RTNE output rounding, the
                   rounding the rocKE kernels use (equivalent work)

Method, per shape:

1. Resolve all rocKE specs through dispatch, record each arm's replay record
   (spec_id, tuning_id, knobs, spec_hash) and replay it before timing. Compile one
   HSACO per rocKE arm and record its static resources.
2. One shared input set: N(0, 1) rounded to bf16, scaled by ``--input-scale``
   (default 1.0 so softmax stays non-uniform and K/V row permutations fail the
   gate; smaller scales such as 0.2 flatten softmax) and rounded again. One
   chunked NumPy FP32 causal GQA reference over those exact inputs.
3. Before timing, every arm runs once (rocKE outputs poisoned with 0xFF first) and
   every output element is checked against the reference (``--tolerance``,
   default ``attention`` using ``attention_tolerance('bf16')``, element-wise and
   row-RMS-relative; or ``allclose`` with ``--atol`` / ``--rtol``).
4. ``--warmup`` round-robin launches per arm, then ``--rounds`` rounds with the arm
   order shuffled per round. Each arm's block is a HIP start event, ``--repeat``
   back-to-back launches with no host synchronization between them (rocKE
   launchers under ``no_fence``, as ``rocke.runtime.time_launches`` times), and a
   HIP stop event; per-launch time = elapsed / repeat. The last output of every
   block is checked against the reference outside the timed span.
5. Per arm, the median of its per-round times; a ratio is the ratio of two
   medians, and its paired range the min/max of the same-round ratios.

Run it at least three times (independent processes) and combine the runs with
``--combine``: the reported ratio is the median of the runs' ratios with their
min/max. Absolute times stay in the local ``--out-dir`` CSVs; publish ratios only.
A dirty checkout is refused unless ``--allow-dirty``; ``--combine`` refuses
``dirty_checkout_allowed`` runs unless ``--accept-frozen-provenance`` is passed
(and can verify every recorded ``source_sha256`` against a Git checkout via
``--verify-against-git``). By default this script runs the rocKE arms torch-free;
pass ``--extra-arms-script`` (e.g.
``dnn-providers/hip-kernel-provider/scripts/bench_dense_qkla_aiter_arms.py``) to
include external PyTorch/AITER arms in the same process on the same HIP stream.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import random
import statistics
import subprocess
import sys
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_rocke_7way_specs as b7  # noqa: E402  (shared harness helpers)

# The QK-lookahead pipeline as a gfx942_dense knob pin: the flag, its prerequisites
# and the xcd_local decode it runs on.
QKLA_KNOBS = {
    "qk_lookahead": True,
    "block_m": 256,
    "lds_num_buffers": 2,
    "v_reg_prefetch": True,
    "causal_diag_split": True,
    "lds_row_pad": 0,
    "persist_decode": "xcd_local",
}
# rocKE arm -> knobs pinned on spec_id gfx942_dense ({}: production's default).
ROCKE_ARMS = {
    "production": {},
    "xcd_local": {"persist_decode": "xcd_local"},
    "qkla_off": {**QKLA_KNOBS, "qk_lookahead": False},
    "qk_lookahead": QKLA_KNOBS,
}
# (baseline, candidate): speedup = median(baseline) / median(candidate).
# Ablation chain: production -> xcd_local (decode alone) -> qkla_off (remaining
# knobs on top of xcd_local) -> qk_lookahead (flag on top).
# (production, qkla_off) is the subtotal (decode + remaining knobs);
# (production, qk_lookahead) is the headline total.
PAIRS = (
    ("production", "xcd_local"),
    ("xcd_local", "qkla_off"),
    ("qkla_off", "qk_lookahead"),
    ("production", "qkla_off"),
    ("production", "qk_lookahead"),
    ("aiter_shipped", "qk_lookahead"),
    ("aiter_rtne", "qk_lookahead"),
    ("aiter_shipped", "production"),
)
HASHED_SOURCES = (
    *b7.HASHED_SOURCES,
    "library/kernels/common/attention_dense_decode.py",
    "library/benchmarks/gfx942/attention/prefill/bench_dense_qkla_vs_aiter.py",
)
DEFAULT_GIT_ROCKE_PREFIX = "dnn-providers/hip-kernel-provider/rocke"


def _load_extra_arms(path: Path):
    spec = importlib.util.spec_from_file_location("_bench_extra_arms", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load --extra-arms-script: {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for attr in ("ARM_NAMES", "provenance", "prepare"):
        if not hasattr(mod, attr):
            raise SystemExit(f"--extra-arms-script {path} missing required {attr}")
    return mod


def _source_hashes(rocke: Path) -> dict[str, str]:
    return {rel: b7._file_sha256(rocke / rel) for rel in HASHED_SOURCES}


def _bf16_inputs(shape, scale: float, seed: int):
    from rocke.numeric.bf16 import bf16_to_f32, f32_to_bf16

    rng = np.random.default_rng(seed)

    def one(dims):
        x = bf16_to_f32(f32_to_bf16(rng.standard_normal(dims, dtype=np.float32)))
        return f32_to_bf16(x * np.float32(scale))

    q = one((shape.batch, shape.seqlen, shape.hq, shape.d))
    k = one((shape.batch, shape.seqlen, shape.hkv, shape.d))
    v = one((shape.batch, shape.seqlen, shape.hkv, shape.d))
    return q, k, v


def _tolerance_provenance(mode: str, atol: float, rtol: float) -> dict:
    if mode == "attention":
        from tests._attention_tolerance import attention_tolerance

        tol = attention_tolerance("bf16")
        return {
            "mode": "attention",
            "dtype": "bf16",
            "atol": float(tol.atol),
            "rtol": float(tol.rtol),
            "row_rms_rtol": float(tol.row_rms_rtol),
        }
    if mode == "allclose":
        return {"mode": "allclose", "atol": float(atol), "rtol": float(rtol)}
    raise ValueError(f"unknown tolerance mode: {mode!r}")


def _validate_output(
    actual_bits: np.ndarray,
    reference: np.ndarray,
    *,
    mode: str,
    atol: float,
    rtol: float,
    chunk: int = 256,
) -> dict:
    """Check every BF16 output element against the FP32 reference, chunked on host."""
    from rocke.numeric.bf16 import bf16_to_f32
    from rocke.numeric.compare import Tolerance, tolerance_excess

    if actual_bits.shape != reference.shape:
        raise AssertionError(
            f"output shape {actual_bits.shape} != reference {reference.shape}"
        )
    if not np.isfinite(reference).all():
        raise AssertionError("FP32 reference contains nonfinite values")
    if mode == "attention":
        from tests._attention_tolerance import attention_tolerance

        tol = attention_tolerance("bf16")
        row_rms_rtol = float(tol.row_rms_rtol)
    elif mode == "allclose":
        tol = Tolerance(atol=atol, rtol=rtol)
        row_rms_rtol = 0.0
    else:
        raise ValueError(f"unknown tolerance mode: {mode!r}")

    max_abs = 0.0
    max_rel = 0.0
    max_excess = 0.0
    for b in range(reference.shape[0]):
        for qs in range(0, reference.shape[1], chunk):
            sl = slice(qs, qs + chunk)
            actual32 = bf16_to_f32(actual_bits[b, sl])
            expected = reference[b, sl]
            chunk_excess = tolerance_excess(actual32, expected, tol)
            max_excess = max(max_excess, chunk_excess)
            if not np.isfinite(actual32).all():
                max_abs = float("nan")
                max_rel = float("nan")
            elif math.isfinite(max_abs):
                diff = np.abs(actual32 - expected)
                max_abs = max(max_abs, float(diff.max()))
                max_rel = max(
                    max_rel, float((diff / np.maximum(np.abs(expected), 1e-6)).max())
                )
    passed = bool(math.isfinite(max_excess) and max_excess <= 1.0)
    return {
        "passed": passed,
        "max_abs": max_abs,
        "max_rel": max_rel,
        "max_excess": max_excess,
        "tolerance": mode,
        "atol": float(tol.atol),
        "rtol": float(tol.rtol),
        "row_rms_rtol": row_rms_rtol,
    }


def _run_shape(args, shape, stream, out_dir, rng, extra_arms, rows):
    import kernels.gfx942.attention_dense as dense
    from dispatch.attention import attention_tuning_spec
    from rocke.helpers.compile import compile_kernel
    from rocke.numeric.bf16 import bf16_to_f32
    from rocke.runtime import KernelLauncher, LaunchConfig, no_fence
    from rocke.runtime.hip_module import Runtime

    rt = Runtime()
    extra_names = tuple(extra_arms.ARM_NAMES) if extra_arms is not None else ()
    arms = (*ROCKE_ARMS, *extra_names)
    print(f"\n=== {shape.label}: arms {list(arms)} ===", flush=True)

    # --- rocKE arms through dispatch, replayed before anything is timed.
    specs, replay = {}, {}
    for name, knobs in ROCKE_ARMS.items():
        req = replace(b7.make_request(shape), spec_id=b7.SPEC_ID)
        tuned = attention_tuning_spec(req, b7.SPEC_ID, knobs=knobs)
        record = b7.replay_record(req, tuned)
        if b7.replay_spec_hash(req, record) != record["spec_hash"]:
            raise RuntimeError(f"{shape.label}/{name}: replay changed spec_hash")
        ok, why = dense.supports_attention_dense(tuned.kernel_spec, arch="gfx942")
        if not ok:
            raise RuntimeError(f"{shape.label}/{name} rejected: {why}")
        specs[name], replay[name] = tuned.kernel_spec, record
    if (
        not specs["qk_lookahead"].qk_lookahead
        or specs["qkla_off"].qk_lookahead
        or specs["production"].qk_lookahead
        or specs["xcd_local"].persist_decode != "xcd_local"
    ):
        raise RuntimeError(
            f"{shape.label}: unexpected rocKE arm specs for ablation chain"
        )

    q_bits, k_bits, v_bits = _bf16_inputs(shape, args.input_scale, args.seed)
    q, k, v = (b7._device(x) for x in (q_bits, k_bits, v_bits))
    poison = np.full(q_bits.shape, 0xFFFF, dtype=np.uint16)
    outputs = {name: b7._device(poison) for name in ROCKE_ARMS}
    scale = 1.0 / math.sqrt(shape.d)

    launch, static, compiled = {}, [], {}
    for name, spec in specs.items():
        art = compile_kernel(
            dense.build_attention_dense(spec, arch="gfx942"),
            arch="gfx942",
            backend="python",
            capture_ir_text=False,
        )
        path = out_dir / "hsaco" / shape.label / f"{name}.hsaco"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(art.hsaco)
        digest = hashlib.sha256(art.hsaco).hexdigest()
        compiled[name] = {"kernel_name": art.kernel_name, "hsaco_sha256": digest}
        static.append(
            {
                "shape": shape.label,
                "arm": name,
                "kernel_name": art.kernel_name,
                "hsaco_sha256": digest,
                **b7.static_resources(art.hsaco, path),
            }
        )
        launcher = KernelLauncher(
            hsaco=art.hsaco,
            kernel_name=art.kernel_name,
            signature=dense.attention_dense_signature(spec),
        )
        config = LaunchConfig(
            grid=dense.attention_dense_grid(spec),
            block=dense.attention_dense_block(spec),
            stream=stream,
        )
        values = {
            "q_ptr": q,
            "k_ptr": k,
            "v_ptr": v,
            "o_ptr": outputs[name],
            "scale": scale,
            **dense.attention_dense_runtime_args(spec),
        }
        launch[name] = lambda launcher=launcher, values=values, config=config: launcher(
            values, config=config
        )

    extra_download = None
    extra_calls = {}
    if extra_arms is not None:
        extra_launch, extra_download, extra_calls = extra_arms.prepare(
            q_bits, k_bits, v_bits, scale=scale, stream=stream
        )
        launch.update(extra_launch)
    print("  FP32 reference...", flush=True)
    reference = b7.fp32_reference(
        bf16_to_f32(q_bits),
        bf16_to_f32(k_bits),
        bf16_to_f32(v_bits),
        scale=scale,
        chunk=args.reference_chunk,
    )
    del q_bits, k_bits, v_bits, poison

    def check(name, stage, rnd=""):
        if name in ROCKE_ARMS:
            bits = b7._download_bf16(outputs[name], reference.shape)
        else:
            bits = extra_download(name)
        res = _validate_output(
            bits,
            reference,
            mode=args.tolerance,
            atol=args.atol,
            rtol=args.rtol,
        )
        rows["validation"].append(
            dict(
                shape=shape.label,
                arm=name,
                stage=stage,
                round=rnd,
                max_abs=f"{res['max_abs']:.6e}",
                max_rel=f"{res['max_rel']:.6e}",
                max_excess=f"{res['max_excess']:.6e}",
                tolerance=res["tolerance"],
                atol=res["atol"],
                rtol=res["rtol"],
                row_rms_rtol=res["row_rms_rtol"],
                passed=res["passed"],
            )
        )
        if not res["passed"]:
            raise AssertionError(
                f"{shape.label}/{name} ({stage} {rnd}): failed {res['tolerance']} "
                f"correctness gate (max_excess={res['max_excess']:.3g} > 1.0, "
                f"max_abs={res['max_abs']:.3e})"
            )

    for name in arms:
        launch[name]()
        rt.wait_stream(stream)
        check(name, "pre_timing")

    with no_fence():
        for _ in range(args.warmup):
            for name in arms:
                launch[name]()
    rt.wait_stream(stream)

    for rnd in range(args.rounds):
        order = list(arms)
        rng.shuffle(order)
        for position, name in enumerate(order):
            start, stop = rt.event(), rt.event()
            try:
                with no_fence():
                    start.record(stream=stream)
                    for _ in range(args.repeat):
                        launch[name]()
                    stop.record(stream=stream)
                stop.synchronize()
                ms = float(start.elapsed_to(stop)) / args.repeat
            finally:
                start.destroy()
                stop.destroy()
            rt.wait_stream(stream)
            check(name, "post_block", rnd)
            rows["runs"].append(
                dict(
                    shape=shape.label,
                    arm=name,
                    round=rnd,
                    position=position,
                    repeat=args.repeat,
                    ms_per_launch=f"{ms:.9f}",
                )
            )

    rows["static"].extend(static)
    rows["resolved"].append(
        {
            "shape": shape.label,
            "shape_fields": asdict(shape),
            "specs": {n: asdict(s) for n, s in specs.items()},
            "kernel_names": {n: s.kernel_name() for n, s in specs.items()},
            "replay": replay,
            "compiled": compiled,
            "aiter_calls": extra_calls,
        }
    )


def _summarize(runs: list[dict]) -> list[dict]:
    """Per shape and pair: ratio of medians and the same-round min/max."""
    by = {}
    for r in runs:
        by.setdefault(r["shape"], {}).setdefault(r["arm"], {})[int(r["round"])] = float(
            r["ms_per_launch"]
        )
    out = []
    for shape, arms in by.items():
        for base, cand in PAIRS:
            if base not in arms or cand not in arms:
                continue
            per_round = [arms[base][k] / arms[cand][k] for k in arms[cand]]
            out.append(
                dict(
                    shape=shape,
                    baseline=base,
                    candidate=cand,
                    speedup=statistics.median(arms[base].values())
                    / statistics.median(arms[cand].values()),
                    paired_min=min(per_round),
                    paired_max=max(per_round),
                )
            )
    return out


def _write_csv(path: Path, rows: list[dict]) -> None:
    if rows:
        b7.write_csv(path, tuple(rows[0]), rows)


def _verify_hashes_against_git(
    repo_root: Path, head_sha: str, hashes: dict[str, str], rocke_prefix: str
) -> None:
    """Verify every recorded source_sha256 entry against ``git show <head>:<path>``."""
    if not repo_root.is_dir():
        raise SystemExit(
            f"refusing to combine: --verify-against-git repo does not exist: {repo_root}"
        )
    check_commit = subprocess.run(
        ["git", "-C", str(repo_root), "cat-file", "-e", f"{head_sha}^{{commit}}"],
        capture_output=True,
        check=False,
    )
    if check_commit.returncode != 0:
        raise SystemExit(
            f"refusing to combine: commit {head_sha} not found in git repo {repo_root}"
        )
    prefix = rocke_prefix.strip("/")
    for rel, recorded in sorted(hashes.items()):
        blob_path = f"{prefix}/{rel}" if prefix else rel
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "show", f"{head_sha}:{blob_path}"],
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            detail = proc.stderr.decode(errors="replace").strip()
            raise SystemExit(
                f"refusing to combine: git show {head_sha}:{blob_path} failed "
                f"in {repo_root}: {detail}"
            )
        actual = hashlib.sha256(proc.stdout).hexdigest()
        if actual != recorded:
            raise SystemExit(
                f"refusing to combine: source_sha256 mismatch against git "
                f"{head_sha} for {rel}: provenance={recorded} vs git={actual}"
            )
    print(
        f"Verified {len(hashes)} source_sha256 entries against git {head_sha} "
        f"in {repo_root}"
    )


def combine(
    dirs: list[Path],
    *,
    accept_frozen_provenance: bool = False,
    verify_against_git: Path | None = None,
    git_rocke_prefix: str = DEFAULT_GIT_ROCKE_PREFIX,
) -> int:
    """Median over independent runs of each pair's speedup, with min/max."""
    table = {}
    ref_dir: Path | None = None
    ref_head: str | None = None
    ref_hashes: dict[str, str] | None = None
    ref_dirty_allowed: bool | None = None
    ref_frozen_meta: tuple[str | None, str | None] | None = None
    ref_method: dict | None = None
    seen_seeds: dict[object, Path] = {}
    for d in dirs:
        prov = json.loads((d / "provenance.json").read_text())
        git_info = prov.get("git") or {}
        head = git_info.get("head_sha")
        hashes = prov.get("source_sha256")
        if not head or not isinstance(hashes, dict) or not hashes:
            raise SystemExit(
                f"refusing to combine {d}: provenance.json lacks head_sha or source_sha256"
            )
        dirty_allowed = bool(prov.get("dirty_checkout_allowed"))
        working_tree_dirty = git_info.get("working_tree_dirty")
        head_sha_source = git_info.get("head_sha_source")
        snapshot_digest = git_info.get("snapshot_digest")
        if dirty_allowed:
            is_frozen = (
                isinstance(head_sha_source, str)
                and bool(head_sha_source.strip())
                and working_tree_dirty is None
            )
            if not is_frozen:
                raise SystemExit(
                    f"refusing to combine {d}: dirty_checkout_allowed is true "
                    f"for a non-frozen run (working_tree_dirty={working_tree_dirty!r}, "
                    f"head_sha_source={head_sha_source!r})"
                )
            if not accept_frozen_provenance:
                raise SystemExit(
                    f"refusing to combine {d}: provenance has "
                    "dirty_checkout_allowed=true (frozen workspace with "
                    "launcher-asserted HEAD); pass --accept-frozen-provenance "
                    "(and --verify-against-git REPO_ROOT to verify source_sha256)"
                )
        elif working_tree_dirty is not False:
            raise SystemExit(
                f"refusing to combine {d}: working_tree_dirty={working_tree_dirty!r} "
                "is not a clean Git checkout"
            )
        method = prov.get("method")
        if not isinstance(method, dict) or "seed" not in method:
            raise SystemExit(
                f"refusing to combine {d}: provenance.json lacks method or method.seed"
            )
        seed = method["seed"]
        if seed in seen_seeds:
            raise SystemExit(
                f"refusing to combine duplicate seed {seed!r}: {seen_seeds[seed]} vs {d}"
            )
        seen_seeds[seed] = d
        method_no_seed = {k: v for k, v in method.items() if k != "seed"}
        frozen_meta = (head_sha_source, snapshot_digest)
        if ref_dir is None:
            ref_dir, ref_head, ref_hashes = d, head, hashes
            ref_dirty_allowed, ref_frozen_meta = dirty_allowed, frozen_meta
            ref_method = method_no_seed
        else:
            if head != ref_head:
                raise SystemExit(
                    f"refusing to combine runs from different HEADs: "
                    f"{ref_dir} ({ref_head}) vs {d} ({head})"
                )
            if dirty_allowed != ref_dirty_allowed:
                raise SystemExit(
                    f"refusing to combine runs with differing dirty_checkout_allowed: "
                    f"{ref_dir} ({ref_dirty_allowed}) vs {d} ({dirty_allowed})"
                )
            if frozen_meta != ref_frozen_meta:
                raise SystemExit(
                    f"refusing to combine runs with differing head_sha_source or "
                    f"snapshot_digest: {ref_dir} ({ref_frozen_meta!r}) vs "
                    f"{d} ({frozen_meta!r})"
                )
            if hashes != ref_hashes:
                changed = sorted(
                    k
                    for k in set(ref_hashes) | set(hashes)
                    if ref_hashes.get(k) != hashes.get(k)
                )
                raise SystemExit(
                    f"refusing to combine runs with differing source_sha256 "
                    f"({ref_dir} vs {d}): {', '.join(changed)}"
                )
            if method_no_seed != ref_method:
                changed = sorted(
                    k
                    for k in set(ref_method) | set(method_no_seed)
                    if ref_method.get(k) != method_no_seed.get(k)
                )
                raise SystemExit(
                    f"refusing to combine runs with differing method "
                    f"({ref_dir} vs {d}): {', '.join(changed)}"
                )
        if dirty_allowed:
            print(
                f"{d}: HEAD {head} (launcher-asserted; frozen workspace, "
                f"snapshot_digest={snapshot_digest})"
            )
        else:
            print(f"{d}: HEAD {head} dirty={working_tree_dirty}")
        with (d / "ratios.csv").open() as f:
            for r in csv.DictReader(f):
                key = (r["shape"], r["baseline"], r["candidate"])
                table.setdefault(key, []).append(float(r["speedup"]))
    if verify_against_git is not None:
        assert ref_head is not None and ref_hashes is not None
        _verify_hashes_against_git(
            verify_against_git, ref_head, ref_hashes, git_rocke_prefix
        )
    if ref_dirty_allowed:
        if verify_against_git is None:
            print(
                "NOTE: HEAD is launcher-asserted (frozen provenance accepted "
                "without --verify-against-git)."
            )
        else:
            print(
                "NOTE: HEAD was launcher-asserted (frozen provenance); "
                "all source_sha256 entries matched git."
            )
    pairs = sorted({(b, c) for _, b, c in table})
    shapes = sorted({s for s, _, _ in table})
    print("\n| shape | " + " | ".join(f"{c} vs {b}" for b, c in pairs) + " |")
    print("|---" * (len(pairs) + 1) + "|")
    for s in shapes:
        cells = []
        for b, c in pairs:
            v = table.get((s, b, c))
            cells.append(
                f"{statistics.median(v):.3f}x ({min(v):.3f}-{max(v):.3f}, n={len(v)})"
                if v
                else "-"
            )
        print(f"| {s} | " + " | ".join(cells) + " |")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--rocke-root")
    p.add_argument("--shape", type=b7.parse_shape, action="append")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--repeat", type=int, default=50)
    p.add_argument("--seed", type=int, default=942)
    p.add_argument(
        "--input-scale",
        type=float,
        default=1.0,
        help="scale applied to N(0,1) Q/K/V inputs (default 1.0; smaller values "
        "flatten softmax and can mask K/V row permutations)",
    )
    p.add_argument("--reference-chunk", type=int, default=128)
    p.add_argument(
        "--tolerance",
        choices=("attention", "allclose"),
        default="attention",
        help="correctness gate against the chunked FP32 reference: 'attention' "
        "(default) uses attention_tolerance('bf16') (element-wise, row-RMS-relative); "
        "'allclose' uses fixed --atol / --rtol",
    )
    p.add_argument(
        "--atol",
        type=float,
        default=None,
        help="absolute tolerance for --tolerance allclose (default 1e-2)",
    )
    p.add_argument(
        "--rtol",
        type=float,
        default=None,
        help="relative tolerance for --tolerance allclose (default 1e-2)",
    )
    p.add_argument("--out-dir", default="~/rocke_qkla_vs_aiter_results")
    p.add_argument(
        "--extra-arms-script",
        help="optional external Python plugin adding extra arms (e.g. AITER/torch)",
    )
    p.add_argument(
        "--no-aiter",
        action="store_true",
        help="ignore --extra-arms-script (default already runs rocKE arms torch-free)",
    )
    p.add_argument("--allow-dirty", action="store_true")
    p.add_argument(
        "--frozen-source-head",
        metavar="SHA",
        help="for a frozen (non-Git) workspace: the 40-hex commit the workspace was "
        "frozen from; recorded as git.head_sha so --combine accepts the run. "
        "Verify it afterwards against the recorded source_sha256 file hashes.",
    )
    p.add_argument(
        "--frozen-snapshot-digest",
        metavar="DIGEST",
        help="the rocke-gpu snapshot digest of the frozen workspace, recorded as-is",
    )
    p.add_argument("--combine", nargs="+", metavar="RUN_DIR")
    p.add_argument(
        "--accept-frozen-provenance",
        action="store_true",
        help="with --combine: allow combining frozen-workspace runs whose "
        "provenance has dirty_checkout_allowed=true (HEAD is launcher-asserted)",
    )
    p.add_argument(
        "--verify-against-git",
        metavar="REPO_ROOT",
        help="with --combine: verify every recorded source_sha256 entry against "
        "git show <head_sha>:<git-rocke-prefix>/<path> in REPO_ROOT",
    )
    p.add_argument(
        "--git-rocke-prefix",
        default=DEFAULT_GIT_ROCKE_PREFIX,
        help="path prefix of the rocke root inside --verify-against-git "
        f"(default: {DEFAULT_GIT_ROCKE_PREFIX})",
    )
    args = p.parse_args(argv)
    if args.combine:
        return combine(
            [Path(d).expanduser() for d in args.combine],
            accept_frozen_provenance=args.accept_frozen_provenance,
            verify_against_git=(
                Path(args.verify_against_git).expanduser()
                if args.verify_against_git
                else None
            ),
            git_rocke_prefix=args.git_rocke_prefix,
        )
    if args.accept_frozen_provenance or args.verify_against_git:
        p.error("--accept-frozen-provenance and --verify-against-git require --combine")
    if args.frozen_snapshot_digest and not args.frozen_source_head:
        p.error("--frozen-snapshot-digest requires --frozen-source-head")
    if args.tolerance == "attention" and (
        args.atol is not None or args.rtol is not None
    ):
        p.error("--atol/--rtol apply only with --tolerance allclose")
    args.atol = 1e-2 if args.atol is None else args.atol
    args.rtol = 1e-2 if args.rtol is None else args.rtol
    if args.rounds < 3 or args.repeat <= 0 or args.warmup < 0:
        p.error("require rounds >= 3, repeat > 0 and warmup >= 0")

    rocke = b7.locate_rocke(args.rocke_root)
    git_state = b7._capture_git_checkout(rocke, allow_dirty=args.allow_dirty)
    if args.frozen_source_head:
        sha = args.frozen_source_head.lower()
        if len(sha) != 40 or any(c not in "0123456789abcdef" for c in sha):
            p.error("--frozen-source-head must be a 40-hex commit SHA")
        if git_state["head_sha"] is not None:
            p.error("--frozen-source-head applies only to a non-Git workspace")
        git_state = {
            **git_state,
            "head_sha": sha,
            "head_sha_source": "frozen workspace; asserted by the launcher, to be "
            "checked against source_sha256",
            "snapshot_digest": args.frozen_snapshot_digest,
        }
    b7.add_module_paths(rocke)
    from rocke.runtime.hip_module import current_device, get_device_arch

    device = current_device()
    if get_device_arch(device) != "gfx942":
        raise SystemExit("This benchmark requires a gfx942 GPU")
    extra_path = (
        Path(args.extra_arms_script).expanduser().resolve()
        if args.extra_arms_script and not args.no_aiter
        else None
    )
    extra_arms = _load_extra_arms(extra_path) if extra_path is not None else None
    aiter_info = extra_arms.provenance() if extra_arms is not None else {}
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    shapes = args.shape or list(b7.DEFAULT_SHAPES)
    rng = random.Random(args.seed)
    rows = {"runs": [], "validation": [], "static": [], "resolved": []}
    started = datetime.now(timezone.utc).isoformat()
    with b7._hip_stream() as stream:
        for shape in shapes:
            _run_shape(args, shape, stream, out_dir, rng, extra_arms, rows)

    ratios = _summarize(rows["runs"])
    _write_csv(out_dir / "runs.csv", rows["runs"])
    _write_csv(out_dir / "validation.csv", rows["validation"])
    _write_csv(out_dir / "static_resources.csv", rows["static"])
    _write_csv(
        out_dir / "ratios.csv",
        [
            {**r, **{k: f"{r[k]:.6f}" for k in ("speedup", "paired_min", "paired_max")}}
            for r in ratios
        ],
    )
    (out_dir / "resolved_specs.json").write_text(json.dumps(rows["resolved"], indent=1))
    provenance = {
        "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "git": git_state,
        "dirty_checkout_allowed": bool(args.allow_dirty),
        "source_sha256": {
            **_source_hashes(rocke),
            **(
                {"extra_arms_script": b7._file_sha256(extra_path)}
                if extra_path is not None
                else {}
            ),
        },
        "environment": b7._environment(
            device, rocke, Path(__file__).resolve(), git_state
        ),
        "aiter": aiter_info,
        "method": {
            "arms": [
                *ROCKE_ARMS,
                *(extra_arms.ARM_NAMES if extra_arms is not None else ()),
            ],
            "warmup": args.warmup,
            "rounds": args.rounds,
            "repeat": args.repeat,
            "seed": args.seed,
            "inputs": f"N(0,1) -> bf16, x{args.input_scale} -> bf16",
            "input_scale": args.input_scale,
            "timing": "HIP events around repeat back-to-back launches, no host sync",
            "tolerance": _tolerance_provenance(args.tolerance, args.atol, args.rtol),
        },
    }
    (out_dir / "provenance.json").write_text(json.dumps(provenance, indent=1))
    print(f"\nChecks passed: {len(rows['validation'])}; results in {out_dir}")
    for r in ratios:
        print(
            f"  {r['shape']:32s} {r['candidate']} vs {r['baseline']}: "
            f"{r['speedup']:.3f}x (paired {r['paired_min']:.3f}-{r['paired_max']:.3f})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
