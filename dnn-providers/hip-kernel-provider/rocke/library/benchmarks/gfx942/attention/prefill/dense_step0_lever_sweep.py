#!/usr/bin/env python3
"""Step-0 lever sweep for gfx942 BF16 D128 causal dense prefill (the "Step-0 Lever
Sweep" section of ``gfx942_dense_qk_lookahead_case_study.md``), and the same-run
comparison of its winners with ``qk_lookahead``.

One subcommand per step of the sweep, run from ``rocke/library`` with the rocke
packages installed:

``prep OUT --jobs 20 <attention_combo_sweep walk flags>``
    CPU only. For every configuration ``attention_combo_sweep`` walks with the same
    flags: the tool's own host validation and the gfx942 dense runner's exact
    compile, the code object stored as ``OUT/hsaco/<spec_hash>.hsaco``, one row per
    configuration in ``OUT/manifest.jsonl``.
``staged OUT --batch B --heads 32 --kv-heads H --seqlen S [--jobs 20] [--t ...]``
    Stage 1 for ``gfx942_dense_persist_aot``: exhaustive block coordinate descent
    inside each T value (``block_m`` x ``block_n`` x ``waves_per_eu``). Per T value:
    state = default; repeat passes [L, S1, SWE], each block searched over all its
    combinations with the other blocks at the current best, until a full pass
    changes nothing (``--max-passes``). No combination is pruned; a configuration
    already timed under the same T value (same ``spec_hash``) reuses its result.
    Each configuration is pinned through dispatch (``spec_id`` + ``tuning_knobs``; a
    refused pin is recorded), prepped on ``--jobs`` CPU workers, then in this
    process: its code object put in the runner's launcher cache, bound through
    dispatch, checked against one FP32 reference for the shape
    (``max|err| <= 0.03``) and timed with ``time_launches``
    (``--benchmark-iterations`` batches of ``--warmup`` + ``--iters``, first dropped,
    median of the rest). Writes ``staged_<tag>.jsonl`` and
    ``staged_<tag>_summary.jsonl``, tag = ``b<B>_hq<Hq>_hkv<H>_s<S>``.
``ok OUT --batch B --heads 32 --kv-heads H --seqlen S``
    Writes ``staged_<tag>_ok.jsonl``: the stage-1 rows that ran, passed and were
    fully timed (status ok, not reused, not cut), the rows stage 2 picks from.
``stage2 OUT.json S1.jsonl [S1.jsonl ...] [--top-k 8 --rounds 30 --runs 3]``
    Re-times the ``--top-k`` fastest distinct stage-1 configurations against the
    ``gfx942_dense`` default (pinned, no knobs), interleaved. Each pinned arm is
    rebuilt from its row and its ``spec_hash`` must equal the row's; every arm is
    checked against one FP32 reference before timing.
``table OUT.json DIR B,S,Hkv [B,S,Hkv ...]``
    Per shape, the stage-2 winner against the ``gfx942_dense`` default (same
    interleaved run), read from ``DIR/s2_<tag>.json`` and ``DIR/staged_<tag>_ok.jsonl``.
``update OLD.json NEW.json DIR B,S,Hkv [B,S,Hkv ...]``
    The same rows, replacing the listed shapes in an existing table.
``compare S0_TABLE.json OUT.json [B,S,Hkv ...]``
    Per shape: the ``gfx942_dense`` default, the Step-0 winner
    (``gfx942_dense_persist_aot`` + the table's winner knobs; its kernel name must
    match) and ``qk_lookahead``, interleaved in one run. Needs a tree with
    ``qk_lookahead``.

Timing (stage 2 and compare): one sample = ``time_launches(warmup=15, iters=50)``;
a run = ``--rounds`` rounds, one sample per arm per round, the order reversed every
round, the base order forward / reversed / rotated by half from run to run; per
arm, the median of a run; reported = the median of the run medians. Ratios are per
run, median(baseline) / median(candidate). ``--direct`` (``staged``, ``stage2``;
always on in ``compare``) times the dense runner's own launcher with its
arguments packed once, instead of dispatch's binding, which re-validates and
re-packs in Python on every launch.

Knob blocks:
  T   (outer loop) block_m {256, 128, 512} x block_n {64, 32, 128} x waves_per_eu
      {1, 2, 3}
  L   lds_num_buffers x lds_row_pad x v_reg_prefetch x use_cfvst (+ use_v_swizzle,
      v_row_pad): 308
  S1  iglp / iglp_mode x pv_sched_fence_mask: 42
  SWE pv_priority x pv_loop_order x use_exp2_fast x persist_decode x
      causal_diag_split x o_store_width, searched jointly: 384
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import sys
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

SPEC_ID = "gfx942_dense_persist_aot"
FENCES = [
    None,
    0,
    0x1,
    0x2,
    0x4,
    0x8,
    0x10,
    0x20,
    0x40,
    0x80,
    0x100,
    0x108,
    0x200,
    0x400,
]
QK = {
    "qk_lookahead": True,
    "block_m": 256,
    "lds_num_buffers": 2,
    "v_reg_prefetch": True,
    "causal_diag_split": True,
    "lds_row_pad": 0,
    "persist_decode": "xcd_local",
}


# ------------------------------------------------------------------- direct launch


def direct_call(result, tensors, stream, arch: str = "gfx942") -> Callable[[], None]:
    """Direct launch of a gfx942 dense kernel for timing: the dense runner's own
    KernelLauncher (from its launcher cache, filled by a first launch through
    dispatch's binding) with the runner's argument packing done once, the way the
    case-study harness launches. dispatch's binding.launch() re-validates and
    re-packs in Python on every call, which puts a host floor under short
    kernels."""
    import kernels.gfx942.attention_dense as kd
    from kernels.common.attention_dense_spec import attention_dense_cache_key
    from rocke.runtime import LaunchConfig

    ks = result.spec.kernel_spec
    if ks.use_sinks or ks.paged or ks.emit_lse or ks.kv_segments > 1:
        raise ValueError(
            f"direct_call supports plain dense specs only: {ks.kernel_name()}"
        )
    launcher = kd._DENSE_LAUNCHER_CACHE[attention_dense_cache_key(ks, arch=arch)]
    vals = {
        "q_ptr": tensors["q"],
        "k_ptr": tensors["k"],
        "v_ptr": tensors["v"],
        "o_ptr": tensors["out"],
        "scale": 1.0 / math.sqrt(int(ks.head_size)),
    }
    vals.update(kd.attention_dense_runtime_args(ks))
    cfg = LaunchConfig(
        grid=kd.attention_dense_grid(ks),
        block=kd.attention_dense_block(ks),
        stream=int(stream),
    )
    return lambda: launcher(vals, config=cfg)


# ---------------------------------------------------------------------------- prep


def walk_args(ap: argparse.ArgumentParser) -> argparse.ArgumentParser:
    ap.add_argument("out")
    ap.add_argument("--jobs", type=int, default=20)
    ap.add_argument("--arch", default="gfx942")
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--heads", type=int, default=32)
    ap.add_argument("--kv-heads", type=int, default=8)
    ap.add_argument("--head-dim", type=int, nargs="+", default=[128])
    ap.add_argument("--seqlen-q", type=int, nargs="+", default=[1024])
    ap.add_argument("--seqlen-k", type=int, nargs="+", default=[1024])
    ap.add_argument("--kv-block-size", type=int, default=16)
    ap.add_argument("--sliding-window", type=int, default=0)
    ap.add_argument("--num-cus", type=int, default=0)
    ap.add_argument("--causal", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--candidate-prefix", default="")
    ap.add_argument("--tuning-id-prefix", default="")
    ap.add_argument(
        "--sweep-level", choices=("production", "full"), default="production"
    )
    ap.add_argument("--tuning-sample", type=int, default=256)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    return ap


def _store_hsaco(hsaco_dir: str, spec_hash: str, data: bytes) -> str:
    path = Path(hsaco_dir) / f"{spec_hash}.hsaco"
    tmp = Path(f"{path}.tmp")
    tmp.write_bytes(data)
    tmp.replace(path)
    return path.name


def _prep(payload: tuple) -> dict:
    """The tool's own host validation, validate_config(result): capability probe,
    build, verify, lower, and the IR digest it dedupes on; then the exact compile the
    gfx942 dense runner does on a launcher-cache miss
    (compile_kernel(build_attention_dense(spec, arch), arch, backend="python",
    capture_ir_text=False)), the code object saved as <spec_hash>.hsaco."""
    index, req, candidate_name, spec, hsaco_dir = payload
    from benchmarks.common.attention_combo_sweep import validate_config
    from dispatch.attention import (
        ATTENTION_EXECUTION_REGISTRY,
        attention_dispatch_result,
    )
    from rocke.dispatch.core import spec_identity

    t0 = time.perf_counter()
    candidate = ATTENTION_EXECUTION_REGISTRY.get(candidate_name)
    result = attention_dispatch_result(req, candidate, spec)
    kernel_spec = getattr(spec, "kernel_spec", spec)
    row = {
        "index": index,
        "candidate": candidate_name,
        "tuning_id": getattr(spec, "tuning_id", ""),
        "spec_hash": spec_identity(spec),
        "kernel_name": None,
        "reason": None,
        "ir_digest": None,
        "hsaco": None,
    }
    v = validate_config(result)
    row["reason"], row["ir_digest"] = v.reason, v.ir_digest
    if v.reason is None:
        try:
            from kernels.gfx942.attention_dense import build_attention_dense
            from rocke.helpers.compile import compile_kernel

            art = compile_kernel(
                build_attention_dense(kernel_spec, arch=str(req.arch)),
                arch=str(req.arch),
                backend="python",
                capture_ir_text=False,
            )
            if art.kernel_name != kernel_spec.kernel_name():
                raise RuntimeError(
                    f"kernel name {art.kernel_name} != {kernel_spec.kernel_name()}"
                )
            row["hsaco"] = _store_hsaco(hsaco_dir, row["spec_hash"], art.hsaco)
            row["kernel_name"] = art.kernel_name
        except Exception as exc:  # noqa: BLE001 - recorded on the row
            row["compile_error"] = f"{type(exc).__name__}: {exc}"
    row["prep_s"] = time.perf_counter() - t0
    return row


def _prep_fast(payload: tuple) -> dict:
    """One build per config: the tool's capability probe, then the dense runner's own
    builder, verify_or_raise (as validate_config), the runner's exact compile_kernel
    call, and the IR digest taken from the compiled artifact's LLVM text with the
    kernel name blanked (validate_config digests the same lowering of the same
    kernel; it is used only to mark IR-identical configs as duplicates). Same row
    fields as _prep."""
    index, req, candidate_name, spec, hsaco_dir = payload
    from dispatch.attention import (
        ATTENTION_EXECUTION_REGISTRY,
        attention_dispatch_result,
    )
    from kernels.gfx942.attention_dense import build_attention_dense
    from rocke.core.verify import verify_or_raise
    from rocke.dispatch.core import opt_in_probe, spec_identity
    from rocke.helpers.compile import compile_kernel

    t0 = time.perf_counter()
    candidate = ATTENTION_EXECUTION_REGISTRY.get(candidate_name)
    result = attention_dispatch_result(req, candidate, spec)
    kernel_spec = getattr(spec, "kernel_spec", spec)
    row = {
        "index": index,
        "candidate": candidate_name,
        "tuning_id": getattr(spec, "tuning_id", ""),
        "spec_hash": spec_identity(spec),
        "kernel_name": None,
        "reason": None,
        "ir_digest": None,
        "hsaco": None,
    }
    try:
        ok, why = result.candidate.admits(
            opt_in_probe(result.request, result.candidate)
        )
        if not ok:
            row["reason"] = f"capability/support: {why}"
        else:
            kernel = build_attention_dense(kernel_spec, arch=str(req.arch))
            verify_or_raise(kernel)
            art = compile_kernel(
                kernel, arch=str(req.arch), backend="python", capture_ir_text=False
            )
            if art.kernel_name != kernel_spec.kernel_name():
                raise RuntimeError(
                    f"kernel name {art.kernel_name} != {kernel_spec.kernel_name()}"
                )
            row["ir_digest"] = hashlib.sha256(
                str(art.llvm_text).replace(str(art.kernel_name), "@kernel").encode()
            ).hexdigest()
            row["hsaco"] = _store_hsaco(hsaco_dir, row["spec_hash"], art.hsaco)
            row["kernel_name"] = art.kernel_name
    except Exception as exc:  # noqa: BLE001 - recorded on the row
        row["reason"] = f"{type(exc).__name__}: {exc}"
    row["prep_s"] = time.perf_counter() - t0
    return row


def cmd_prep(args: argparse.Namespace) -> int:
    args.use_fp8 = False
    from benchmarks.common.attention_combo_sweep import _spec_kind, iter_shard

    hsaco_dir = Path(args.out) / "hsaco"
    hsaco_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows, n = [], 0
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futs = []
        for index, req, result in iter_shard(args):
            if result is None or _spec_kind(result.spec) != "dense":
                continue
            payload = (index, req, result.candidate.name, result.spec, str(hsaco_dir))
            futs.append(pool.submit(_prep, payload))
            n += 1
        print(
            f"walked {n} configs in {time.time() - t0:.1f}s; prepping on "
            f"{args.jobs} workers",
            flush=True,
        )
        for i, f in enumerate(as_completed(futs), 1):
            rows.append(f.result())
            if i % 1000 == 0:
                print(f"  {i}/{n} prepped, {time.time() - t0:.0f}s", flush=True)
    rows.sort(key=lambda r: r["index"])
    with (Path(args.out) / "manifest.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    bad = [r for r in rows if r["reason"] or r.get("compile_error")]
    mean = sum(r["prep_s"] for r in rows) / max(len(rows), 1)
    print(
        f"PREP {len(rows) - len(bad)} ready, {len(bad)} invalid/failed of {n} in "
        f"{time.time() - t0:.1f}s wall; mean {mean:.2f}s per config on one worker",
        flush=True,
    )
    for r in bad[:5]:
        print("  ", r["tuning_id"], r["reason"] or r.get("compile_error"))
    return 0


# -------------------------------------------------------------------------- staged


def _merge(*parts: dict) -> dict:
    out = {}
    for p in parts:
        out.update({k: v for k, v in p.items() if v is not None})
    return out


def block_L() -> list[dict]:
    out = []
    for kdb, pad, vpf in itertools.product(
        (1, 2), (0, 4, 8, 12, 16, 24, 32), (False, True)
    ):
        base = {
            "lds_num_buffers": None if kdb == 1 else 2,
            "lds_row_pad": None if pad == 8 else pad,
            "v_reg_prefetch": True if vpf else None,
        }
        out.append(
            {**base, "use_cfvst": False, "use_v_swizzle": None, "v_row_pad": None}
        )
        for vswz, vrp in itertools.product((None, False), (None, 8, 16, 32, 64)):
            out.append(
                {**base, "use_cfvst": None, "use_v_swizzle": vswz, "v_row_pad": vrp}
            )
    return out  # 2*7*2*(1+2*5) = 308


def block_S1() -> list[dict]:
    out = []
    for ig, fm in itertools.product(("off", "m0", "m1"), FENCES):
        out.append(
            {
                "iglp": None if ig == "off" else True,
                "iglp_mode": 1 if ig == "m1" else None,
                "pv_sched_fence_mask": fm,
            }
        )
    return out  # 3*14 = 42


def block_SWE() -> list[dict]:
    out = []
    for prio, loop, exp2, dec, diag, osw in itertools.product(
        (0, 1, 2, 3),
        ("d_major", "k_major"),
        (None, False),
        ("bt_hkv_minor", "qb_major", "hkv_major", "hq_minor_swz"),
        (False, True),
        (4, 2, 1),
    ):
        out.append(
            {
                "pv_priority": None if prio == 0 else prio,
                "pv_loop_order": None if loop == "d_major" else loop,
                "use_exp2_fast": exp2,
                "persist_decode": None if dec == "bt_hkv_minor" else dec,
                "causal_diag_split": True if diag else None,
                "o_store_width": None if osw == 4 else osw,
            }
        )
    return out  # 4*2*2*4*2*3 = 384


BLOCKS = {"L": block_L(), "S1": block_S1(), "SWE": block_SWE()}
KEYS = {b: sorted({k for c in v for k in c}) for b, v in BLOCKS.items()}


def _shape_tag(batch: int, heads: int, kv_heads: int, seqlen: int) -> str:
    return f"b{batch}_hq{heads}_hkv{kv_heads}_s{seqlen}"


def _fp32_reference(tensors: dict, reference: Callable):
    """fp32 reference one batch element at a time (same math as _reference; its full
    B x Hq x S x S fp32 score matrix does not fit the GPU at B16 S8192)."""
    import torch

    q, k, v = tensors["_dense_q"], tensors["_dense_k"], tensors["_dense_v"]
    return torch.cat(
        [
            reference(
                q[i : i + 1], k[i : i + 1], v[i : i + 1], causal=True, sliding_window=0
            )
            for i in range(q.shape[0])
        ]
    )


def cmd_staged(args: argparse.Namespace) -> int:
    prep_fn = _prep_fast if args.one_build else _prep

    from benchmarks.common.attention_combo_sweep import (
        _dense_tensors,
        _flops,
        _reference,
        _row_skeleton,
        init_torch_first,
    )

    init_torch_first()
    import kernels.gfx942.attention_dense as kd
    import torch
    from dispatch.attention import (
        ATTENTION_EXECUTION_REGISTRY,
        AttentionRequest,
        dispatch_attention,
    )
    from kernels.common.attention_dense_spec import attention_dense_cache_key
    from rocke.dispatch.core import spec_identity
    from rocke.runtime import KernelLauncher, synchronize_and_release, time_launches

    out_dir = Path(args.out)
    hsaco_dir = out_dir / "hsaco"
    hsaco_dir.mkdir(parents=True, exist_ok=True)
    req = AttentionRequest(
        batch=args.batch,
        nhead_q=args.heads,
        nhead_k=args.kv_heads,
        seqlen_q=args.seqlen,
        seqlen_k=args.seqlen,
        hdim_q=128,
        hdim_v=128,
        arch="gfx942",
        dtype="bf16",
        mask_type=2,
        diagonal_alignment=1,
        kv_block_size=16,
        sliding_window=0,
        num_cus=0,
        use_fp8=False,
    )
    cand = next(
        c for c in ATTENTION_EXECUTION_REGISTRY.candidates() if c.spec_id == SPEC_ID
    )
    stream = torch.cuda.current_stream().cuda_stream
    tensors = _dense_tensors(req, 7)
    ref = _fp32_reference(tensors, _reference)
    torch.cuda.empty_cache()
    tag = _shape_tag(args.batch, args.heads, args.kv_heads, args.seqlen)
    sink = (out_dir / f"staged_{tag}.jsonl").open("a")
    sp = out_dir / f"staged_{tag}_summary.jsonl"
    summary = sp.open("a")
    pool = ProcessPoolExecutor(max_workers=args.jobs)
    flops = _flops(req)

    def resolve(knobs):
        pinned = replace(
            req,
            algorithm=cand.algorithm,
            spec_id=SPEC_ID,
            tuning_id="auto",
            tuning_knobs=dict(knobs),
        )
        return dispatch_attention(pinned)

    def evaluate(configs, T, blk, pas, seen, ref_us=None, cut=0.0):
        """configs: list of knob dicts (put the current state's config first, so it
        sets the cut reference). Returns list of (us or None, knobs). With cut > 0: a
        config whose first timing batch is above cut x the best full-timed time so
        far (ref_us or any config of this call) keeps that one batch (row
        cut=True)."""
        todo, out, idx = [], [], 0
        cutref = [ref_us]

        def note(us):
            if us is not None and (cutref[0] is None or us < cutref[0]):
                cutref[0] = us

        for kn in configs:
            row = None
            try:
                res = resolve(kn)
                h = spec_identity(res.spec)
            except Exception as exc:  # noqa: BLE001 - a refused pin is a row
                row = {
                    "status": "refused",
                    "reason": f"{type(exc).__name__}: {exc}"[:300],
                }
                out.append([None, kn, row, None, None])
                continue
            if h in seen:
                us = seen[h]["us"] if seen[h]["status"] == "ok" else None
                if not seen[h].get("cut"):
                    note(us)
                out.append([us, kn, dict(seen[h], reused=True), None, None])
                continue
            out.append([None, kn, None, res, h])
            todo.append(len(out) - 1)
        futs = {
            i: pool.submit(
                prep_fn,
                (
                    idx + i,
                    req,
                    out[i][3].candidate.name,
                    out[i][3].spec,
                    str(hsaco_dir),
                ),
            )
            for i in todo
        }
        for i in todo:
            m = futs[i].result()
            res, h = out[i][3], out[i][4]
            row = _row_skeleton(req, res.candidate, res.spec, -1)
            if m["reason"] or m.get("compile_error"):
                row.update(status="invalid", reason=m["reason"] or m["compile_error"])
            else:
                try:
                    ks = res.spec.kernel_spec
                    key = attention_dense_cache_key(ks, arch="gfx942")
                    if key not in kd._DENSE_LAUNCHER_CACHE:
                        kd._DENSE_LAUNCHER_CACHE[key] = KernelLauncher(
                            hsaco=(hsaco_dir / m["hsaco"]).read_bytes(),
                            kernel_name=m["kernel_name"],
                            signature=kd.attention_dense_signature(ks),
                        )
                    binding = res.bind_torch(tensors, stream=stream)

                    def call(b=binding):
                        b.launch(stream=stream)

                    tensors["out"].zero_()
                    call()
                    torch.cuda.synchronize()
                    max_abs = float(
                        (tensors["out"].reshape_as(ref).float() - ref)
                        .abs()
                        .max()
                        .item()
                    )
                    if args.direct:  # the runner's own launcher, args packed once
                        call = direct_call(res, tensors, stream)
                    vals = [
                        time_launches(
                            call, warmup=args.warmup, iters=args.iters, stream=stream
                        )
                    ]
                    is_cut = bool(
                        cut
                        and cutref[0] is not None
                        and vals[0] * 1000.0 > cut * cutref[0]
                    )
                    if not is_cut:
                        vals += [
                            time_launches(
                                call,
                                warmup=args.warmup,
                                iters=args.iters,
                                stream=stream,
                            )
                            for _ in range(max(1, args.benchmark_iterations) - 1)
                        ]
                    synchronize_and_release(stream)
                    used = vals[1:] if len(vals) > 1 else vals
                    ms = sorted(used)[len(used) // 2]
                    okv = not math.isnan(max_abs) and max_abs <= args.tolerance
                    row.update(
                        status="ok" if okv else "mismatch",
                        ms=ms,
                        us=ms * 1000.0,
                        max_abs=max_abs,
                        tflops=flops / (ms * 1e-3) / 1e12,
                        spread_pct=100.0 * (max(used) - min(used)) / max(ms, 1e-12),
                        batches_us=[v * 1000.0 for v in vals],
                        cut=is_cut,
                    )
                    if okv and not is_cut:
                        note(row["us"])
                except Exception as exc:  # noqa: BLE001 - recorded on the row
                    row.update(
                        status="error", reason=f"{type(exc).__name__}: {exc}"[:300]
                    )
            seen[h] = row
            out[i][2] = row
            out[i][0] = row["us"] if row["status"] == "ok" else None
        for _us, kn, row, _, _ in out:
            rec = {**row, "T": T, "block": blk, "pass": pas, "knobs_requested": kn}
            sink.write(json.dumps(rec) + "\n")
        sink.flush()
        return [(us, kn) for us, kn, *_ in out]

    Ts = (
        [tuple(int(x) for x in t.split(",")) for t in args.t]
        if args.t
        else [
            (bm, bn, w)
            for bm in (256, 128, 512)
            for bn in (64, 32, 128)
            for w in (1, 2, 3)
        ]
    )
    done = set()
    if args.resume and sp.exists():
        with sp.open() as f:
            done = {tuple(json.loads(line)["T"]) for line in f}
        print(f"resume: skipping {len(done)} finished T values", flush=True)
    seed_inner = {}
    if args.seed_summary:
        with open(args.seed_summary) as f:
            best = min((json.loads(line) for line in f), key=lambda s: s["best_us"])
        seed_inner = {
            k: v
            for k, v in best["knobs"].items()
            if k not in ("block_m", "block_n", "waves_per_eu")
        }
        print(
            f"warm start seed from {args.seed_summary}: {best['T']} "
            f"{best['best_us']:.1f} us {seed_inner}",
            flush=True,
        )
    t_all = time.time()
    for T in Ts:
        if T in done:
            continue
        bm, bn, w = T
        tknobs = {
            "block_m": None if bm == 256 else bm,
            "block_n": None if bn == 64 else bn,
            "waves_per_eu": w,
        }
        state = {b: {} for b in BLOCKS}
        seen, best_us, t0, npass = {}, None, time.time(), 0
        if seed_inner:
            seeds = [_merge(tknobs), _merge(tknobs, seed_inner)]
            res = [
                (us, kn)
                for us, kn in evaluate(seeds, list(T), "seed", 0, seen)
                if us is not None
            ]
            if res:
                us, kn = min(res, key=lambda x: x[0])
                state = {b: {k: kn[k] for k in KEYS[b] if k in kn} for b in BLOCKS}
                best_us = us
                seed_us = f", seed {res[1][0]:.1f}" if len(res) > 1 else ""
                print(
                    f"T={T} start: {'seed' if kn == seeds[1] else 'default'} "
                    f"{us:.1f} us (default {res[0][0]:.1f}{seed_us})",
                    flush=True,
                )
        for pas in range(1, args.max_passes + 1):
            changed = False
            for blk, combos in BLOCKS.items():
                others = _merge(tknobs, *[state[b] for b in BLOCKS if b != blk])
                cur = _merge(others, state[blk])
                cfgs = [_merge(others, c) for c in combos]
                cfgs.sort(key=lambda c: c != cur)  # current first: the cut reference
                res = evaluate(
                    cfgs, list(T), blk, pas, seen, ref_us=best_us, cut=args.cut
                )
                ok = [(us, kn) for us, kn in res if us is not None]
                if not ok:
                    print(f"T={T} pass {pas} {blk}: nothing ran", flush=True)
                    continue
                us, kn = min(ok, key=lambda x: x[0])
                new = {k: kn.get(k) for k in KEYS[blk]}
                if new != {k: state[blk].get(k) for k in KEYS[blk]}:
                    changed = True
                state[blk] = {k: v for k, v in new.items() if v is not None}
                best_us = us
                print(
                    f"T={T} pass {pas} {blk}: {len(ok)}/{len(cfgs)} ran, best "
                    f"{us:.1f} us  {state[blk]}  [{time.time() - t0:.0f}s]",
                    flush=True,
                )
            npass = pas
            if not changed:
                break
        final = _merge(tknobs, *state.values())
        summary.write(
            json.dumps(
                {
                    "T": list(T),
                    "best_us": best_us,
                    "knobs": final,
                    "passes": npass,
                    "configs_timed": sum(
                        1 for r in seen.values() if r.get("status") == "ok"
                    ),
                    "seconds": time.time() - t0,
                }
            )
            + "\n"
        )
        summary.flush()
        print(
            f"== T={T} done: {best_us} us after {npass} passes, {len(seen)} distinct "
            f"configs, {time.time() - t0:.0f}s; {final}",
            flush=True,
        )
    pool.shutdown()
    sink.close()
    summary.close()
    print(f"STAGED_DONE {time.time() - t_all:.0f}s", flush=True)
    return 0


def cmd_ok(args: argparse.Namespace) -> int:
    tag = _shape_tag(args.batch, args.heads, args.kv_heads, args.seqlen)
    out_dir = Path(args.out)
    with (out_dir / f"staged_{tag}.jsonl").open() as f:
        rows = [json.loads(line) for line in f]
    with (out_dir / f"staged_{tag}_ok.jsonl").open("w") as f:
        for r in rows:
            if r.get("status") == "ok" and not r.get("reused") and not r.get("cut"):
                f.write(json.dumps(r) + "\n")
    return 0


# -------------------------------------------------------------------------- stage 2


def cmd_stage2(args: argparse.Namespace) -> int:
    import torch
    from benchmarks.common.attention_combo_sweep import _dense_tensors, _reference
    from dispatch.attention import (
        ATTENTION_EXECUTION_REGISTRY,
        AttentionRequest,
        dispatch_attention,
    )
    from rocke.dispatch.core import spec_identity
    from rocke.runtime import synchronize_and_release, time_launches

    rows = []
    for name in args.stage1:
        with open(name) as f:
            rows += [json.loads(line) for line in f]
    ok = sorted((r for r in rows if r.get("status") == "ok"), key=lambda r: r["us"])
    shapes = {
        (
            r["batch"],
            r["num_query_heads"],
            r["num_kv_heads"],
            r["seqlen_q"],
            r["seqlen_k"],
        )
        for r in ok
    }
    if len(shapes) != 1:
        sys.exit(f"stage-1 files must hold one shape, got {shapes}")
    picks, seen = [], set()
    for r in ok:
        key = r["spec_hash"]
        if key in seen:
            continue
        seen.add(key)
        picks.append(r)
        if len(picks) == args.top_k:
            break

    B, HQ, HKV, SQ, SK = shapes.pop()
    # Same request attention_combo_sweep builds (_requests) for these flags.
    req = AttentionRequest(
        batch=B,
        nhead_q=HQ,
        nhead_k=HKV,
        seqlen_q=SQ,
        seqlen_k=SK,
        hdim_q=128,
        hdim_v=128,
        arch="gfx942",
        dtype="bf16",
        mask_type=2,
        diagonal_alignment=1,
        kv_block_size=16,
        sliding_window=0,
        num_cus=0,
        use_fp8=False,
    )
    stream = torch.cuda.current_stream().cuda_stream
    tensors = _dense_tensors(req, 7)
    ref = _fp32_reference(tensors, _reference)
    torch.cuda.empty_cache()

    # default      = what dispatch_attention selects with no pin
    # dense_default = gfx942_dense pinned with no knobs (its shipped spec)
    dense_cand = next(
        c
        for c in ATTENTION_EXECUTION_REGISTRY.candidates()
        if c.spec_id == "gfx942_dense"
    )
    # `default` is timed only if its candidate can launch through the torch harness
    # (unified_2d cannot: it declares no bind_torch); otherwise it is recorded as
    # skipped and dense_default is the base.
    dense_pin = replace(
        req,
        algorithm=dense_cand.algorithm,
        spec_id="gfx942_dense",
        tuning_id="auto",
        tuning_knobs={},
    )
    arms = {"dense_default": (dispatch_attention(dense_pin), None)}
    auto_res = dispatch_attention(req)
    skipped = {}
    try:
        auto_res.bind_torch(tensors, stream=stream)
        arms = {"default": (auto_res, None), **arms}
    except NotImplementedError as exc:
        skipped["default"] = f"{auto_res.candidate.name}: {exc}"
        print(f"default arm skipped: {skipped['default'][:120]}", flush=True)
    for i, r in enumerate(picks):
        cand = next(
            c
            for c in ATTENTION_EXECUTION_REGISTRY.candidates()
            if c.spec_id == r["spec_id"]
        )
        pinned = replace(
            req,
            algorithm=cand.algorithm,
            spec_id=r["spec_id"],
            tuning_id=r["tuning_id"],
            tuning_knobs=dict(r["knobs"]),
        )
        res = dispatch_attention(pinned)
        if spec_identity(res.spec) != r["spec_hash"]:
            sys.exit(
                f"replay mismatch for {r['tuning_id']}: {spec_identity(res.spec)} != "
                f"{r['spec_hash']}"
            )
        arms[f"s1_rank{i + 1}"] = (res, r)

    calls, info = {}, {}
    for name, (res, r) in arms.items():
        binding = res.bind_torch(tensors, stream=stream)

        def call(b=binding):
            b.launch(stream=stream)

        tensors["out"].zero_()
        call()
        torch.cuda.synchronize()
        err = float((tensors["out"].reshape_as(ref).float() - ref).abs().max().item())
        if not err <= args.tolerance:
            sys.exit(f"{name} failed the fp32 check: max|err| {err:.3e}")
        if args.direct:  # the runner's own launcher, args packed once
            call = direct_call(res, tensors, stream)
        calls[name] = call
        info[name] = {
            "spec_id": getattr(res.spec, "spec_id", None) or (r or {}).get("spec_id"),
            "tuning_id": getattr(res.spec, "tuning_id", ""),
            "knobs": (r or {}).get("knobs", getattr(res.spec, "knobs", {})),
            "spec_hash": spec_identity(res.spec),
            "stage1_us": (r or {}).get("us"),
            "max_abs": err,
        }
        print(
            f"{name:10s} {info[name]['tuning_id']} max|err| {err:.3e} stage1 "
            f"{info[name]['stage1_us']}",
            flush=True,
        )

    names = list(calls)
    run_medians = {n: [] for n in names}
    samples = {n: [] for n in names}
    for run in range(args.runs):
        base = [
            names,
            names[::-1],
            names[len(names) // 2 :] + names[: len(names) // 2],
        ][run % 3]
        per = {n: [] for n in names}
        for rnd in range(args.rounds):
            for n in base if rnd % 2 == 0 else base[::-1]:
                per[n].append(
                    time_launches(calls[n], warmup=15, iters=50, stream=stream) * 1000.0
                )
        for n in names:
            v = sorted(per[n])
            run_medians[n].append(v[len(v) // 2])
            samples[n].append(per[n])
        line = "  ".join(f"{n} {run_medians[n][-1]:.1f}" for n in names)
        print(f"run {run + 1}: {line}", flush=True)
    synchronize_and_release(stream)

    out = {}
    for n in names:
        m = sorted(run_medians[n])[len(run_medians[n]) // 2]
        out[n] = {
            **info[n],
            "run_medians_us": run_medians[n],
            "median_us": m,
            "samples_us": samples[n],
        }
    dd = out["dense_default"]["median_us"]
    for n in names:
        out[n]["vs_dense_default_pct"] = 100.0 * (dd / out[n]["median_us"] - 1.0)
    doc = {
        "shape": {
            "batch": B,
            "nhead_q": HQ,
            "nhead_k": HKV,
            "seqlen_q": SQ,
            "seqlen_k": SK,
        },
        "top_k": args.top_k,
        "rounds": args.rounds,
        "runs": args.runs,
        "skipped": skipped,
        "arms": out,
    }
    Path(args.out).write_text(json.dumps(doc, indent=1))
    print("\narm            median_us  vs dense_default  stage1_us  tuning_id")
    for n in sorted(names, key=lambda k: out[k]["median_us"]):
        a = out[n]
        s1 = f"{a['stage1_us']:.1f}" if a["stage1_us"] else ""
        print(
            f"{n:14s} {a['median_us']:9.1f}  {a['vs_dense_default_pct']:+6.1f}%"
            f"           {s1:>9}  {a['tuning_id']}"
        )
    print("STAGE2_DONE", flush=True)
    return 0


# ------------------------------------------------------------------- table / update


def _parse_shape(text: str) -> tuple[int, int, int]:
    try:
        b, s, hkv = (int(x) for x in text.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"shape must be B,S,Hkv, got {text!r}"
        ) from exc
    return b, s, hkv


def _table_row(D: str, B: int, S: int, HKV: int) -> dict | None:
    """The stage-2 winner vs the dense default (same interleaved run) for one shape,
    read from D/s2_<tag>.json and D/staged_<tag>_ok.jsonl (tag with Hq 32).
    speedup = default median / winner median; paired range = min..max over the runs
    of default_run / winner_run. Kernel names: winner from its stage-1 row; dense
    default from dispatch (gfx942_dense pinned, no knobs). None if the stage-2 file
    is missing."""
    from dispatch.attention import (
        ATTENTION_EXECUTION_REGISTRY,
        AttentionRequest,
        dispatch_attention,
    )

    tag = _shape_tag(B, 32, HKV, S)
    s2f = Path(D) / f"s2_{tag}.json"
    if not s2f.exists():
        return None
    s2 = json.loads(s2f.read_text())
    R = {}
    with (Path(D) / f"staged_{tag}_ok.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            R.setdefault(r["spec_hash"], r)
    arms = s2["arms"]
    dd = arms["dense_default"]
    _, w = min(
        ((n, a) for n, a in arms.items() if n != "dense_default"),
        key=lambda x: x[1]["median_us"],
    )
    wr = R[w["spec_hash"]]
    ratios = [d / x for d, x in zip(dd["run_medians_us"], w["run_medians_us"])]
    req = AttentionRequest(
        batch=B,
        nhead_q=32,
        nhead_k=HKV,
        seqlen_q=S,
        seqlen_k=S,
        hdim_q=128,
        hdim_v=128,
        arch="gfx942",
        dtype="bf16",
        mask_type=2,
        diagonal_alignment=1,
        kv_block_size=16,
    )
    dense = next(
        c
        for c in ATTENTION_EXECUTION_REGISTRY.candidates()
        if c.spec_id == "gfx942_dense"
    )
    base = dispatch_attention(
        replace(
            req,
            algorithm=dense.algorithm,
            spec_id="gfx942_dense",
            tuning_id="auto",
            tuning_knobs={},
        )
    ).spec.kernel_spec.kernel_name()
    return {
        "B": B,
        "S": S,
        "Hkv": HKV,
        "speedup": dd["median_us"] / w["median_us"],
        "lo": min(ratios),
        "hi": max(ratios),
        "baseline_kernel": base,
        "winner_kernel": wr["kernel_name"],
        "winner_tuning_id": w["tuning_id"],
        "winner_knobs": wr.get("knobs_requested") or wr.get("knobs"),
        "winner_max_abs": w["max_abs"],
        "default_max_abs": dd["max_abs"],
    }


def _print_row(o: dict) -> None:
    print(
        f"{o['B']} {o['S']} {o['Hkv']} {100 * (o['speedup'] - 1):+.1f}% "
        f"x{o['speedup']:.5f} [{o['lo']:.5f}-{o['hi']:.5f}] {o['baseline_kernel']} -> "
        f"{o['winner_kernel']}",
        flush=True,
    )


def cmd_table(args: argparse.Namespace) -> int:
    out = []
    for B, S, HKV in args.shapes:
        row = _table_row(args.dir, B, S, HKV)
        if row is None:
            out.append({"B": B, "S": S, "Hkv": HKV, "missing": True})
            print(B, S, HKV, "MISSING")
            continue
        out.append(row)
        _print_row(row)
    Path(args.out).write_text(json.dumps(out, indent=1))
    return 0


def cmd_update(args: argparse.Namespace) -> int:
    tab = json.loads(Path(args.old).read_text())
    for B, S, HKV in args.shapes:
        row = _table_row(args.dir, B, S, HKV)
        if row is None:
            sys.exit(f"{B},{S},{HKV}: no stage-2 result in {args.dir}")
        row["timing"] = "direct"
        tab = [o for o in tab if (o["B"], o["S"], o["Hkv"]) != (B, S, HKV)] + [row]
        _print_row(row)
    tab.sort(key=lambda o: (o["B"], o["S"], o["Hkv"]))
    Path(args.new).write_text(json.dumps(tab, indent=1))
    return 0


# ------------------------------------------------------------------------- compare


def cmd_compare(args: argparse.Namespace) -> int:
    import torch
    from benchmarks.common.attention_combo_sweep import _dense_tensors, _reference
    from dispatch.attention import (
        ATTENTION_EXECUTION_REGISTRY,
        AttentionRequest,
        dispatch_attention,
    )
    from rocke.runtime import synchronize_and_release, time_launches

    tab = {
        (o["B"], o["S"], o["Hkv"]): o for o in json.loads(Path(args.table).read_text())
    }
    only = set(args.shapes)
    C = {c.spec_id: c for c in ATTENTION_EXECUTION_REGISTRY.candidates()}
    stream = torch.cuda.current_stream().cuda_stream
    results = []
    for key, o in tab.items():
        if only and key not in only:
            continue
        B, S, HKV = key
        req = AttentionRequest(
            batch=B,
            nhead_q=32,
            nhead_k=HKV,
            seqlen_q=S,
            seqlen_k=S,
            hdim_q=128,
            hdim_v=128,
            arch="gfx942",
            dtype="bf16",
            mask_type=2,
            diagonal_alignment=1,
            kv_block_size=16,
        )
        tensors = _dense_tensors(req, 7)
        ref = _fp32_reference(tensors, _reference)
        torch.cuda.empty_cache()
        arms = {}
        for name, sid, knobs in (
            ("default", "gfx942_dense", {}),
            ("step0", "gfx942_dense_persist_aot", o["winner_knobs"]),
            ("qk_lookahead", "gfx942_dense", QK),
        ):
            res = dispatch_attention(
                replace(
                    req,
                    algorithm=C[sid].algorithm,
                    spec_id=sid,
                    tuning_id="auto",
                    tuning_knobs=dict(knobs),
                )
            )
            kname = res.spec.kernel_spec.kernel_name()
            if name == "step0" and kname != o["winner_kernel"]:
                sys.exit(
                    f"{key}: Step-0 winner resolves to {kname}, recorded "
                    f"{o['winner_kernel']}"
                )
            b = res.bind_torch(tensors, stream=stream)

            def call(bb=b):
                bb.launch(stream=stream)

            tensors["out"].zero_()
            call()
            torch.cuda.synchronize()
            err = float(
                (tensors["out"].reshape_as(ref).float() - ref).abs().max().item()
            )
            if not err <= 0.03:
                sys.exit(f"{key} {name}: fp32 check failed, max|err| {err:.3e}")
            call = direct_call(res, tensors, stream)  # the runner's launcher
            arms[name] = {"call": call, "kernel": kname, "max_abs": err}
            print(f"{key} {name:12s} {kname} max|err| {err:.2e}", flush=True)
        names = list(arms)
        runs = {n: [] for n in names}
        for run in range(3):
            base = [
                names,
                names[::-1],
                names[len(names) // 2 :] + names[: len(names) // 2],
            ][run]
            per = {n: [] for n in names}
            for rnd in range(30):
                for n in base if rnd % 2 == 0 else base[::-1]:
                    per[n].append(
                        time_launches(
                            arms[n]["call"], warmup=15, iters=50, stream=stream
                        )
                        * 1000.0
                    )
            for n in names:
                v = sorted(per[n])
                runs[n].append(v[len(v) // 2])
        synchronize_and_release(stream)

        def ratio(base, cand, runs=runs):
            r = sorted(runs[base][i] / runs[cand][i] for i in range(3))
            return {"median": r[1], "lo": r[0], "hi": r[2]}

        row = {
            "B": B,
            "S": S,
            "Hkv": HKV,
            "kernels": {n: arms[n]["kernel"] for n in names},
            "max_abs": {n: arms[n]["max_abs"] for n in names},
            "run_medians_us": runs,
            "qkla_vs_step0": ratio("step0", "qk_lookahead"),
            "qkla_vs_default": ratio("default", "qk_lookahead"),
            "step0_vs_default": ratio("default", "step0"),
        }
        results.append(row)

        def f(r):
            pct = 100 * (r["median"] - 1)
            return f"{pct:+.1f}% {r['median']:.3f}x ({r['lo']:.3f}-{r['hi']:.3f})"

        print(
            f"{key}: qkla vs step0 {f(row['qkla_vs_step0'])} | qkla vs default "
            f"{f(row['qkla_vs_default'])} | step0 vs default "
            f"{f(row['step0_vs_default'])}",
            flush=True,
        )
        Path(args.out).write_text(json.dumps(results, indent=1))
        del tensors, ref
        torch.cuda.empty_cache()
    print("COMPARE_DONE", flush=True)
    return 0


# ---------------------------------------------------------------------------- main


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    walk_args(
        sub.add_parser("prep", help="CPU-only host validation + compile")
    ).set_defaults(func=cmd_prep)

    st = sub.add_parser("staged", help="stage 1: the staged search")
    st.add_argument("out")
    st.add_argument("--batch", type=int, default=1)
    st.add_argument("--heads", type=int, default=32)
    st.add_argument("--kv-heads", type=int, default=8)
    st.add_argument("--seqlen", type=int, default=4096)
    st.add_argument("--jobs", type=int, default=20)
    st.add_argument("--max-passes", type=int, default=4)
    st.add_argument(
        "--t",
        nargs="*",
        default=None,
        help="T values as block_m,block_n,wpe (default: all 27)",
    )
    st.add_argument("--warmup", type=int, default=5)
    st.add_argument("--iters", type=int, default=20)
    st.add_argument("--benchmark-iterations", type=int, default=3)
    st.add_argument("--tolerance", type=float, default=0.03)
    st.add_argument(
        "--one-build",
        action="store_true",
        help="prep with _prep_fast (one build per config)",
    )
    st.add_argument(
        "--direct",
        action="store_true",
        help="time with the dense runner's own launcher (args packed once), not "
        "binding.launch()",
    )
    st.add_argument(
        "--resume",
        action="store_true",
        help="skip T values already in the summary file",
    )
    st.add_argument(
        "--cut",
        type=float,
        default=0.0,
        help="early cut: stop timing after batch 1 when it is above CUT x the block's "
        "best so far",
    )
    st.add_argument(
        "--seed-summary",
        default="",
        help="warm start: a staged summary file; its best config's inner knobs are "
        "tried against the default at each T and the faster one starts the descent",
    )
    st.set_defaults(func=cmd_staged)

    okp = sub.add_parser("ok", help="the stage-1 rows stage 2 picks from")
    okp.add_argument("out")
    okp.add_argument("--batch", type=int, default=1)
    okp.add_argument("--heads", type=int, default=32)
    okp.add_argument("--kv-heads", type=int, default=8)
    okp.add_argument("--seqlen", type=int, default=4096)
    okp.set_defaults(func=cmd_ok)

    s2 = sub.add_parser("stage2", help="re-time the stage-1 leaders, interleaved")
    s2.add_argument("out")
    s2.add_argument("stage1", nargs="+")
    s2.add_argument("--top-k", type=int, default=8)
    s2.add_argument("--rounds", type=int, default=30)
    s2.add_argument("--runs", type=int, default=3)
    s2.add_argument("--tolerance", type=float, default=0.03)
    s2.add_argument(
        "--direct",
        action="store_true",
        help="time with the dense runner's own launcher (args packed once), not "
        "binding.launch()",
    )
    s2.set_defaults(func=cmd_stage2)

    tb = sub.add_parser("table", help="the Step-0 results table")
    tb.add_argument("out")
    tb.add_argument("dir")
    tb.add_argument("shapes", type=_parse_shape, nargs="+", metavar="B,S,Hkv")
    tb.set_defaults(func=cmd_table)

    up = sub.add_parser("update", help="replace shapes in a Step-0 table")
    up.add_argument("old")
    up.add_argument("new")
    up.add_argument("dir")
    up.add_argument("shapes", type=_parse_shape, nargs="+", metavar="B,S,Hkv")
    up.set_defaults(func=cmd_update)

    cp = sub.add_parser("compare", help="default vs Step-0 winner vs qk_lookahead")
    cp.add_argument("table")
    cp.add_argument("out")
    cp.add_argument("shapes", type=_parse_shape, nargs="*", metavar="B,S,Hkv")
    cp.set_defaults(func=cmd_compare)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
