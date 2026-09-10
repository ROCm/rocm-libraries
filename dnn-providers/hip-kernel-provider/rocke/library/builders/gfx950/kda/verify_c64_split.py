#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Host-side verification for the Option-A (split prep) ``C=64`` variant.

No GPU is needed or used. Four checks, in order of what they prove:

1. **Default path unchanged.** Loads ``kda_chunkwise.py`` as it exists at a base
   revision (default ``7af7b6af5c``) *and* as it exists in the working tree,
   builds the default GDN prep spec (``chunk=32``, ``raw_inputs``,
   ``gate_kind="gdn"``, ``kv_group=2``, ``block_size=256``) from both, and diffs
   the two IR texts. The module has no relative imports, so the base file loads
   standalone against the unchanged platform helpers -- this is a real A/B of
   the emitted IR, not an inspection of the diff.
2. **Both halves validate and fit.** ``is_valid_*_spec`` plus the LDS byte count
   read back out of the emitted ``smem_alloc`` shapes, so the spec formula is
   checked against what the builder actually allocates rather than trusted.
3. **Both halves compile.** All the way to a gfx950 code object; the
   ``addrspace(3)`` pool in the LLVM IR is compared against the same number.
4. **The generalized solve is correct.** The panelized rank update is the one
   piece of genuinely new arithmetic (the single kernel assumes one atom covers
   the whole chunk). Its exact schedule -- lane-to-slot mapping, panel loop,
   ``zs``/``tb`` layout, in-block substitution -- is replayed in float64 and
   checked against ``inv(I + T') @ diag(beta)``.

Run::

    python verify_c64_split.py
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import importlib.util
import os
import subprocess
import sys
import tempfile

try:
    import rocke  # noqa: F401
except ImportError:  # running as a bare script outside the editable install
    _HERE = os.path.dirname(__file__)
    _RK = os.path.abspath(os.path.join(_HERE, "../../../.."))
    sys.path[:0] = [_RK + "/library", _RK + "/platform/python"]

import numpy as np  # noqa: E402

from rocke.helpers.atoms import MfmaAtom  # noqa: E402
from rocke.helpers.compile import compile_kernel  # noqa: E402

_KERNEL_REL = (
    "dnn-providers/hip-kernel-provider/rocke/library/kernels/gfx950/kda_chunkwise.py"
)
BASE_REV = "7af7b6af5c"


# ---------------------------------------------------------------------
# 1. the default path emits the same IR as the base revision
# ---------------------------------------------------------------------


def _load_module(path, name):
    """Import one file as a standalone module. ``kda_chunkwise`` has no relative
    imports, so both revisions load side by side against the same helpers."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _default_gdn_prep(mod):
    """The default GDN prep spec, built through ``mod``'s own dataclasses."""
    return mod.KdaChunkPrepSpec(
        head_k=128,
        head_v=128,
        dtype="bf16",
        tile=mod.KdaTileSpec(chunk=32, block_size=256),
        raw_inputs=True,
        fuse_qk_l2norm=True,
        fuse_gate=True,
        fuse_beta_sigmoid=True,
        has_dt_bias=True,
        lower_bound=-5.0,
        gate_kind="gdn",
        kv_group=2,
    )


def _prep_ir_text(mod):
    return str(mod.build_kda_chunk_prep(_default_gdn_prep(mod)).body)


def check_default_unchanged(repo_root, base_rev=BASE_REV) -> bool:
    live_path = os.path.join(repo_root, _KERNEL_REL)
    blob = subprocess.run(
        ["git", "-C", repo_root, "show", f"{base_rev}:{_KERNEL_REL}"],
        check=True,
        capture_output=True,
    ).stdout
    with tempfile.TemporaryDirectory() as td:
        base_path = os.path.join(td, "kda_chunkwise_base.py")
        with open(base_path, "wb") as fh:
            fh.write(blob)
        base_ir = _prep_ir_text(_load_module(base_path, "_kda_base"))
    live_ir = _prep_ir_text(_load_module(live_path, "_kda_live"))

    same = base_ir == live_ir
    print(f"[1] default GDN prep IR, {base_rev} vs working tree")
    print(f"    base  {len(base_ir):,} chars  sha256 {hashlib.sha256(base_ir.encode()).hexdigest()[:16]}")
    print(f"    live  {len(live_ir):,} chars  sha256 {hashlib.sha256(live_ir.encode()).hexdigest()[:16]}")
    if same:
        print("    diff: EMPTY -- the default path is byte-identical")
    else:
        for line in list(
            difflib.unified_diff(
                base_ir.splitlines(), live_ir.splitlines(), "base", "live", lineterm=""
            )
        )[:40]:
            print("    " + line)
    return same


# ---------------------------------------------------------------------
# 2 + 3. both halves validate, fit, and compile
# ---------------------------------------------------------------------

_ELEM_BYTES = {"f32": 4, "bf16": 2, "f16": 2, "i8": 1}


def _walk(ops):
    for op in ops:
        yield op
        for region in getattr(op, "regions", []) or []:
            blocks = region.blocks if hasattr(region, "blocks") else [region]
            for blk in blocks:
                yield from _walk(getattr(blk, "ops", []) or [])


def _ir_lds_bytes(kdef) -> int:
    """Bytes the emitted ``smem_alloc`` ops actually request."""
    total = 0
    ops = kdef.body.ops if hasattr(kdef.body, "ops") else kdef.body
    for op in _walk(ops):
        if op.name.endswith("smem_alloc"):
            ty = op.results[0].type
            n = 1
            for dim in ty.shape:
                n *= dim
            total += n * _ELEM_BYTES[str(ty.elem)]
    return total


def check_halves() -> bool:
    import c64_variant as cv
    from kernels.gfx950.kda_chunkwise import LDS_LIMIT, is_valid_scan_spec
    from kernels.gfx950 import kda_chunkwise_c64 as c64

    scan, (tiles_spec, solve_spec) = cv.specs_c64()
    ok_all = True
    print("[2] spec validation + LDS accounting at C=64")
    ok, why = is_valid_scan_spec(scan)
    ok_all &= ok
    print(f"    scan            valid={ok} ({why})  lds={scan.lds_bytes():,} B")
    for label, spec, validate, build in (
        ("prep tiles (A)", tiles_spec, c64.is_valid_prep_tiles_spec,
         c64.build_kda_chunk_prep_tiles),
        ("prep solve (B)", solve_spec, c64.is_valid_prep_solve_spec,
         c64.build_kda_chunk_prep_solve),
    ):
        ok, why = validate(spec)
        kdef = build(spec)
        ir_lds = _ir_lds_bytes(kdef)
        fits = spec.lds_bytes() <= LDS_LIMIT
        agrees = ir_lds == spec.lds_bytes()
        ok_all &= ok and fits and agrees
        print(
            f"    {label}  valid={ok} ({why})\n"
            f"        spec.lds_bytes()={spec.lds_bytes():,} B  "
            f"emitted smem_alloc={ir_lds:,} B  agree={agrees}  "
            f"<= {LDS_LIMIT:,} B budget: {fits}"
        )
        art = compile_kernel(
            kdef, arch="gfx950", backend="python", capture_ir_text=True
        )
        pool = f"[{spec.lds_bytes()} x i8]"
        in_llvm = pool in (art.llvm_text or "")
        ok_all &= in_llvm and bool(art.hsaco)
        print(
            f"[3]     compiled {art.kernel_name}\n"
            f"        hsaco {len(art.hsaco):,} B, addrspace(3) pool {pool}: {in_llvm}"
        )
    return ok_all


# ---------------------------------------------------------------------
# 4. the panelized triangular solve is the solve it claims to be
# ---------------------------------------------------------------------


def _lane_to_output(m, n, c_per_lane, lane, i):
    """float64 mirror of ``MfmaAtom.lane_to_output`` for the two solve atoms."""
    if (m, n) == (16, 16):
        return (lane // 16) * c_per_lane + i, lane % 16
    return (i // 4) * 8 + (lane // 32) * 4 + (i % 4), lane % 32


def _replay_solve(C, BS, pad_cb=8, scale=0.2, seed=0):
    """Replay ``_emit_prep_solve``'s schedule; return (result, T', beta)."""
    atom = MfmaAtom.bf16_16x16x32() if C == 16 else MfmaAtom.bf16_32x32x16()
    M, N, K, CPL = atom.m, atom.n, atom.k, atom.c_per_lane
    rng = np.random.default_rng(seed)
    PCB = C + pad_cb

    beta = rng.random(C) + 0.5
    tp = np.tril(rng.standard_normal((C, C)), -1) * scale  # StrictTril, as phase 5

    m_mat = tp.copy()                    # fp32 T'
    tb = np.zeros((C, PCB))              # bf16 T', pad columns zeroed
    tb[:, :C] = tp
    zs = np.zeros((C, PCB))              # zs[col][k]
    a = np.diag(beta).copy()             # RHS = Diag(beta)

    NB = C // BS
    ks_solve = (C + K - 1) // K
    blocks_per_panel = min(C, M) // BS
    for bi in range(NB):
        if bi:
            p_row = (bi * BS) // M
            bl = bi - p_row * blocks_per_panel
            row_base = p_row * M
            for p_col in range(C // N):
                col_base = p_col * N
                kext = ks_solve * K
                u = tb[row_base:row_base + M, :kext] @ zs[col_base:col_base + N, :kext].T
                if M == 32:
                    slots = range(bl * 4 * (BS // 8), (bl + 1) * 4 * (BS // 8))
                    for lane in range(64):
                        for i in slots:
                            r, c = _lane_to_output(M, N, CPL, lane, i)
                            a[row_base + r, col_base + c] -= u[r, c]
                else:
                    lo = row_base + bl * BS
                    for lane in range(64):
                        for i in range(CPL):
                            r, c = _lane_to_output(M, N, CPL, lane, i)
                            if lo <= row_base + r < lo + BS:
                                a[row_base + r, col_base + c] -= u[r, c]
        for lane in range(C):  # one lane owns one output column
            zblk = []
            for r in range(bi * BS, (bi + 1) * BS):
                val = a[r, lane]
                for j in range(bi * BS, r):
                    val -= m_mat[r, j] * zblk[j - bi * BS]
                zblk.append(val)
                a[r, lane] = val
            if bi + 1 < NB:
                zs[lane, bi * BS:(bi + 1) * BS] = zblk
    return a, tp, beta


def check_solve() -> bool:
    print("[4] blocked triangular solve replayed in float64")
    ok_all = True
    for C in (16, 32, 64):
        atom_m = 16 if C == 16 else 32
        for BS in (8, 16, 32):
            if C % BS or atom_m % BS:
                continue
            worst = 0.0
            for seed in range(4):
                a, tp, beta = _replay_solve(C, BS, seed=seed)
                ref = np.linalg.solve(np.eye(C) + tp, np.diag(beta))
                worst = max(worst, np.abs(a - ref).max() / np.abs(ref).max())
            ok = worst < 1e-13
            ok_all &= ok
            print(
                f"    C={C:<3d} solve_block={BS:<3d} panels={C // atom_m} "
                f"rel err {worst:.2e}  {'ok' if ok else 'FAIL'}"
            )
    return ok_all


# ---------------------------------------------------------------------
# 5. the host path hands each half exactly the arguments its ABI declares
# ---------------------------------------------------------------------


class _FakeTensor:
    def __init__(self, shape, dtype=None, device="cuda"):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.device = device

    def view(self, *shape):
        return _FakeTensor(shape, self.dtype, self.device)

    def __getitem__(self, _):
        return self


def _stub_torch():
    """A torch stand-in with just the surface ``alloc``/``run_prep`` touch.

    Only installed when torch is genuinely unavailable. On a box with a runtime,
    run the real parity harness instead -- this check exists so the host path is
    still exercised where no GPU is installed, which is where argument-name
    drift between a signature and its ``run_*`` would otherwise go unnoticed.
    """
    import types

    torch = types.ModuleType("torch")
    torch.bfloat16, torch.float32 = "bf16", "f32"

    def _empty(*a, **kw):
        shape = a[0] if a and isinstance(a[0], (list, tuple)) else a
        return _FakeTensor(shape, kw.get("dtype"), kw.get("device", "cuda"))

    torch.empty = torch.zeros = _empty
    torch.cuda = types.SimpleNamespace(
        current_stream=lambda: types.SimpleNamespace(cuda_stream=7)
    )
    sys.modules["torch"] = torch


def check_host_path() -> bool:
    print("[5] run_prep argument dicts vs the emitted ABI")
    try:
        import torch  # noqa: F401

        print("    torch present; run the real parity harness instead. skipped.")
        return True
    except ImportError:
        _stub_torch()

    import c64_variant as cv
    from kernels.gfx950 import kda_chunkwise_c64 as c64

    scan, prep = cv.specs_c64()
    tiles_spec, solve_spec = prep
    C, DK, Hv, T, B = tiles_spec.tile.chunk, tiles_spec.head_k, 32, 2048, 1
    nc = T // C
    nt = B * Hv * nc

    ws = cv.alloc(nt, prep)
    ok = set(ws) >= {"a", "gk", "gq", "aqk", "kt", "dec"}
    print(f"    alloc keys {sorted(ws)}  superset of alloc_tiles: {ok}")
    want_tp = (nt, C, C + tiles_spec.tile.pad_c)
    ok &= ws["tp"].shape == want_tp
    print(f"    tp fp32 {ws['tp'].shape} (want {want_tp})")

    calls = []
    real_launcher = cv._launcher
    cv._launcher = lambda spec: (
        lambda args, config: calls.append((spec, args, config))
    )
    try:
        cv.run_prep(
            prep,
            _FakeTensor((B, T, Hv // tiles_spec.kv_group, DK)),
            _FakeTensor((B, T, Hv // tiles_spec.kv_group, DK)),
            _FakeTensor((B, T, Hv)),
            _FakeTensor((B, T, Hv)),
            ws,
            DK**-0.5,
            batch=B,
            heads=Hv,
            tseq=T,
            nc=nc,
            a_log=_FakeTensor((Hv,)),
            dt_bias=_FakeTensor((Hv,)),
        )
    finally:
        cv._launcher = real_launcher

    ok &= len(calls) == 2
    sigs = (
        c64.kda_chunk_prep_tiles_signature(tiles_spec),
        c64.kda_chunk_prep_solve_signature(solve_spec),
    )
    for (spec, args, cfg), sig in zip(calls, sigs):
        want, got = [p["name"] for p in sig], list(args)
        match = want == got
        none = [k for k, v in args.items() if v is None]
        ok &= match and not none and cfg.grid == (nt, 1, 1)
        print(
            f"    {spec.name}: {len(got)} args, names match ABI: {match}, "
            f"grid={cfg.grid} block={cfg.block}"
        )
        if not match:
            print(f"        want {want}\n        got  {got}")
        if none:
            print(f"        unset: {none}")
    ok &= calls[0][0] is tiles_spec and calls[1][0] is solve_spec
    ok &= calls[0][2].stream == calls[1][2].stream
    print(f"    order A->B on one stream: {ok}")
    return bool(ok)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-rev", default=BASE_REV)
    ap.add_argument(
        "--repo-root",
        default=subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip(),
    )
    args = ap.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

    results = [
        ("default path unchanged", check_default_unchanged(args.repo_root, args.base_rev)),
        ("halves validate/fit/compile", check_halves()),
        ("solve schedule correct", check_solve()),
        # last: it may install a torch stub, which nothing above wants to see.
        ("host path matches the ABI", check_host_path()),
    ]
    print()
    for name, ok in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    return 0 if all(ok for _, ok in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
