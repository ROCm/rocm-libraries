"""AICK-2733 spike harness: shared request, variant lists, data, reference and launchers.

Not library code. Step 0 is a raw-flag sweep in the config-sweep-probe style: every variant is
one explicit knob dict applied to a dispatch-factory spec (``tuning_spec_with_knobs`` /
``attention_tuning_spec``), built, numerically gated and timed with ``time_launches``.
"""

from __future__ import annotations

import json
import os
from dataclasses import replace

from dispatch.attention import (
    AttentionMaskType,
    AttentionRequest,
    attention_tuning_spec,
    tuning_spec_with_knobs,
)

HQ, HKV, D, BS = 128, 8, 128, 64
P_ID = "gfx950_u2d_transposed32_nw4_mw32_t2xb_llvm"
# Production knob set at the pinned point (analyze E2): the factory spec with these knobs has the
# same kernel_name() as the production pick.
P = {
    "waves_per_eu": 2,
    "use_transposed_scalar_state": True,
    "use_transposed_mask_once": True,
    "use_transposed_half_local_pv": True,
    "use_mfma32_skip_legacy_qreg": True,
    "use_transposed_mask_limit": True,
    "use_k_single_buffer": True,
    "use_softmax_mfma_interleave": True,
}
GEOM = {
    "num_warps",
    "block_m_per_warp",
    "tile_size",
    "num_seqs",
    "use_mfma_32x32",
    "use_transposed_qk_32x32",
}


def REQ(S: int, layout: str = "auto") -> AttentionRequest:
    return AttentionRequest(
        batch=1,
        nhead_q=HQ,
        nhead_k=HKV,
        seqlen_q=S,
        seqlen_k=S,
        hdim_q=D,
        hdim_v=D,
        arch="gfx950",
        dtype="bf16",
        kv_block_size=BS,
        num_cus=256,
        mask_type=AttentionMaskType.BOTTOM_RIGHT_CAUSAL,
        layout=layout,
    )


def spec_2d(S, spec_id, knobs):
    return tuning_spec_with_knobs(REQ(S), spec_id, knobs)


def spec_dense(S, spec_id, knobs, layout="dense"):
    return attention_tuning_spec(REQ(S, layout), spec_id, knobs=knobs)


def prod_2d(S):
    from dispatch.attention.common import attention_problem
    from kernels.common.attention_unified import _tiled_spec_from_problem

    return _tiled_spec_from_problem(attention_problem(REQ(S)), "gfx950")


def compiler_info() -> dict:
    info = {
        k: os.environ.get(k)
        for k in ("ROCKE_LLVM_FLAVOR", "ROCKE_BACKEND", "ROCKE_COMGR_LIB")
    }
    try:
        from rocke.runtime.comgr import loaded_compiler_info

        info["comgr"] = str(loaded_compiler_info())
    except Exception as e:  # noqa: BLE001
        info["comgr"] = f"n/a: {e!r}"
    return info


def emit(rec: dict) -> None:
    print("RESULT " + json.dumps(rec, default=str), flush=True)


def tflops(S, ms):
    return 4 * HQ * D * S * (S + 1) / 2 / (ms * 1e-3) / 1e12


# --------------------------------------------------------------------------------------------
# Variant lists. Each entry: (label, kind, spec_id, knobs, layout). kind in {"2d", "dense"}.
# --------------------------------------------------------------------------------------------
def _lab(sid, kn):
    short = sid.replace("gfx950_", "").replace("_llvm", "")
    rel = sid.startswith("gfx950_u2d_t")  # transposed32 ids are labelled relative to P
    extra = ",".join(
        f"{k}={int(v) if isinstance(v, bool) else v}"
        for k, v in sorted(kn.items())
        if not rel or k not in P or P[k] != v
    )
    drop = ",".join(f"-{k}" for k in sorted(P) if k not in kn) if rel else ""
    return f"{short}:{','.join(x for x in (extra, drop) if x) or 'P'}"


def _without(d, *keys):
    return {k: v for k, v in d.items() if k not in keys}


def s0a():
    v = [P]
    v.append(_without(P, "use_softmax_mfma_interleave"))
    v.append({**P, "softmax_interleave_mode": 0})
    v += [
        {**P, "softmax_interleave_mode": 2, "softmax_interleave_groups": g}
        for g in (1, 2, 4, 8, 16)
    ]
    v.append({**P, "use_mask_phase_split": True})
    v.append({**P, "use_qblock_reverse": True})
    v.append({**P, "use_q_direct_reg": True})
    v += [
        {**P, "use_q_direct_reg": True, "use_kq_lds_pad": True, "kq_lds_pad_halves": h}
        for h in (8, 16, 24, 32)
    ]
    v.append(_without(P, "use_k_single_buffer"))
    v.append(_without(P, "waves_per_eu"))
    v += [{**P, "waves_per_eu": w} for w in (1, 3, 4)]
    out = [("2d", P_ID, kn, "auto") for kn in v]
    for sid in (
        "gfx950_u2d_transposed32_nw2_mw32_t2xb_llvm",
        "gfx950_u2d_transposed32_nw1_mw32_t2xb_llvm",
        "gfx950_u2d_transposed32_nw4_mw32_t1xb_llvm",
        "gfx950_u2d_transposed32_nw4_mw32_t4xb_llvm",
    ):
        out.append(("2d", sid, P, "auto"))
        out.append(("2d", sid, _without(P, "use_k_single_buffer"), "auto"))
    out.append(("2d", "gfx950_u2d_narrow_nw8_mw16_t2xb_llvm", {}, "auto"))
    out.append(
        (
            "2d",
            "gfx950_u2d_narrow_nw8_mw16_t2xb_llvm",
            {"use_softmax_mfma_interleave": True},
            "auto",
        )
    )
    out.append(("2d", P_ID, d256_knobs(), "auto"))
    return out


def d256_knobs():
    """The D256 gfx950 knob constellation transplanted onto the production D128 knob set."""
    from kernels.common.attention_unified import _d256_gfx950_spec_overrides

    return {
        **P,
        **{k: v for k, v in _d256_gfx950_spec_overrides().items() if k not in GEOM},
    }


def s0b():
    il = [
        {},
        {"softmax_interleave_mode": 2, "softmax_interleave_groups": 2},
        {"softmax_interleave_mode": 2, "softmax_interleave_groups": 4},
        {"softmax_interleave_mode": 2, "softmax_interleave_groups": 8},
    ]
    qd = [
        {},
        {"use_q_direct_reg": True},
        {"use_q_direct_reg": True, "use_kq_lds_pad": True, "kq_lds_pad_halves": 16},
    ]
    out = []
    for i in il:
        for split in (False, True):
            for qrev in (False, True):
                for ksb in (False, True):
                    for q in qd:
                        kn = {**_without(P, "use_k_single_buffer"), **i, **q}
                        if split:
                            kn["use_mask_phase_split"] = True
                        if qrev:
                            kn["use_qblock_reverse"] = True
                        if ksb:
                            kn["use_k_single_buffer"] = True
                        out.append(("2d", P_ID, kn, "auto"))
    return out


def s0d():
    pe = "gfx950_dense_persist"
    v = [
        ("dense", "gfx950_dense_persist_widedma", {}, "dense"),
        ("dense", pe, {}, "dense"),
        ("dense", "gfx950_dense_grid", {}, "dense"),
        ("dense", "gfx950_dense_grid", {}, "paged"),
    ]
    v += [("dense", pe, {"pv_priority": p}, "dense") for p in (0, 2, 3)]
    v.append(("dense", pe, {"pv_sched_group_template": False}, "dense"))
    v += [("dense", pe, {"exp_per_pv_step": e}, "dense") for e in (1, 2, 4)]
    v.append(("dense", pe, {"block_m": 128}, "dense"))
    v.append(
        (
            "dense",
            pe,
            {"block_m": 128, "waves_per_eu": 4, "pv_sched_group_template": False},
            "dense",
        )
    )
    v.append(("dense", "gfx950_dense_persist_widedma", {"waves_per_eu": 1}, "dense"))
    return v


def label(kind, sid, kn, layout):
    if kind == "2d":
        return _lab(sid, kn)
    short = sid.replace("gfx950_", "")
    ex = ",".join(f"{k}={v}" for k, v in sorted(kn.items()))
    return f"{short}{'/paged' if layout == 'paged' else ''}:{ex or 'default'}"


def build_ts(S, kind, sid, kn, layout):
    if kind == "2d":
        return spec_2d(S, sid, kn)
    return spec_dense(S, sid, kn, layout)


def identity(ts, layout):
    """Field-complete launcher-cache identity. kernel_name() is NOT enough for the 2D path: it
    omits waves_per_eu and the kq LDS pad, which the launcher cache key does include."""
    return repr(ts.cache_key()) + ("/paged" if layout == "paged" else "")


def all_variants(S=8192):
    """Step-0 variants deduped by launcher-cache identity. Returns list of dicts; refusals kept."""
    rows, seen = [], set()
    for stage, lst in (("S0-a", s0a()), ("S0-b", s0b()), ("S0-d", s0d())):
        for kind, sid, kn, layout in lst:
            lab = label(kind, sid, kn, layout)
            row = {
                "stage": stage,
                "label": lab,
                "kind": kind,
                "spec_id": sid,
                "knobs": kn,
                "layout": layout,
            }
            try:
                ts = build_ts(S, kind, sid, kn, layout)
            except Exception as e:  # noqa: BLE001
                if lab in seen:
                    continue
                seen.add(lab)
                rows.append(
                    {
                        **row,
                        "status": "refused",
                        "reason": f"{type(e).__name__}: {e}"[:400],
                    }
                )
                continue
            ident = identity(ts, layout)
            if ident in seen:
                continue
            seen.add(ident)
            rows.append(
                {**row, "status": "ok", "kernel_name": ts.kernel_name(), "ident": ident}
            )
    return rows


# --------------------------------------------------------------------------------------------
# GPU side: data, fp32 reference, gate, launchers.
# --------------------------------------------------------------------------------------------
def shape_record(S):
    return {
        "num_seqs": 1,
        "q_shape": [S, HQ, D],
        "k_shape": [S // BS, BS, HKV, D],
        "block_table_shape": [1, S // BS],
        "num_query_heads": HQ,
        "num_kv_heads": HKV,
        "head_size": D,
        "block_size": BS,
        "max_seqlen_q": S,
        "max_seqlen_k": S,
        "softmax_scale": D**-0.5,
        "window_size": [-1, -1],
        "q_dtype": "torch.bfloat16",
        "k_dtype": "torch.bfloat16",
        "v_dtype": "torch.bfloat16",
        "out_dtype": "torch.bfloat16",
        "kind": "prefill",
    }


def make_data(S, seed=0):
    """Paged inputs in the stage1 make_inputs layout, plus contiguous BSHD views of the same values.
    The block table is a permutation (no duplicate pages), so paged and dense arms see equal data.
    """
    import torch

    g = torch.Generator(device="cuda").manual_seed(seed)
    nb = -(-S // BS)
    q = torch.randn(S, HQ, D, dtype=torch.bfloat16, device="cuda", generator=g)
    kc = torch.randn(nb, BS, HKV, D, dtype=torch.bfloat16, device="cuda", generator=g)
    vc = torch.randn(nb, BS, HKV, D, dtype=torch.bfloat16, device="cuda", generator=g)
    bt = torch.randperm(nb, device="cuda", generator=g).to(torch.int32).view(1, nb)
    k_bshd = kc[bt[0].long()].reshape(1, nb * BS, HKV, D)[:, :S].contiguous()
    v_bshd = vc[bt[0].long()].reshape(1, nb * BS, HKV, D)[:, :S].contiguous()
    return {
        "S": S,
        "query": q,
        "key_cache": kc,
        "value_cache": vc,
        "block_tables": bt,
        "kv_lens": torch.tensor([S], dtype=torch.int32, device="cuda"),
        "cu_seqlens_q": torch.tensor([0, S], dtype=torch.int32, device="cuda"),
        "scale": D**-0.5,
        "max_query_len": S,
        "max_kv_len": S,
        "num_blocks": nb,
        "sinks": None,
        "alibi_slopes": None,
        "q_bshd": q.view(1, S, HQ, D),
        "k_bshd": k_bshd,
        "v_bshd": v_bshd,
    }


def reference(data):
    """fp32 causal attention, [S, HQ, D]."""
    import torch

    S = data["S"]
    q, k, v = data["q_bshd"][0], data["k_bshd"][0], data["v_bshd"][0]
    ref = torch.empty(S, HQ, D, dtype=torch.float32, device="cuda")
    mask = torch.ones(S, S, dtype=torch.bool, device="cuda").triu_(1)
    grp = HQ // HKV
    for h0 in range(0, HQ, 8):
        kv = h0 // grp
        qf = q[:, h0 : h0 + 8].float().transpose(0, 1)  # [8,S,D]
        kf = k[:, kv].float()
        vf = v[:, kv].float()
        s = torch.matmul(qf, kf.T) * data["scale"]
        s.masked_fill_(mask, float("-inf"))
        p = torch.softmax(s, -1)
        ref[:, h0 : h0 + 8] = torch.matmul(p, vf).transpose(0, 1)
        del s, p
    return ref


def gate(out, ref):
    import torch

    o = out.float().reshape(ref.shape)
    fin = bool(torch.isfinite(o).all())
    diff = o - ref
    max_abs = float(diff.abs().max()) if fin else float("inf")
    rel = float(diff.norm() / ref.norm()) if fin else float("inf")
    return (fin and max_abs <= 4e-2 and rel <= 1e-2), max_abs, rel


def stream():
    import torch

    return int(torch.cuda.current_stream().cuda_stream)


def launcher(data, kind, ts, layout):
    """Return (fn, out). fn() launches once on the current torch stream."""
    import torch

    S, hs = data["S"], stream()
    if kind == "2d":
        from dispatch.attention.common import attention_problem
        from kernels import run_unified_attention_torch

        nb = data["num_blocks"]
        prob = attention_problem(REQ(S))
        if hasattr(prob, "num_kv_blocks"):
            prob = replace(prob, num_kv_blocks=nb)
        tsn = ts.with_num_kv_blocks(nb)
        out = torch.empty_like(data["query"])

        def fn():
            run_unified_attention_torch(
                problem=prob,
                q=data["query"],
                k=data["key_cache"],
                v=data["value_cache"],
                out=out,
                cu_seqlens_q=data["cu_seqlens_q"],
                seqused_k=data["kv_lens"],
                softmax_scale=data["scale"],
                block_table=data["block_tables"],
                softcap=0.0,
                backend="tiled",
                stream=hs,
                tuning_spec=tsn,
            )

        return fn, out
    if layout == "paged":
        from dispatch.attention import _executable_candidate, dispatch_attention

        req = REQ(S, "paged")
        cand = _executable_candidate(
            req, ts.spec_id if hasattr(ts, "spec_id") else "gfx950_dense_grid"
        )
        pinned = replace(req, algorithm=cand.algorithm, spec_id=cand.spec_id)
        out = torch.empty_like(data["q_bshd"])
        bound = dispatch_attention(pinned).bind_torch(
            {
                "q": data["q_bshd"],
                "k": data["key_cache"],
                "v": data["value_cache"],
                "out": out,
                "block_tables": data["block_tables"],
                "kv_lens": data["kv_lens"],
            }
        )
        return bound.launch, out
    from kernels.gfx950.attention_dense import run_attention_dense_torch

    spec = ts.kernel_spec if hasattr(ts, "kernel_spec") else ts
    out = torch.empty_like(data["q_bshd"])

    def fn():
        run_attention_dense_torch(
            spec=spec,
            q=data["q_bshd"],
            k=data["k_bshd"],
            v=data["v_bshd"],
            out=out,
            scale=data["scale"],
            stream=hs,
        )

    return fn, out


def time_ms(fn, warmup, iters):
    from rocke.runtime import time_launches

    return time_launches(fn, warmup=warmup, iters=iters, stream=stream())
