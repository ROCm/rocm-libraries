"""AICK-2733 compiler question (CPU): does LLVM keep the intended placement at the target tile
without spills? Prints, per kernel, the static resources, the hot-loop opcode run-length sequence
(MFMA, exp, barrier, setprio, waitcnt, LDS read, buffer load, branch, scratch) and three booleans.
Writes isa_placement.txt next to this file."""

from __future__ import annotations

import collections
import re
import subprocess
import sys
import tempfile
import warnings
from dataclasses import replace
from pathlib import Path

import common as C

HERE = Path(__file__).resolve().parent
ROCKE = HERE.parents[1] / "dnn-providers/hip-kernel-provider/rocke"
sys.path.insert(
    0, str(ROCKE / "platform/dsl_docs/optimization/utilities/tools/dsl_probes")
)
from probe_occupancy import parse_hsaco_notes  # noqa: E402
from rocke.helpers.compile import compile_kernel  # noqa: E402

KEEP = re.compile(
    r"^(v_mfma|v_exp|s_barrier|s_setprio|s_waitcnt|ds_read|buffer_load|s_cbranch|"
    r"scratch_|buffer_store)"
)


def dense_dual(offset2):
    ks = C.spec_dense(8192, "gfx950_dense_persist", {}).kernel_spec
    return replace(ks, dual_wave_groups=True, dual_wave_group_offset2=offset2)


def kernels():
    yield "2D P (iglp_opt 1)", C.spec_2d(8192, C.P_ID, C.P).build()
    yield "2D P+mode2/g4 (sched_group_barrier)", C.spec_2d(
        8192,
        C.P_ID,
        {**C.P, "softmax_interleave_mode": 2, "softmax_interleave_groups": 4},
    ).build()
    yield "dense persist", C.spec_dense(8192, "gfx950_dense_persist", {}).build()
    yield "dense persist_widedma (iglp_opt 1)", C.spec_dense(
        8192, "gfx950_dense_persist_widedma", {}
    ).build()
    from kernels.gfx950.attention_dense import build_attention_dense

    yield "dense persist DUAL offset 1", build_attention_dense(dense_dual(False))
    yield "dense persist DUAL offset 2", build_attention_dense(dense_dual(True))


def runs_of(ops):
    runs, last, n = [], None, 0
    for o in ops:
        k = re.sub(r"_(f32|bf16|b32|b64|b128|dwordx4|dword|u16|tr16).*", "", o)
        if k == last:
            n += 1
        else:
            if last:
                runs.append((last, n))
            last, n = k, 1
    if last:
        runs.append((last, n))
    return runs


def hottest_loop(lines):
    """Instructions of the innermost backward-branch loop with the most MFMAs."""
    labels = {}
    insts = []
    for ln in lines:
        m = re.match(r"^[0-9a-f]+ <(L\d+)>:", ln)
        if m:
            labels[m.group(1)] = len(insts)
            continue
        if ln.startswith("\t") and ln.strip():
            insts.append(ln.strip())
    best = []
    for i, ins in enumerate(insts):
        m = re.match(r"s_c?branch\w* (L\d+)\b", ins)
        if m and m.group(1) in labels:
            tgt = labels[m.group(1)]
            if tgt < i:
                body = insts[tgt : i + 1]
                # The KV loop: the shortest backward-branch body with at least 16 MFMAs
                # (the persistent outer loop also branches back and contains it).
                if sum(x.startswith("v_mfma") for x in body) >= 16 and (
                    not best or len(body) < len(best)
                ):
                    best = body
    return best


def main():
    out = []
    for label, kdef in kernels():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            art = compile_kernel(kdef, arch="gfx950")
        n = parse_hsaco_notes(art.hsaco)
        with tempfile.NamedTemporaryFile(suffix=".hsaco") as f:
            f.write(art.hsaco)
            f.flush()
            asm = subprocess.run(
                [
                    "/opt/rocm/llvm/bin/llvm-objdump",
                    "-d",
                    "--symbolize-operands",
                    "--mcpu=gfx950",
                    f.name,
                ],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
        loop = hottest_loop(asm.splitlines())
        ops = [x.split()[0] for x in loop if KEEP.match(x.split()[0])]
        runs = runs_of(ops)
        allops = [
            ln.strip().split()[0]
            for ln in asm.splitlines()
            if ln.startswith("\t") and ln.strip()
        ]
        mfma_runs = [c for k, c in runs if k.startswith("v_mfma")]
        sp = [i for i, (k, _) in enumerate(runs) if k == "s_setprio"]
        bracket = any(
            runs[i + 1][0].startswith("v_mfma") for i in sp if i + 1 < len(runs)
        )
        out.append(f"== {label}")
        out.append(
            f"   vgpr={n.get('vgpr_count')} agpr={n.get('agpr_count')} sgpr={n.get('sgpr_count')} "
            f"vgpr_spill={n.get('vgpr_spill_count')} sgpr_spill={n.get('sgpr_spill_count')} "
            f"lds={n.get('lds_size')} scratch={n.get('private_segment_fixed_size')}"
        )
        out.append(
            f"   hot loop: {len(loop)} instructions, totals "
            f"{dict(collections.Counter(re.sub(r'_(f32|bf16|b32|b64|b128|dwordx4|dword|u16|tr16).*', '', o) for o in ops))}"
        )
        out.append(
            f"   whole kernel: s_barrier={sum(o == 's_barrier' for o in allops)} "
            f"s_setprio={sum(o == 's_setprio' for o in allops)} "
            f"scratch_ops={sum(o.startswith('scratch_') for o in allops)}"
        )
        out.append(
            f"   setprio brackets an MFMA run: {bracket}; longest MFMA run: {max(mfma_runs or [0])}; "
            f"MFMA runs >= 8: {sum(c >= 8 for c in mfma_runs)}/{len(mfma_runs)}; "
            f"any scratch op: {any(o.startswith('scratch_') for o in allops)}"
        )
        out.append("   runs: " + " ".join(f"{k}x{c}" for k, c in runs))
        print("\n".join(out[-6:]), flush=True)
    (HERE / "isa_placement.txt").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
