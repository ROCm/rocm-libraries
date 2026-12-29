# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""CMake flag and device-ISA verification for gfx1250 batch-prefill page tiles.

Verifies:
1. fmha_fwd_source_flags.cmake attaches -mllvm -amdgpu-expert-scheduling-mode and
   -DCK_TILE_FMHA_PAGE_TILE_EXPERT_SCHEDULING=1 to generated fmha_batch_prefill_*.cpp
   files, sets -DCK_TILE_FMHA_PAGE_TILE_COMPILER_GUARDS_WMMA_OPERANDS=1 on clang >= 24,
   omits it on clang 23, and honors explicit 0/1 overrides.
2. Uncharacterized builds (without explicit -DCK_TILE_FMHA_PAGE_TILE_COMPILER_GUARDS_WMMA_OPERANDS)
   default conservatively to software WMMA operand-WAR drains/fences (0) across both 16-bit
   (including linear fallback arms) and FP8 page-tile policies.
3. CFG-aware static ISA scan across representative BF16 (D64 & D128, M128/M64/8-wave M256,
   compiler-guarded & explicit-wait linear [P16, soft-cap, P16/P>=64 spilling D128 sink/ALiBi,
   unmasked D64 M128/M64]) and FP8 (M128, M64, linear & vectorized) page-tile kernels under both
   compiler-guarded (=1 on clang >= 24) and software-guarded (=0) modes confirms:
   - zero unguarded ds_load/ds_read overwrites of in-flight v_wmma A/B source VGPRs
     (tracking true VGPR-writing VALU va_vdst increments and propagating state across CFG
     fallthroughs and loop backedges across 10-bit v0..v1023 banks), backed by synthetic and
     stripped-ISA negative controls;
   - exec_lo = 0x3f precedes v_mov_b32 in the 6-lane PLAT-216123 LDS Write-Q flush;
   - unmasked FP8 M128 vectorized and compiler-guarded (guard=1) linear/vec BF16 D64 M128 stay
     within <= 336 VGPRs (occupancy >= 3), masked FP8 M128 (vectorized and linear) and unmasked FP8
     M128 linear stay within <= 512 VGPRs (occupancy >= 2, 0 scratch), and FP8 M64 / BF16 D64 M64
     stay within <= 256 VGPRs (occupancy >= 4).
"""

import argparse
import concurrent.futures
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


def _split_asm_operands(op_str: str):
    op_str = op_str.split(";")[0].strip()
    parts, cur, depth, in_comment, i = [], [], 0, False, 0
    while i < len(op_str):
        if op_str[i : i + 2] == "/*":
            in_comment = True
            cur.append("/*")
            i += 2
            continue
        if in_comment and op_str[i : i + 2] == "*/":
            in_comment = False
            cur.append("*/")
            i += 2
            continue
        ch = op_str[i]
        if not in_comment:
            if ch in "[({":
                depth += 1
            elif ch in "])}":
                depth -= 1
            elif ch == "," and depth == 0:
                parts.append("".join(cur).strip())
                cur = []
                i += 1
                continue
        cur.append(ch)
        i += 1
    if cur:
        parts.append("".join(cur).strip())
    return parts


def _parse_vgpr_range(tok: str, msb: int = 0):
    mc = re.search(r"/\*v(?:\[(\d+):(\d+)\]|(\d+))\*/", tok)
    if mc:
        if mc.group(1) is not None:
            return set(range(int(mc.group(1)), int(mc.group(2)) + 1))
        return {int(mc.group(3))}
    clean = re.sub(r"/\*.*?\*/", "", tok).strip()
    m = re.match(r"^v\[(\d+):(\d+)\]$", clean)
    if m:
        base = 256 * msb
        return set(range(base + int(m.group(1)), base + int(m.group(2)) + 1))
    m = re.match(r"^v(\d+)$", clean)
    if m:
        return {256 * msb + int(m.group(1))}
    return set()


_NON_VGPR_VDST_PREFIXES = (
    "v_cmp_",
    "v_cmpx_",
    "v_readfirstlane",
    "v_readlane",
    "v_nop",
    "v_s_",
    "v_pipeflush",
    "v_clrexcp",
)
_MAX_TRACKED_AGE = 16


def _increments_va_vdst(mnem: str, ops: list, dst_msb: int) -> bool:
    if not mnem.startswith("v_"):
        return False
    if mnem.startswith(_NON_VGPR_VDST_PREFIXES):
        return False
    if not ops:
        return False
    return bool(_parse_vgpr_range(ops[0], dst_msb))


def _parse_valu_dst_regs(head: str, mnem: str, ops: list, dst_msb: int) -> set:
    if mnem.startswith("v_wmma_") or not _increments_va_vdst(mnem, ops, dst_msb):
        return set()
    dst = set(_parse_vgpr_range(ops[0], dst_msb))
    if "::" in head:
        rhs = head.split("::", 1)[1].strip()
        rhs_parts = rhs.split(None, 1)
        if len(rhs_parts) == 2 and not rhs_parts[0].startswith(_NON_VGPR_VDST_PREFIXES):
            rhs_ops = _split_asm_operands(rhs_parts[1])
            if rhs_ops:
                dst |= _parse_vgpr_range(rhs_ops[0], dst_msb)
    return dst


# On GFX1250, LLVM GCNHazardRecognizer requires VALU/WMMA wait states between a v_wmma_* source
# read and a synchronous VGPR-writing VALU/VOPD overwrite (including v_writelane*): 1 wait state
# after 16x16x64 FP8 WMMAs and 4 wait states after 16x16x32 16-bit or 16x16x128 FP8 WMMAs, where
# each intervening v_wmma_* or non-zero-latency VALU instruction provides wait states. Asynchronous
# LDS/VMEM/scratch loads unconditionally require s_wait_alu depctr_va_vdst retirement.
def _wmma_valu_war_wait_states(mnem: str) -> int:
    if "_16x16x64_" in mnem:
        return 1
    return 4


def _valu_wait_states(mnem: str, ops: list) -> int:
    if not mnem.startswith("v_"):
        return 0
    if mnem.startswith(("v_s_", "v_pipeflush", "v_clrexcp")):
        return 0
    if mnem == "v_nop":
        if ops and re.match(r"^(?:0x[0-9a-fA-F]+|\d+)$", ops[0].strip()):
            return int(ops[0].strip(), 0) + 1
        return 1
    return 1


def _parse_msbs_inst(raw: str, ops_str: str, cur_msbs: tuple) -> tuple:
    m = re.search(r"msbs:\s*dst=(\d+)\s+src0=(\d+)\s+src1=(\d+)\s+src2=(\d+)", raw)
    if m:
        return tuple(int(m.group(i)) for i in range(1, 5))
    imm_m = re.match(r"^(?:0x[0-9a-fA-F]+|\d+)$", ops_str.strip())
    if imm_m:
        imm = int(ops_str.strip(), 0)
        return (
            (imm >> 6) & 0x3,
            imm & 0x3,
            (imm >> 2) & 0x3,
            (imm >> 4) & 0x3,
        )
    return cur_msbs


def _parse_s_wait_alu_va_vdst(head: str):
    """Decode the GFX12 S_WAIT_ALU va_vdst threshold, or None when va_vdst is not waited on.

    On GFX12, SIMM16 bits [15:12] encode depctr_va_vdst (0xF means no-wait; e.g. 0xfffe is
    depctr_sa_sdst(0) with va_vdst == 15, whereas 0x0fff is depctr_va_vdst(0)).
    """
    m = re.search(r"depctr_va_vdst\((\d+)\)", head)
    if m:
        lim = int(m.group(1))
        return lim if lim < 15 else None
    m_imm = re.search(r"\bs_wait_alu\s+(-?(?:0x[0-9a-fA-F]+|\d+))\b", head)
    if m_imm:
        imm = int(m_imm.group(1), 0) & 0xFFFF
        lim = (imm >> 12) & 0xF
        return lim if lim < 15 else None
    return None


def _scan_function_cfg(func_lines: list, require_zero_va_vdst: bool = False):
    blocks = []
    cur_labels = []
    cur_insts = []
    label_re = re.compile(r"^([A-Za-z0-9_.$]+):$")

    def flush_block():
        nonlocal cur_labels, cur_insts
        if cur_labels or cur_insts:
            blocks.append({"labels": cur_labels, "insts": cur_insts})
            cur_labels = []
            cur_insts = []

    for lineno, raw in func_lines:
        s = raw.strip()
        if not s or s.startswith(";"):
            continue
        head = s.split(";")[0].strip()
        if not head:
            continue
        lm = label_re.match(head)
        if lm:
            if cur_insts:
                flush_block()
            cur_labels.append(lm.group(1))
            continue
        if head.startswith("."):
            continue
        parts = head.split(None, 1)
        mnem = parts[0]
        ops_str = parts[1] if len(parts) > 1 else ""
        cur_insts.append((lineno, raw, mnem, head, ops_str))
        if mnem in ("s_branch", "s_endpgm") or mnem.startswith(
            ("s_cbranch_", "s_subvector_loop_", "s_setpc_")
        ):
            flush_block()
    flush_block()
    if not blocks:
        return 0, 0, []

    label_to_idx = {}
    for idx, blk in enumerate(blocks):
        for lb in blk["labels"]:
            label_to_idx[lb] = idx

    succs = [[] for _ in blocks]
    for idx, blk in enumerate(blocks):
        insts = blk["insts"]
        if not insts:
            if idx + 1 < len(blocks):
                succs[idx].append(idx + 1)
            continue
        _, _, last_mnem, _, last_ops = insts[-1]
        if last_mnem.startswith("s_subvector_loop_"):
            target = last_ops.split(",")[-1].strip() if last_ops else ""
        else:
            target = last_ops.split(",")[0].strip() if last_ops else ""
        if last_mnem == "s_branch":
            if target in label_to_idx:
                succs[idx].append(label_to_idx[target])
        elif last_mnem == "s_endpgm" or last_mnem.startswith("s_setpc_"):
            pass
        elif last_mnem.startswith(("s_cbranch_", "s_subvector_loop_")):
            if target in label_to_idx:
                succs[idx].append(label_to_idx[target])
            if idx + 1 < len(blocks):
                succs[idx].append(idx + 1)
        else:
            if idx + 1 < len(blocks):
                succs[idx].append(idx + 1)

    wmma_lines = {
        lineno
        for blk in blocks
        for lineno, _, mnem, _, _ in blk["insts"]
        if mnem.startswith("v_wmma_")
    }
    if not wmma_lines:
        return 0, 0, []

    # Fixed-point CFG propagation:
    # entry_states[b] maps msbs_tuple -> (inflight_map, retired_set)
    # where inflight_map maps (wmma_line, ab_frozenset, req_ws) -> (min_va_vdst_age, min_valu_slots),
    # and retired_set holds (wmma_line, ab_frozenset, req_ws) retired prior to overwriting refills.
    entry_states = [{} for _ in blocks]
    entry_states[0][(0, 0, 0, 0)] = ({}, set())
    worklist = [0]
    in_worklist = {0}

    def sim_block(b_idx: int, init_msbs: tuple, init_inf: dict, init_ret: set, record_hazards: bool):
        msbs = init_msbs
        inflight = dict(init_inf)
        retired = set(init_ret)
        blk_hazards = []
        blk_protected = set()
        for lineno, raw, mnem, head, ops_str in blocks[b_idx]["insts"]:
            if mnem == "s_set_vgpr_msb":
                msbs = _parse_msbs_inst(raw, ops_str, msbs)
                continue
            if mnem == "s_endpgm":
                inflight.clear()
                retired.clear()
                continue
            if mnem == "s_wait_alu":
                lim = _parse_s_wait_alu_va_vdst(head)
                if lim is not None:
                    still = {}
                    for k, (age, slots) in inflight.items():
                        if (lim == 0) if require_zero_va_vdst else (age >= lim):
                            retired.add(k)
                        else:
                            still[k] = (age, slots)
                    inflight = still
                continue

            ops = _split_asm_operands(ops_str) if ops_str else []
            if mnem.startswith("v_wmma_"):
                src_a = _parse_vgpr_range(ops[1], msbs[1]) if len(ops) > 1 else set()
                src_b = _parse_vgpr_range(ops[2], msbs[2]) if len(ops) > 2 else set()
                for k in list(inflight.keys()):
                    a0, s0 = inflight[k]
                    inflight[k] = (
                        min(_MAX_TRACKED_AGE, a0 + 1),
                        min(_MAX_TRACKED_AGE, s0 + 1),
                    )
                key = (lineno, frozenset(src_a | src_b), _wmma_valu_war_wait_states(mnem))
                inflight[key] = (0, 0)
                continue

            is_mem_refill = mnem.startswith(
                ("ds_load", "ds_read", "scratch_load", "buffer_load", "global_load")
            ) and not mnem.startswith(("global_load_async_to_lds", "buffer_load_lds"))
            dst = (
                (_parse_vgpr_range(ops[0], msbs[0]) if ops else set())
                if is_mem_refill
                else _parse_valu_dst_regs(head, mnem, ops, msbs[0])
            )
            if is_mem_refill or dst:
                if record_hazards and dst:
                    for (w_line, ab_regs, req_ws), (age, slots) in inflight.items():
                        overlap = dst & ab_regs
                        # Asynchronous LDS/VMEM/scratch loads require s_wait_alu va_vdst
                        # retirement; synchronous VGPR-writing VALU ops require either
                        # s_wait_alu or >= req_ws VALU/WMMA wait states.
                        if overlap and (is_mem_refill or slots < req_ws):
                            blk_hazards.append((w_line, lineno, tuple(sorted(overlap)), age))
                    for w_line, ab_regs, _ in list(retired):
                        if dst & ab_regs:
                            blk_protected.add((w_line, lineno))
                retired = {rk for rk in retired if not (dst & rk[1])}
                if is_mem_refill:
                    continue

            ws = _valu_wait_states(mnem, ops)
            if _increments_va_vdst(mnem, ops, msbs[0]):
                for k in list(inflight.keys()):
                    a0, s0 = inflight[k]
                    inflight[k] = (
                        min(_MAX_TRACKED_AGE, a0 + 1),
                        min(_MAX_TRACKED_AGE, s0 + ws),
                    )
            elif ws > 0:
                for k in list(inflight.keys()):
                    a0, s0 = inflight[k]
                    inflight[k] = (a0, min(_MAX_TRACKED_AGE, s0 + ws))

        return msbs, inflight, retired, blk_hazards, blk_protected

    while worklist:
        b_idx = worklist.pop(0)
        in_worklist.discard(b_idx)
        for in_msbs, (in_inf, in_ret) in list(entry_states[b_idx].items()):
            out_msbs, out_inf, out_ret, _, _ = sim_block(
                b_idx, in_msbs, in_inf, in_ret, record_hazards=False
            )
            for nxt in succs[b_idx]:
                changed = False
                if out_msbs not in entry_states[nxt]:
                    entry_states[nxt][out_msbs] = (dict(out_inf), set(out_ret))
                    changed = True
                else:
                    cur_inf, cur_ret = entry_states[nxt][out_msbs]
                    for k, (age, slots) in out_inf.items():
                        if k not in cur_inf:
                            cur_inf[k] = (age, slots)
                            changed = True
                        else:
                            ca, cs = cur_inf[k]
                            na, ns = min(ca, age), min(cs, slots)
                            if (na, ns) != (ca, cs):
                                cur_inf[k] = (na, ns)
                                changed = True
                    before_ret_len = len(cur_ret)
                    cur_ret.update(out_ret)
                    if len(cur_ret) != before_ret_len:
                        changed = True
                if changed and nxt not in in_worklist:
                    worklist.append(nxt)
                    in_worklist.add(nxt)

    hazard_map = {}
    protected_pairs = set()
    for b_idx in range(len(blocks)):
        blk_has_wmma = any(
            mnem.startswith("v_wmma_") for _, _, mnem, _, _ in blocks[b_idx]["insts"]
        )
        if blk_has_wmma and not entry_states[b_idx]:
            raise AssertionError(
                f"CFG scanner failed to reach WMMA basic block {blocks[b_idx]['labels']}"
            )
        for in_msbs, (in_inf, in_ret) in entry_states[b_idx].items():
            _, _, _, bh, bp = sim_block(
                b_idx, in_msbs, in_inf, in_ret, record_hazards=True
            )
            for w_line, ds_line, ov, age in bh:
                hk = (w_line, ds_line, ov)
                if hk not in hazard_map or age < hazard_map[hk]:
                    hazard_map[hk] = age
            protected_pairs.update(bp)

    hazards = [
        (w_line, ds_line, list(ov), age)
        for (w_line, ds_line, ov), age in sorted(hazard_map.items())
    ]
    return len(wmma_lines), len(protected_pairs), hazards


def scan_wmma_operand_war_hazards(
    isa_text: str,
    require_protected_per_func: bool = False,
    require_zero_va_vdst: bool = False,
):
    """Return (wmma_count, protected_overlap_count, hazards) across CFG basic blocks & backedges.

    Tracks 10-bit gfx1250 VGPRs (via Clang inline /*v[...]*/ annotations and s_set_vgpr_msb
    state) and in-flight v_wmma_* instructions along the shared VALU/WMMA va_vdst FIFO.
    Only VALU/WMMA instructions whose destination writes VGPRs increment va_vdst (excluding
    v_cmp_*, v_cmpx_*, v_readfirstlane*, v_readlane*, v_nop, v_s_*, v_pipeflush, v_clrexcp).
    By default, an s_wait_alu with depctr_va_vdst(N) retires every in-flight v_wmma_* behind
    >= N newer VALU/WMMA va_vdst writes (N == 0 drains all). When require_zero_va_vdst=True,
    only depctr_va_vdst(0) retires an in-flight v_wmma_* (rejecting counted depctr_va_vdst(N>0)
    waits before asynchronous memory refills on out-of-order gfx1250 WMMA retirement). Any
    asynchronous LDS/VMEM/scratch refill without s_wait_alu va_vdst retirement, or any
    synchronous VGPR-writing VALU/VOPD instruction (including v_writelane*) with fewer than the
    instruction's required VALU/WMMA wait states (1 for 16x16x64 FP8 WMMAs, 4 for 16x16x32
    16-bit and 16x16x128 FP8 WMMAs), writing a VGPR still read as A or B by an unretired
    v_wmma_* is reported as a WAR hazard.
    """
    funcs = []
    cur_func = []
    for lineno, raw in enumerate(isa_text.splitlines(), 1):
        s = raw.strip()
        if s.startswith(".type") and "@function" in s and cur_func:
            funcs.append(cur_func)
            cur_func = []
        cur_func.append((lineno, raw))
        if s.startswith((".cfi_endproc", ".Lfunc_end")):
            funcs.append(cur_func)
            cur_func = []
    if cur_func:
        funcs.append(cur_func)

    total_wmmas = 0
    total_protected = 0
    all_hazards = []
    for fn in funcs:
        w, p, h = _scan_function_cfg(fn, require_zero_va_vdst=require_zero_va_vdst)
        if require_protected_per_func and w > 0 and p == 0:
            raise AssertionError("WMMA-containing kernel function had 0 protected overlaps")
        total_wmmas += w
        total_protected += p
        all_hazards.extend(h)
    return total_wmmas, total_protected, all_hazards


def _resolve_max_workers(num_jobs: int) -> int:
    """Choose a host-aware worker count capped by CPU cores and available RAM (~2 GiB/worker)."""
    cpu_cap = max(1, min(os.cpu_count() or 8, 48))
    mem_avail_bytes = None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                mem_avail_bytes = int(line.split()[1]) * 1024
                break
    except (OSError, ValueError, IndexError):
        mem_avail_bytes = None
    try:
        cg_max = Path("/sys/fs/cgroup/memory.max").read_text().strip()
        if cg_max.isdigit():
            cg_cur = int(Path("/sys/fs/cgroup/memory.current").read_text().strip())
            cg_avail = max(0, int(cg_max) - cg_cur)
            mem_avail_bytes = (
                cg_avail if mem_avail_bytes is None else min(mem_avail_bytes, cg_avail)
            )
    except (OSError, ValueError):
        pass
    mem_cap = (
        max(1, mem_avail_bytes // (2 * 1024 * 1024 * 1024))
        if mem_avail_bytes is not None
        else 18
    )
    return max(1, min(num_jobs, cpu_cap, mem_cap))


def _requires_strict_va0(fname: str) -> bool:
    return (
        "_ps16_" in fname
        or ("_logits_" in fname and "_linear_" in fname)
        or (
            "_qr_tdm_sched_" in fname
            and "_d128_" in fname
            and "_b128x128" in fname
            and "_linear_" in fname
            and ("_ps16_" in fname or "_sink_" in fname or "_alibi_" in fname)
        )
        or (
            "_qr_tdm_sched_" in fname
            and "_d64_" in fname
            and "_nmask_" in fname
            and "_linear_" in fname
            and (
                ("_b128x128" in fname and "_ps128_" not in fname)
                or "_b64x128" in fname
            )
        )
    )


class TestBatchPrefillFlagsAndIsa(unittest.TestCase):
    compiler = None
    compiler_explicit = False
    ck_root = None
    ck_build = None

    def test_wmma_war_scanner_catches_unguarded_ds_load_and_high_vgprs(self):
        bad_isa = "\n".join(
            [
                "BB0_1:",
                "  s_set_vgpr_msb 4 ; msbs: dst=0 src0=0 src1=1 src2=0",
                "  v_wmma_f32_16x16x32_bf16 v[120:127], v[16:23], v[2:9] /*v[258:265]*/, 0",
                "  v_add_f32_e32 v40, v41, v42",
                "  s_wait_alu depctr_va_vdst(2)",
                "  s_set_vgpr_msb 64 ; msbs: dst=1 src0=0 src1=0 src2=0",
                "  ds_load_b128 v[2:5] /*v[258:261]*/, v0",
            ]
        )
        wmmas, protected, hazards = scan_wmma_operand_war_hazards(bad_isa)
        self.assertEqual(wmmas, 1)
        self.assertEqual(protected, 0)
        self.assertEqual(len(hazards), 1)
        self.assertEqual(hazards[0][2], [258, 259, 260, 261])

        good_isa = bad_isa.replace("depctr_va_vdst(2)", "depctr_va_vdst(1)")
        wmmas_ok, protected_ok, hazards_ok = scan_wmma_operand_war_hazards(good_isa)
        self.assertEqual(wmmas_ok, 1)
        self.assertEqual(protected_ok, 1)
        self.assertEqual(hazards_ok, [])

    def test_wmma_war_scanner_require_zero_va_vdst_rejects_counted_refill(self):
        # Under require_zero_va_vdst=True, a counted depctr_va_vdst(N>0) that satisfies age >= N
        # must still be flagged as a WAR hazard on an overlapping ds_load refill; only
        # depctr_va_vdst(0) retires the in-flight WMMA.
        counted_va5_isa = "\n".join(
            [
                "BB0_1:",
                "  v_wmma_f32_16x16x32_bf16 v[120:127], v[16:23], v[2:9], 0",
                "  v_add_f32_e32 v40, v41, v42",
                "  v_add_f32_e32 v43, v44, v45",
                "  v_add_f32_e32 v46, v47, v48",
                "  v_add_f32_e32 v49, v50, v51",
                "  v_add_f32_e32 v52, v53, v54",
                "  s_wait_alu depctr_va_vdst(5)",
                "  ds_load_b128 v[2:5], v0",
            ]
        )
        # Non-strict mode accepts depctr_va_vdst(5) when 5 newer VALU writes exist.
        w_nonstrict, p_nonstrict, h_nonstrict = scan_wmma_operand_war_hazards(counted_va5_isa)
        self.assertEqual((w_nonstrict, p_nonstrict, h_nonstrict), (1, 1, []))

        # Strict va_vdst(0)-only mode must reject depctr_va_vdst(5) and depctr_va_vdst(1).
        w_s5, p_s5, h_s5 = scan_wmma_operand_war_hazards(
            counted_va5_isa, require_zero_va_vdst=True
        )
        self.assertEqual((w_s5, p_s5), (1, 0))
        self.assertEqual(len(h_s5), 1)
        self.assertEqual(h_s5[0][2], [2, 3, 4, 5])

        counted_va1_isa = counted_va5_isa.replace("depctr_va_vdst(5)", "depctr_va_vdst(1)")
        w_s1, p_s1, h_s1 = scan_wmma_operand_war_hazards(
            counted_va1_isa, require_zero_va_vdst=True
        )
        self.assertEqual((w_s1, p_s1), (1, 0))
        self.assertEqual(len(h_s1), 1)

        # Replacing with depctr_va_vdst(0) clears the hazard in strict mode.
        zero_isa = counted_va5_isa.replace("depctr_va_vdst(5)", "depctr_va_vdst(0)")
        w_z, p_z, h_z = scan_wmma_operand_war_hazards(zero_isa, require_zero_va_vdst=True)
        self.assertEqual((w_z, p_z, h_z), (1, 1, []))

    def test_wmma_war_scanner_ignores_non_vgpr_valu_and_tracks_cfg_backedges(self):
        # 1. v_readlane_b32, v_readfirstlane_b32, v_cmp_*, and v_nop do NOT increment hardware
        #    va_vdst, and fallthrough .LBB labels must NOT erase inflight WMMAs or msbs.
        non_vgpr_and_fallthrough = "\n".join(
            [
                ".LBB0_1:",
                "  s_set_vgpr_msb 68 ; msbs: dst=1 src0=0 src1=1 src2=0",
                "  v_wmma_f32_16x16x32_bf16 v[120:127], v[16:23], v[2:9], 0",
                "  v_readlane_b32 s4, v30, 0",
                "  v_readfirstlane_b32 s5, v31",
                "  v_cmp_lt_i32_e32 vcc_lo, v32, v33",
                "  v_nop",
                ".LBB0_2:",
                "  s_wait_alu depctr_va_vdst(1)",
                "  ds_load_b128 v[2:5], v0",
            ]
        )
        wmmas, protected, hazards = scan_wmma_operand_war_hazards(non_vgpr_and_fallthrough)
        self.assertEqual(wmmas, 1)
        self.assertEqual(protected, 0)
        self.assertEqual(len(hazards), 1)
        self.assertEqual(hazards[0][2], [258, 259, 260, 261])
        self.assertEqual(hazards[0][3], 0)

        # 2. Loop backedge from end-of-iteration PV WMMA to top-of-loop ds_load without drain.
        loop_backedge_hazard = "\n".join(
            [
                ".LBB1_0:",
                "  s_mov_b32 s0, 4",
                ".LBB1_1:",
                "  ds_load_b128 v[16:19], v0",
                "  s_wait_dscnt 0x0",
                "  v_wmma_f32_16x16x32_bf16 v[64:71], v[8:15], v[16:23], v[64:71]",
                "  s_sub_u32 s0, s0, 1",
                "  s_cbranch_scc1 .LBB1_1",
                "  s_endpgm",
            ]
        )
        w_loop, _, h_loop = scan_wmma_operand_war_hazards(loop_backedge_hazard)
        self.assertEqual(w_loop, 1)
        self.assertEqual(len(h_loop), 1)
        self.assertEqual(h_loop[0][2], [16, 17, 18, 19])

        loop_backedge_safe = loop_backedge_hazard.replace(
            "  s_sub_u32 s0, s0, 1",
            "  s_wait_alu depctr_va_vdst(0)\n  s_sub_u32 s0, s0, 1",
        )
        _, p_safe, h_safe = scan_wmma_operand_war_hazards(loop_backedge_safe)
        self.assertEqual(p_safe, 1)
        self.assertEqual(h_safe, [])

        # 3. GFX12 s_wait_alu 0xfffe (depctr_sa_sdst(0), va_vdst == 15) must NOT retire WMMAs,
        #    whereas 0x0fff (va_vdst == 0) does; and an early-exit s_endpgm must NOT sever CFG
        #    edges or msb state to post-s_endpgm cold blocks; scratch_load / v_mov reloads onto
        #    live A/B VGPRs are also caught.
        cold_block_and_0xfffe = "\n".join(
            [
                "  .type test_kern,@function",
                "test_kern:",
                "  s_set_vgpr_msb 68 ; msbs: dst=1 src0=0 src1=1 src2=0",
                "  v_wmma_f32_16x16x32_bf16 v[120:127], v[16:23], v[2:9], 0",
                "  s_cbranch_scc1 .LBB2_2",
                ".LBB2_1:",
                "  s_endpgm",
                ".LBB2_2:",
                "  s_wait_alu 0xfffe",
                "  scratch_load_b128 v[2:5], off, s[0:3]",
                "  v_mov_b32 v6, v80",
                "  s_endpgm",
                ".Lfunc_end0:",
            ]
        )
        w_cold, p_cold, h_cold = scan_wmma_operand_war_hazards(cold_block_and_0xfffe)
        self.assertEqual(w_cold, 1)
        self.assertEqual(p_cold, 0)
        self.assertEqual(len(h_cold), 2)
        self.assertEqual(h_cold[0][2], [258, 259, 260, 261])
        self.assertEqual(h_cold[1][2], [262])

        cold_block_0x0fff_safe = cold_block_and_0xfffe.replace(
            "  s_wait_alu 0xfffe", "  s_wait_alu 0x0fff"
        )
        _, p_0fff, h_0fff = scan_wmma_operand_war_hazards(cold_block_0x0fff_safe)
        self.assertEqual(p_0fff, 1)
        self.assertEqual(h_0fff, [])

        # 4. global_load_async_to_lds reads an LDS byte address from ops[0] (not a VGPR dst),
        #    non-v_mov / VOPD VALU writes with 0 VALU wait states (v_pipeflush counts 0) are
        #    caught, and v_nop N (N + 1 wait states) provides the required VALU wait states.
        async_and_valu_slots = "\n".join(
            [
                "  .type test_slots,@function",
                "test_slots:",
                "  s_set_vgpr_msb 0 ; msbs: dst=0 src0=0 src1=0 src2=0",
                "  v_wmma_f32_16x16x32_bf16 v[120:127], v[16:23], v[2:9], 0",
                "  global_load_async_to_lds_b128 v2, v[40:41], s[0:3]",
                "  v_pipeflush",
                "  v_dual_mov_b32 v40, v80 :: v_dual_mov_b32 v2, v81",
                "  s_endpgm",
                ".Lfunc_end0:",
            ]
        )
        _, _, h_slots = scan_wmma_operand_war_hazards(async_and_valu_slots)
        self.assertEqual(len(h_slots), 1)
        self.assertEqual(h_slots[0][2], [2])

        # 16x16x32 BF16 WMMA requires 4 wait states: v_nop 2 (3 wait states) is still a hazard,
        # whereas v_nop 3 (4 wait states) clears it.
        valu_nop_short = async_and_valu_slots.replace(
            "  v_pipeflush", "  v_pipeflush\n  v_nop 2"
        )
        _, _, h_nop_short = scan_wmma_operand_war_hazards(valu_nop_short)
        self.assertEqual(len(h_nop_short), 1)
        self.assertEqual(h_nop_short[0][2], [2])

        valu_nop_safe = async_and_valu_slots.replace(
            "  v_pipeflush", "  v_pipeflush\n  v_nop 3"
        )
        _, _, h_nop3 = scan_wmma_operand_war_hazards(valu_nop_safe)
        self.assertEqual(h_nop3, [])

        # 5. v_writelane_b32 writes a VGPR destination: after 16x16x32 BF16 WMMA, one intervening
        #    v_wmma_* provides only 1 of the 4 required wait states (still a hazard until 3 more
        #    wait states are added), whereas after 16x16x64 FP8 WMMA 1 wait state suffices.
        wmma_no_valu_slot_and_writelane = "\n".join(
            [
                "  .type test_writelane,@function",
                "test_writelane:",
                "  s_set_vgpr_msb 0 ; msbs: dst=0 src0=0 src1=0 src2=0",
                "  v_wmma_f32_16x16x32_bf16 v[120:127], v[16:23], v[2:9], 0",
                "  v_wmma_f32_16x16x32_bf16 v[128:135], v[24:31], v[32:39], 0",
                "  v_writelane_b32 v2, s4, s5",
                "  s_endpgm",
                ".Lfunc_end0:",
            ]
        )
        _, _, h_wl = scan_wmma_operand_war_hazards(wmma_no_valu_slot_and_writelane)
        self.assertEqual(len(h_wl), 1)
        self.assertEqual(h_wl[0][2], [2])

        wl_safe = wmma_no_valu_slot_and_writelane.replace(
            "  v_writelane_b32 v2, s4, s5", "  v_nop 2\n  v_writelane_b32 v2, s4, s5"
        )
        _, _, h_wl_safe = scan_wmma_operand_war_hazards(wl_safe)
        self.assertEqual(h_wl_safe, [])

        fp8_64_writelane = "\n".join(
            [
                "  .type test_fp8_64_wl,@function",
                "test_fp8_64_wl:",
                "  s_set_vgpr_msb 0 ; msbs: dst=0 src0=0 src1=0 src2=0",
                "  v_wmma_f32_16x16x64_fp8_fp8 v[120:127], v[16:23], v[2:9], 0",
                "  v_writelane_b32 v2, s4, s5",
                "  s_endpgm",
                ".Lfunc_end0:",
            ]
        )
        _, _, h_fp8_wl = scan_wmma_operand_war_hazards(fp8_64_writelane)
        self.assertEqual(len(h_fp8_wl), 1)
        self.assertEqual(h_fp8_wl[0][2], [2])

        fp8_64_wl_safe = fp8_64_writelane.replace(
            "  v_writelane_b32 v2, s4, s5", "  v_nop\n  v_writelane_b32 v2, s4, s5"
        )
        _, _, h_fp8_wl_safe = scan_wmma_operand_war_hazards(fp8_64_wl_safe)
        self.assertEqual(h_fp8_wl_safe, [])

    def test_header_defaults_conservatively_to_zero_without_explicit_define(self):
        hdr = (
            self.ck_root
            / "include/ck_tile/ops/fmha/detail/fmha_batch_prefill_page_tile.hpp"
        ).read_text()
        self.assertIn("#ifndef CK_TILE_FMHA_PAGE_TILE_COMPILER_GUARDS_WMMA_OPERANDS", hdr)
        self.assertIn(
            "#define CK_TILE_FMHA_PAGE_TILE_COMPILER_GUARDS_WMMA_OPERANDS 0",
            hdr,
        )
        self.assertNotIn(
            "#define CK_TILE_FMHA_PAGE_TILE_COMPILER_GUARDS_WMMA_OPERANDS 1",
            hdr,
        )
        if self.compiler and Path(self.compiler).exists():
            probe = '#include "ck_tile/ops/fmha/detail/fmha_batch_prefill_page_tile.hpp"\n'
            macro_cmd = [
                self.compiler,
                "-x",
                "hip",
                "--cuda-device-only",
                "--offload-arch=gfx1250",
                "-std=c++20",
                "-dM",
                "-E",
                "-DCK_TILE_FMHA_PAGE_TILE_EXPERT_SCHEDULING=1",
                f"-I{self.ck_build / 'include'}",
                f"-I{self.ck_root / 'include'}",
                "-",
            ]
            # Instantiate both 16-bit (linear fallback + tuned) and FP8 policies without explicit
            # -DCK_TILE_FMHA_PAGE_TILE_COMPILER_GUARDS_WMMA_OPERANDS to verify conservative
            # software WMMA WAR guards (kGuardWaits == true) activate by default.
            policy_probe = "\n".join(
                [
                    '#include "ck_tile/ops/fmha.hpp"',
                    "#ifndef PROBE_EXPECT_GUARD",
                    "#define PROBE_EXPECT_GUARD 1",
                    "#endif",
                    "template <typename Pol> struct ProbeMode { using SelectedPolicy = Pol; };",
                    "static_assert(ck_tile::kFmhaBatchPrefillPageTileGuardWaits == bool(PROBE_EXPECT_GUARD));",
                    "using TraitsLin64 = ck_tile::TileFmhaBatchPrefillTraits<",
                    "    true, true, false, false, false,",
                    "    ck_tile::BlockAttentionBiasEnum::NO_BIAS, false, false, false,",
                    "    ck_tile::BlockAttentionQuantScaleEnum::NO_SCALE, 1, false, false, 64,",
                    "    ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT,",
                    "    ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D,",
                    "    ck_tile::BlockAttentionKVCacheLoadModeEnum::BUFFER_LOAD>;",
                    "using ShapeD64M128 = ck_tile::TileFmhaShape<",
                    "    ck_tile::sequence<128, 128, 32, 64, 32, 64>,",
                    "    ck_tile::sequence<4, 1, 1>, ck_tile::sequence<16, 16, 32>,",
                    "    ck_tile::sequence<4, 1, 1>, ck_tile::sequence<16, 16, 32>, true, false>;",
                    "using ShapeD64M64 = ck_tile::TileFmhaShape<",
                    "    ck_tile::sequence<64, 128, 32, 64, 64, 64>,",
                    "    ck_tile::sequence<4, 1, 1>, ck_tile::sequence<16, 16, 32>,",
                    "    ck_tile::sequence<4, 1, 1>, ck_tile::sequence<16, 16, 32>, true, false>;",
                    "using ShapeD64M128N64 = ck_tile::TileFmhaShape<",
                    "    ck_tile::sequence<128, 64, 32, 64, 32, 64>,",
                    "    ck_tile::sequence<4, 1, 1>, ck_tile::sequence<16, 16, 32>,",
                    "    ck_tile::sequence<4, 1, 1>, ck_tile::sequence<16, 16, 32>, true, false>;",
                    "using ShapeD64M256N64 = ck_tile::TileFmhaShape<",
                    "    ck_tile::sequence<256, 64, 32, 64, 32, 64>,",
                    "    ck_tile::sequence<4, 1, 1>, ck_tile::sequence<16, 16, 32>,",
                    "    ck_tile::sequence<4, 1, 1>, ck_tile::sequence<16, 16, 32>, true, false>;",
                    "using ProbLinM128 = ck_tile::BlockFmhaBatchPrefillPipelineProblem<",
                    "    ck_tile::bf16_t, ck_tile::bf16_t, ck_tile::bf16_t,",
                    "    float, float, ck_tile::bf16_t, uint8_t, float, ck_tile::bf16_t, float, ck_tile::bf16_t,",
                    "    ShapeD64M128, true, ck_tile::ComposedAttention<0u, 1>,",
                    "    ck_tile::SimplifiedGenericAttentionMask<false>, false, 64, TraitsLin64>;",
                    "using PolLinM128 = ck_tile::FmhaBatchPrefillPageTilePolicyFor<ProbLinM128>;",
                    "static_assert(PolLinM128::kWmmaOperandGuard);",
                    "static_assert(PolLinM128::kGuardWaits);",
                    "static_assert(ck_tile::kIsFmhaTdmSchedGroupedDrain<typename PolLinM128::Schedule::LocalPlacement>);",
                    "static_assert(!PolLinM128::template PvRawFence<ProbeMode<PolLinM128>>(3));",
                    "static_assert(!PolLinM128::template PvRawFence<ProbeMode<PolLinM128>>(6));",
                    "static_assert(PolLinM128::template PvRawFence<ProbeMode<PolLinM128>>(7));",
                    "using ProbLinM64 = ck_tile::BlockFmhaBatchPrefillPipelineProblem<",
                    "    ck_tile::bf16_t, ck_tile::bf16_t, ck_tile::bf16_t,",
                    "    float, float, ck_tile::bf16_t, uint8_t, float, ck_tile::bf16_t, float, ck_tile::bf16_t,",
                    "    ShapeD64M64, true, ck_tile::ComposedAttention<0u, 1>,",
                    "    ck_tile::SimplifiedGenericAttentionMask<false>, false, 64, TraitsLin64>;",
                    "using PolLinM64 = ck_tile::FmhaBatchPrefillPageTilePolicyFor<ProbLinM64>;",
                    "static_assert(PolLinM64::kWmmaOperandGuard);",
                    "static_assert(PolLinM64::kGuardWaits);",
                    "static_assert(ck_tile::kIsFmhaTdmSchedGroupedDrain<typename PolLinM64::Schedule::LocalPlacement> == bool(PROBE_EXPECT_GUARD));",
                    "using TraitsLin128 = ck_tile::TileFmhaBatchPrefillTraits<",
                    "    true, true, false, false, false,",
                    "    ck_tile::BlockAttentionBiasEnum::NO_BIAS, false, false, false,",
                    "    ck_tile::BlockAttentionQuantScaleEnum::NO_SCALE, 1, false, false, 128,",
                    "    ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT,",
                    "    ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D,",
                    "    ck_tile::BlockAttentionKVCacheLoadModeEnum::BUFFER_LOAD>;",
                    "using ProbLinM64P128 = ck_tile::BlockFmhaBatchPrefillPipelineProblem<",
                    "    ck_tile::bf16_t, ck_tile::bf16_t, ck_tile::bf16_t,",
                    "    float, float, ck_tile::bf16_t, uint8_t, float, ck_tile::bf16_t, float, ck_tile::bf16_t,",
                    "    ShapeD64M64, true, ck_tile::ComposedAttention<0u, 1>,",
                    "    ck_tile::SimplifiedGenericAttentionMask<false>, false, 128, TraitsLin128>;",
                    "using PolLinM64P128 = ck_tile::FmhaBatchPrefillPageTilePolicyFor<ProbLinM64P128>;",
                    "static_assert(PolLinM64P128::kWmmaOperandGuard);",
                    "static_assert(PolLinM64P128::kGuardWaits);",
                    "static_assert(ck_tile::kIsFmhaTdmSchedGroupedDrain<typename PolLinM64P128::Schedule::LocalPlacement> == bool(PROBE_EXPECT_GUARD));",
                    "using TraitsVec64O4 = ck_tile::TileFmhaBatchPrefillTraits<",
                    "    true, true, false, false, false,",
                    "    ck_tile::BlockAttentionBiasEnum::NO_BIAS, false, false, false,",
                    "    ck_tile::BlockAttentionQuantScaleEnum::NO_SCALE, 4, false, false, 64,",
                    "    ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::VECTORIZED_LAYOUT,",
                    "    ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D,",
                    "    ck_tile::BlockAttentionKVCacheLoadModeEnum::BUFFER_LOAD>;",
                    "using ProbVecM128N64 = ck_tile::BlockFmhaBatchPrefillPipelineProblem<",
                    "    ck_tile::bf16_t, ck_tile::bf16_t, ck_tile::bf16_t,",
                    "    float, float, ck_tile::bf16_t, uint8_t, float, ck_tile::bf16_t, float, ck_tile::bf16_t,",
                    "    ShapeD64M128N64, true, ck_tile::ComposedAttention<0u, 1>,",
                    "    ck_tile::SimplifiedGenericAttentionMask<true>, false, 64, TraitsVec64O4>;",
                    "using PolVecM128N64 = ck_tile::FmhaBatchPrefillPageTilePolicyFor<ProbVecM128N64>;",
                    "static_assert(PolVecM128N64::template UseAsmD64M128N64Mainloop<ProbVecM128N64>());",
                    "static_assert(PolVecM128N64::kBlockPerCu == 4);",
                    "static_assert(PolVecM128N64::template GetPageTileSmemSize<ProbVecM128N64>() == 77824);",
                    "static_assert(!PolVecM128N64::template UseEarlyOutputRescale<ProbVecM128N64>());",
                    "static_assert(!PolVecM128N64::template UsePreparedQkStageBases<ProbVecM128N64>());",
                    "using TraitsVec64O2 = ck_tile::TileFmhaBatchPrefillTraits<",
                    "    true, true, false, false, false,",
                    "    ck_tile::BlockAttentionBiasEnum::NO_BIAS, false, false, false,",
                    "    ck_tile::BlockAttentionQuantScaleEnum::NO_SCALE, 2, false, false, 64,",
                    "    ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::VECTORIZED_LAYOUT,",
                    "    ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D,",
                    "    ck_tile::BlockAttentionKVCacheLoadModeEnum::BUFFER_LOAD>;",
                    "using ProbVecM256N64 = ck_tile::BlockFmhaBatchPrefillPipelineProblem<",
                    "    ck_tile::bf16_t, ck_tile::bf16_t, ck_tile::bf16_t,",
                    "    float, float, ck_tile::bf16_t, uint8_t, float, ck_tile::bf16_t, float, ck_tile::bf16_t,",
                    "    ShapeD64M256N64, true, ck_tile::ComposedAttention<0u, 1>,",
                    "    ck_tile::SimplifiedGenericAttentionMask<true>, false, 64, TraitsVec64O2>;",
                    "using PolVecM256N64 = ck_tile::FmhaBatchPrefillPageTilePolicyFor<ProbVecM256N64>;",
                    "static_assert(PolVecM256N64::kUseAsmD64M256N64Mainloop);",
                    "static_assert(PolVecM256N64::kBlockPerCu == 2);",
                    "static_assert(PolVecM256N64::template GetPageTileSmemSize<ProbVecM256N64>() == 104960);",
                    "static_assert(!PolVecM256N64::template UseM256ThreeSlot<ProbVecM256N64>());",
                    "static_assert(!PolVecM256N64::template UseEarlyOutputRescale<ProbVecM256N64>());",
                    "static_assert(!ck_tile::kIsFmhaTdmSchedGroupedDrain<typename PolVecM256N64::Schedule::LocalPlacement>);",
                    "using ProbLinM128Mask = ck_tile::BlockFmhaBatchPrefillPipelineProblem<",
                    "    ck_tile::bf16_t, ck_tile::bf16_t, ck_tile::bf16_t,",
                    "    float, float, ck_tile::bf16_t, uint8_t, float, ck_tile::bf16_t, float, ck_tile::bf16_t,",
                    "    ShapeD64M128, true, ck_tile::ComposedAttention<0u, 1>,",
                    "    ck_tile::SimplifiedGenericAttentionMask<true>, false, 64, TraitsLin64>;",
                    "using PolLinM128Mask = ck_tile::FmhaBatchPrefillPageTilePolicyFor<ProbLinM128Mask>;",
                    "static_assert(PolLinM128Mask::kWmmaOperandGuard && (PolLinM128Mask::kGuardWaits == bool(PROBE_EXPECT_GUARD)));",
                    "static_assert(PolLinM128Mask::template UsePreparedQkStageBases<ProbLinM128Mask>());",
                    "static_assert(PolLinM128Mask::template UseConstantDeltaTailMask<ProbLinM128Mask>());",
                    "using TraitsFallback = ck_tile::TileFmhaBatchPrefillTraits<",
                    "    true, true, false, false, true,",
                    "    ck_tile::BlockAttentionBiasEnum::NO_BIAS, false, false, false,",
                    "    ck_tile::BlockAttentionQuantScaleEnum::NO_SCALE, 1, false, false, 16,",
                    "    ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT,",
                    "    ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D,",
                    "    ck_tile::BlockAttentionKVCacheLoadModeEnum::BUFFER_LOAD>;",
                    "using ShapeD128 = ck_tile::TileFmhaShape<",
                    "    ck_tile::sequence<128, 128, 32, 128, 32, 128>,",
                    "    ck_tile::sequence<4, 1, 1>, ck_tile::sequence<16, 16, 32>,",
                    "    ck_tile::sequence<4, 1, 1>, ck_tile::sequence<16, 16, 32>, true, false>;",
                    "using ProbFallback = ck_tile::BlockFmhaBatchPrefillPipelineProblem<",
                    "    ck_tile::bf16_t, ck_tile::bf16_t, ck_tile::bf16_t,",
                    "    float, float, ck_tile::bf16_t, uint8_t, float, ck_tile::bf16_t, float, ck_tile::bf16_t,",
                    "    ShapeD128, true, ck_tile::ComposedAttention<0u, 1>,",
                    "    ck_tile::SimplifiedGenericAttentionMask<true>, false, 16, TraitsFallback>;",
                    "using PolFallback = ck_tile::FmhaBatchPrefillPageTilePolicyFor<ProbFallback>;",
                    "static_assert(PolFallback::kWmmaOperandGuard);",
                    "static_assert(PolFallback::kGuardWaits);",
                    "using TraitsD128SoftcapLin = ck_tile::TileFmhaBatchPrefillTraits<",
                    "    true, true, false, false, true,",
                    "    ck_tile::BlockAttentionBiasEnum::NO_BIAS, false, false, false,",
                    "    ck_tile::BlockAttentionQuantScaleEnum::NO_SCALE, 1, false, false, 64,",
                    "    ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT,",
                    "    ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D,",
                    "    ck_tile::BlockAttentionKVCacheLoadModeEnum::BUFFER_LOAD>;",
                    "using ProbD128SoftcapLin = ck_tile::BlockFmhaBatchPrefillPipelineProblem<",
                    "    ck_tile::bf16_t, ck_tile::bf16_t, ck_tile::bf16_t,",
                    "    float, float, ck_tile::bf16_t, uint8_t, float, ck_tile::bf16_t, float, ck_tile::bf16_t,",
                    "    ShapeD128, true, ck_tile::ComposedAttention<0u, 1>,",
                    "    ck_tile::SimplifiedGenericAttentionMask<true>, false, 64, TraitsD128SoftcapLin>;",
                    "using PolD128SoftcapLin = ck_tile::FmhaBatchPrefillPageTilePolicyFor<ProbD128SoftcapLin>;",
                    "static_assert(PolD128SoftcapLin::kWmmaOperandGuard);",
                    "static_assert(PolD128SoftcapLin::kGuardWaits);",
                    "static_assert(!ck_tile::kIsFmhaTdmSchedGroupedDrain<typename PolD128SoftcapLin::Schedule::LocalPlacement>);",
                    "static_assert(!PolD128SoftcapLin::template PvRawFence<ProbeMode<PolD128SoftcapLin>>(6));",
                    "static_assert(PolD128SoftcapLin::template PvRawFence<ProbeMode<PolD128SoftcapLin>>(7));",
                    "static_assert(PolD128SoftcapLin::template PvRawFence<ProbeMode<PolD128SoftcapLin>>(8));",
                    "static_assert(PolD128SoftcapLin::template PvRawFence<ProbeMode<PolD128SoftcapLin>>(15));",
                    "using TraitsD128SinkLin = ck_tile::TileFmhaBatchPrefillTraits<",
                    "    true, true, false, false, false,",
                    "    ck_tile::BlockAttentionBiasEnum::NO_BIAS, false, false, false,",
                    "    ck_tile::BlockAttentionQuantScaleEnum::NO_SCALE, 1, false, true, 64,",
                    "    ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT,",
                    "    ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D,",
                    "    ck_tile::BlockAttentionKVCacheLoadModeEnum::BUFFER_LOAD>;",
                    "using ProbD128SinkLin = ck_tile::BlockFmhaBatchPrefillPipelineProblem<",
                    "    ck_tile::bf16_t, ck_tile::bf16_t, ck_tile::bf16_t,",
                    "    float, float, ck_tile::bf16_t, uint8_t, float, ck_tile::bf16_t, float, ck_tile::bf16_t,",
                    "    ShapeD128, true, ck_tile::ComposedAttention<0u, 1>,",
                    "    ck_tile::SimplifiedGenericAttentionMask<true>, false, 64, TraitsD128SinkLin>;",
                    "using PolD128SinkLin = ck_tile::FmhaBatchPrefillPageTilePolicyFor<ProbD128SinkLin>;",
                    "static_assert(PolD128SinkLin::kWmmaOperandGuard && PolD128SinkLin::kGuardWaits);",
                    "static_assert(ck_tile::kIsFmhaTdmSchedGroupedDrain<typename PolD128SinkLin::Schedule::LocalPlacement> == bool(PROBE_EXPECT_GUARD));",
                    "using TraitsD128AlibiLin = ck_tile::TileFmhaBatchPrefillTraits<",
                    "    true, true, false, false, false,",
                    "    ck_tile::BlockAttentionBiasEnum::ALIBI, false, false, false,",
                    "    ck_tile::BlockAttentionQuantScaleEnum::NO_SCALE, 1, false, false, 64,",
                    "    ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT,",
                    "    ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D,",
                    "    ck_tile::BlockAttentionKVCacheLoadModeEnum::BUFFER_LOAD>;",
                    "using ProbD128AlibiLin = ck_tile::BlockFmhaBatchPrefillPipelineProblem<",
                    "    ck_tile::bf16_t, ck_tile::bf16_t, ck_tile::bf16_t,",
                    "    float, float, ck_tile::bf16_t, uint8_t, float, ck_tile::bf16_t, float, ck_tile::bf16_t,",
                    "    ShapeD128, true, ck_tile::ComposedAttention<0u, 1>,",
                    "    ck_tile::SimplifiedGenericAttentionMask<true>, false, 64, TraitsD128AlibiLin>;",
                    "using PolD128AlibiLin = ck_tile::FmhaBatchPrefillPageTilePolicyFor<ProbD128AlibiLin>;",
                    "static_assert(PolD128AlibiLin::kWmmaOperandGuard && PolD128AlibiLin::kGuardWaits);",
                    "static_assert(ck_tile::kIsFmhaTdmSchedGroupedDrain<typename PolD128AlibiLin::Schedule::LocalPlacement> == bool(PROBE_EXPECT_GUARD));",
                    "using ProbD64SoftcapLin = ck_tile::BlockFmhaBatchPrefillPipelineProblem<",
                    "    ck_tile::bf16_t, ck_tile::bf16_t, ck_tile::bf16_t,",
                    "    float, float, ck_tile::bf16_t, uint8_t, float, ck_tile::bf16_t, float, ck_tile::bf16_t,",
                    "    ShapeD64M128, true, ck_tile::ComposedAttention<0u, 1>,",
                    "    ck_tile::SimplifiedGenericAttentionMask<true>, false, 64, TraitsD128SoftcapLin>;",
                    "using PolD64SoftcapLin = ck_tile::FmhaBatchPrefillPageTilePolicyFor<ProbD64SoftcapLin>;",
                    "static_assert(PolD64SoftcapLin::kWmmaOperandGuard);",
                    "static_assert(PolD64SoftcapLin::kGuardWaits);",
                    "static_assert(!ck_tile::kIsFmhaTdmSchedGroupedDrain<typename PolD64SoftcapLin::Schedule::LocalPlacement>);",
                    "static_assert(!PolD64SoftcapLin::template PvRawFence<ProbeMode<PolD64SoftcapLin>>(2));",
                    "static_assert(PolD64SoftcapLin::template PvRawFence<ProbeMode<PolD64SoftcapLin>>(3));",
                    "static_assert(PolD64SoftcapLin::template PvRawFence<ProbeMode<PolD64SoftcapLin>>(4));",
                    "static_assert(!PolD64SoftcapLin::template UseConstantDeltaTailMask<ProbD64SoftcapLin>());",
                    "using ShapeD128M256 = ck_tile::TileFmhaShape<",
                    "    ck_tile::sequence<256, 128, 32, 128, 32, 128>,",
                    "    ck_tile::sequence<8, 1, 1>, ck_tile::sequence<16, 16, 32>,",
                    "    ck_tile::sequence<8, 1, 1>, ck_tile::sequence<16, 16, 32>, true, false>;",
                    "using ProbD128M256 = ck_tile::BlockFmhaBatchPrefillPipelineProblem<",
                    "    ck_tile::bf16_t, ck_tile::bf16_t, ck_tile::bf16_t,",
                    "    float, float, ck_tile::bf16_t, uint8_t, float, ck_tile::bf16_t, float, ck_tile::bf16_t,",
                    "    ShapeD128M256, true, ck_tile::ComposedAttention<0u, 1>,",
                    "    ck_tile::SimplifiedGenericAttentionMask<true>, false, 64, TraitsLin64>;",
                    "using PolD128M256 = ck_tile::FmhaBatchPrefillPageTilePolicyFor<ProbD128M256>;",
                    "static_assert(PolD128M256::kNumKvLdsSlots == 3);",
                    "static_assert(PolD128M256::template UseM256ThreeSlot<ProbD128M256>());",
                    "static_assert(PolD128M256::template UseCombinedPvQkKBase<ProbD128M256>());",
                    "static_assert(PolD128M256::template UseDeferCrossLaneSum<ProbD128M256>());",
                    "static_assert(PolD128M256::kWmmaOperandGuard == bool(PROBE_EXPECT_GUARD));",
                    "static_assert(PolD128M256::kGuardWaits == bool(PROBE_EXPECT_GUARD));",
                    "static_assert(!ck_tile::kIsFmhaTdmSchedGroupedDrain<typename PolD128M256::Schedule::LocalPlacement>);",
                    "using TraitsFp8 = ck_tile::TileFmhaBatchPrefillTraits<",
                    "    true, true, false, false, false,",
                    "    ck_tile::BlockAttentionBiasEnum::NO_BIAS, false, false, false,",
                    "    ck_tile::BlockAttentionQuantScaleEnum::PERTENSOR, 1, false, false, 64,",
                    "    ck_tile::BlockAttentionKVCacheMemoryLayoutEnum::LINEAR_LAYOUT,",
                    "    ck_tile::BlockAttentionKVCacheLookupTableEnum::VLLM_BLOCK_TABLE_2D,",
                    "    ck_tile::BlockAttentionKVCacheLoadModeEnum::BUFFER_LOAD>;",
                    "using ShapeD64 = ck_tile::TileFmhaShape<",
                    "    ck_tile::sequence<128, 128, 32, 64, 128, 64>,",
                    "    ck_tile::sequence<4, 1, 1>, ck_tile::sequence<16, 16, 64>,",
                    "    ck_tile::sequence<4, 1, 1>, ck_tile::sequence<16, 16, 128>, true, false>;",
                    "using ProbFp8 = ck_tile::BlockFmhaBatchPrefillPipelineProblem<",
                    "    ck_tile::fp8_t, ck_tile::fp8_t, ck_tile::fp8_t,",
                    "    float, float, ck_tile::bf16_t, uint8_t, float, ck_tile::fp8_t, float, ck_tile::bf16_t,",
                    "    ShapeD64, true, ck_tile::ComposedAttention<0u, 1>,",
                    "    ck_tile::SimplifiedGenericAttentionMask<false>, false, 64, TraitsFp8>;",
                    "using PolFp8 = ck_tile::FmhaBatchPrefillFp8PageTilePolicyFor<ProbFp8>;",
                    "static_assert(PolFp8::kWmmaOperandGuard && (PolFp8::kGuardWaits == bool(PROBE_EXPECT_GUARD)));",
                    "static_assert(!PolFp8::template PvRawFence<ProbeMode<PolFp8>>(3));",
                    "static_assert(!PolFp8::template PvRawFence<ProbeMode<PolFp8>>(6));",
                    "static_assert(PolFp8::template PvRawFence<ProbeMode<PolFp8>>(7) == bool(PROBE_EXPECT_GUARD));",
                    "using ShapeFp8M64 = ck_tile::TileFmhaShape<",
                    "    ck_tile::sequence<64, 128, 32, 64, 128, 64>,",
                    "    ck_tile::sequence<4, 1, 1>, ck_tile::sequence<16, 16, 64>,",
                    "    ck_tile::sequence<4, 1, 1>, ck_tile::sequence<16, 16, 128>, true, false>;",
                    "using ProbFp8M64 = ck_tile::BlockFmhaBatchPrefillPipelineProblem<",
                    "    ck_tile::fp8_t, ck_tile::fp8_t, ck_tile::fp8_t,",
                    "    float, float, ck_tile::bf16_t, uint8_t, float, ck_tile::fp8_t, float, ck_tile::bf16_t,",
                    "    ShapeFp8M64, true, ck_tile::ComposedAttention<0u, 1>,",
                    "    ck_tile::SimplifiedGenericAttentionMask<false>, false, 64, TraitsFp8>;",
                    "using PolFp8M64 = ck_tile::FmhaBatchPrefillFp8PageTilePolicyFor<ProbFp8M64>;",
                    "static_assert(PolFp8M64::kWmmaOperandGuard && (PolFp8M64::kGuardWaits == bool(PROBE_EXPECT_GUARD)));",
                    "",
                ]
            )
            # Multi-API host syntax check on fmha_fwd_runner.hpp with batch_prefill + pagedkv + splitkv.
            runner_probe = "\n".join(
                [
                    "#define CK_TILE_FMHA_FWD_API 1",
                    "#define CK_TILE_FMHA_FWD_SPLITKV_API 1",
                    "#define CK_TILE_FMHA_FWD_APPENDKV_API 1",
                    "#define CK_TILE_FMHA_FWD_PAGEDKV_API 1",
                    "#define CK_TILE_FMHA_FWD_BATCH_PREFILL_API 1",
                    '#include "fmha_fwd_runner.hpp"',
                    "auto* fn_bf16 = &fmha_fwd_run<FmhaFwdBf16>;",
                    "auto* fn_fp8  = &fmha_fwd_run<FmhaFwdFp8Bf16>;",
                    "",
                ]
            )
            policy_base_cmd = [
                self.compiler,
                "-x",
                "hip",
                "--cuda-device-only",
                "--offload-arch=gfx1250",
                "-std=c++20",
                "-fsyntax-only",
                "-DCK_TILE_USE_WMMA=1",
                "-DCK_TILE_USE_OCP_FP8",
                "-DCK_TILE_FMHA_FWD_FAST_EXP2=1",
                "-DCK_TILE_FMHA_PAGE_TILE_EXPERT_SCHEDULING=1",
            ]
            policy_inc = [
                f"-I{self.ck_build / 'include'}",
                f"-I{self.ck_root / 'include'}",
                "-",
            ]
            runner_cmd = [
                self.compiler,
                "-x",
                "hip",
                "--cuda-host-only",
                "-std=c++20",
                "-fsyntax-only",
                "-DCK_TILE_USE_OCP_FP8",
                f"-I{self.ck_build / 'include'}",
                f"-I{self.ck_root / 'include'}",
                f"-I{self.ck_root / 'example/ck_tile/01_fmha'}",
                "-",
            ]
            probe_tasks = [
                ("macro_default", macro_cmd, probe),
                ("policy_guard_0", policy_base_cmd + ["-DPROBE_EXPECT_GUARD=1"] + policy_inc, policy_probe),
                (
                    "policy_guard_1",
                    policy_base_cmd
                    + [
                        "-DCK_TILE_FMHA_PAGE_TILE_COMPILER_GUARDS_WMMA_OPERANDS=1",
                        "-DPROBE_EXPECT_GUARD=0",
                    ]
                    + policy_inc,
                    policy_probe,
                ),
                ("runner_host", runner_cmd, runner_probe),
            ]

            def _run_probe(task):
                tag, cmd, src = task
                proc = subprocess.run(cmd, input=src, capture_output=True, text=True)
                return tag, proc.returncode, proc.stdout, proc.stderr

            with concurrent.futures.ThreadPoolExecutor(
                max_workers=_resolve_max_workers(len(probe_tasks))
            ) as pool:
                probe_results = list(pool.map(_run_probe, probe_tasks))

            for tag, rc, stdout, stderr in probe_results:
                self.assertEqual(rc, 0, f"{tag} failed:\n{stderr[:2500]}")
                if tag == "macro_default":
                    self.assertIn(
                        "#define CK_TILE_FMHA_PAGE_TILE_COMPILER_GUARDS_WMMA_OPERANDS 0",
                        stdout,
                    )

    @unittest.skipUnless(shutil.which("cmake"), "cmake is required")
    def test_source_flags_attach_expert_scheduling_and_explicit_guard(self):
        helper = self.ck_root / "example/ck_tile/01_fmha/cmake/fmha_fwd_source_flags.cmake"
        bp_bf16 = (
            "fmha_batch_prefill_d64_bf16_group_ps64_b128x128x32x64x32x64_"
            "r4x1x1_r4x1x1_w16x16x32_w16x16x32_o1_qr_tdm_sched_vr_pssk_nlogits_"
            "nbias_mask_nlse_ndropout_nqscale_nsink_vectorized_vllm.cpp"
        )
        bp_d128_bf16 = (
            "fmha_batch_prefill_d128_bf16_group_ps64_b128x128x32x128x32x128_"
            "r4x1x1_r4x1x1_w16x16x32_w16x16x32_o1_qr_tdm_sched_vr_pssk_nlogits_"
            "nbias_mask_nlse_ndropout_nqscale_nsink_vectorized_vllm.cpp"
        )
        bp_fp8 = (
            "fmha_batch_prefill_d64_fp8bf16_group_ps64_b128x128x64x64x128x64_"
            "r4x1x1_r4x1x1_w16x16x64_w16x16x128_o1_qr_tdm_fp8_sched_vr_pssk_nlogits_"
            "nbias_mask_nlse_ndropout_pertensor_nsink_vectorized_vllm.cpp"
        )
        bp_api = "fmha_batch_prefill_api.cpp"

        for ver, override, want_guard in (
            ("23.0.0", None, None),
            ("24.0.0", None, "1"),
            ("24.0.0", "0", "0"),
        ):
            with tempfile.TemporaryDirectory() as d:
                script = Path(d) / "check.cmake"
                ov_line = (
                    f'set(CK_TILE_FMHA_PAGE_TILE_COMPILER_GUARDS_WMMA_OPERANDS "{override}")\n'
                    if override is not None
                    else ""
                )
                script.write_text(
                    f'set(CMAKE_HIP_COMPILER_VERSION "{ver}")\n'
                    + ov_line
                    + f'include("{helper}")\n'
                    + f'ck_tile_fmha_fwd_get_source_compile_options("{bp_bf16}" f1)\n'
                    + f'ck_tile_fmha_fwd_get_source_compile_options("{bp_d128_bf16}" f2)\n'
                    + f'ck_tile_fmha_fwd_get_source_compile_options("{bp_fp8}" f3)\n'
                    + f'ck_tile_fmha_fwd_get_source_compile_options("{bp_api}" f4)\n'
                    + 'message("BF16:${f1}")\nmessage("D128:${f2}")\n'
                    + 'message("FP8:${f3}")\nmessage("API:${f4}")\n'
                )
                out = subprocess.run(
                    ["cmake", "-P", str(script)],
                    check=True,
                    capture_output=True,
                    text=True,
                ).stderr
                for tag in ("BF16:", "D128:", "FP8:"):
                    line = [ln for ln in out.splitlines() if ln.startswith(tag)][0]
                    self.assertIn("-amdgpu-expert-scheduling-mode", line)
                    self.assertIn("-DCK_TILE_FMHA_PAGE_TILE_EXPERT_SCHEDULING=1", line)
                    if tag == "D128:":
                        self.assertIn("-structurizecfg-skip-uniform-regions", line)
                    else:
                        self.assertNotIn("-structurizecfg-skip-uniform-regions", line)
                    if want_guard is None:
                        self.assertNotIn(
                            "CK_TILE_FMHA_PAGE_TILE_COMPILER_GUARDS_WMMA_OPERANDS", line
                        )
                    else:
                        self.assertIn(
                            f"-DCK_TILE_FMHA_PAGE_TILE_COMPILER_GUARDS_WMMA_OPERANDS={want_guard}",
                            line,
                        )
                api_line = [ln for ln in out.splitlines() if ln.startswith("API:")][0]
                self.assertEqual(api_line, "API:")

    def test_device_isa_flush_ordering_and_fp8_occupancy(self):
        if self.compiler_explicit and (
            not self.compiler or not Path(self.compiler).exists()
        ):
            self.fail(f"Explicitly provided --compiler does not exist: {self.compiler}")
        if not self.compiler or not Path(self.compiler).exists():
            self.skipTest("HIP compiler not provided")
        ver_out = subprocess.run(
            [self.compiler, "--version"], check=True, capture_output=True, text=True
        ).stdout
        flags_cmake = (
            self.ck_root / "example/ck_tile/01_fmha/cmake/fmha_fwd_source_flags.cmake"
        ).read_text()
        m_cmake_thr = re.search(
            r"CMAKE_HIP_COMPILER_VERSION\s+VERSION_LESS\s+(\d+)\)\s*\n\s*list\(APPEND\s+compile_options\s+-DCK_TILE_FMHA_PAGE_TILE_COMPILER_GUARDS_WMMA_OPERANDS=1\)",
            flags_cmake,
        )
        self.assertIsNotNone(
            m_cmake_thr, "failed to parse WMMA guard clang threshold from fmha_fwd_source_flags.cmake"
        )
        cmake_guard_major = int(m_cmake_thr.group(1))
        m_d128_rx = re.search(
            r'if\(fwd_blob_name\s+MATCHES\s+"(\^fmha_batch_prefill_d128_[^"]+)"\)\s*\n\s*list\(APPEND\s+compile_options\s+-mllvm\s+-structurizecfg-skip-uniform-regions\)',
            flags_cmake,
        )
        self.assertIsNotNone(
            m_d128_rx, "failed to parse D128 structurizecfg regex from fmha_fwd_source_flags.cmake"
        )
        d128_structurize_rx = m_d128_rx.group(1).replace("\\\\.", r"\.")
        # Verify test/ck_tile/fmha/CMakeLists.txt routes add_page_tile_gtest through the shared helper.
        test_cmake = (self.ck_root / "test/ck_tile/fmha/CMakeLists.txt").read_text()
        self.assertIn("ck_tile_fmha_fwd_get_source_compile_options", test_cmake)
        self.assertIn("_ck_tile_page_tile_shell_compile_options", test_cmake)

        m = re.search(r"clang version (\d+)", ver_out)
        clang_major = int(m.group(1)) if m else 0
        guard_val = "1" if clang_major >= cmake_guard_major else "0"

        sys.path.insert(0, str(self.ck_root / "example/ck_tile/01_fmha"))
        from codegen.ops.fmha_batch_prefill import get_fwd_blobs  # noqa: E402

        specs = [
            # (pattern, expected_count, min_occ, max_vgprs, allow_scratch, guard_override, sw_drains_fences)
            (
                "fmha_batch_prefill_d64_fp8bf16_group_ps64_b128*_nmask_*_vectorized_vllm",
                1,
                3,
                336,
                False,
                guard_val,
                (6, 6),
            ),
            (
                "fmha_batch_prefill_d64_fp8bf16_group_ps64_b128*_nmask_*_linear_vllm",
                1,
                2,
                512,
                False,
                guard_val,
                (6, 6),
            ),
            (
                # Masked FP8 M128 keeps kBlockPerCu=1 by design (FmhaBatchPrefillFp8PageTileTuningFor
                # only pins kBlockPerCu=3 for unmasked vectorized M128); both vectorized (342 VGPRs
                # on ROCm 10.3) and linear masked M128 must hold Occ>=2, <=512 VGPRs, and 0 scratch.
                "fmha_batch_prefill_d64_fp8bf16_group_ps64_b128*_mask_*_vectorized_vllm",
                1,
                2,
                512,
                False,
                guard_val,
                (6, 6),
            ),
            (
                "fmha_batch_prefill_d64_fp8bf16_group_ps64_b128*_mask_*_linear_vllm",
                1,
                2,
                512,
                False,
                guard_val,
                (6, 6),
            ),
            (
                "fmha_batch_prefill_d64_fp8bf16_group_ps64_b64*_mask_nlse_ndropout_pertensor_nsink_*_vllm",
                2,
                4,
                256,
                False,
                guard_val,
                None,
            ),
            (
                "fmha_batch_prefill_d64_bf16_group_ps128_b128x128*_nlogits_nbias_nmask_nlse_ndropout_nqscale_nsink_linear_vllm",
                1,
                3,
                336,
                False,
                guard_val,
                None,
            ),
            (
                "fmha_batch_prefill_d64_bf16_group_ps64_b128x128*_nlogits_nbias_nmask_nlse_ndropout_nqscale_nsink_linear_vllm",
                1,
                3,
                336,
                False,
                guard_val,
                (24, 24),
            ),
            (
                "fmha_batch_prefill_d64_fp16_group_ps64_b128x128*_nlogits_nbias_nmask_nlse_ndropout_nqscale_nsink_linear_vllm",
                1,
                3 if guard_val == "1" else 0,
                336 if guard_val == "1" else 1024,
                False,
                guard_val,
                (24, 24),
            ),
            (
                "fmha_batch_prefill_d64_bf16_group_ps64_b128x128*_nlogits_nbias_mask_nlse_ndropout_nqscale_nsink_*_vllm",
                2,
                3 if guard_val == "1" else 0,
                336 if guard_val == "1" else 1024,
                False,
                guard_val,
                None,
            ),
            (
                "fmha_batch_prefill_d64_bf16_group_ps*_b64x128*_nlogits_nbias_nmask_nlse_ndropout_nqscale_nsink_linear_vllm",
                2,
                4,
                256,
                False,
                guard_val,
                (0, 96) if guard_val == "1" else None,
            ),
            (
                "fmha_batch_prefill_d64_bf16_group_ps64_b64x128*_nlogits_nbias_mask_nlse_ndropout_nqscale_nsink_vectorized_vllm",
                1,
                4,
                256,
                False,
                guard_val,
                None,
            ),
            (
                "fmha_batch_prefill_d64_bf16_group_ps64_b128x64*_nlogits_nbias_*mask_nlse_ndropout_nqscale_nsink_*_vllm",
                4,
                4,
                256,
                False,
                guard_val,
                None,
            ),
            (
                "fmha_batch_prefill_d64_bf16_group_ps128_b128x64*_nlogits_nbias_mask_nlse_ndropout_nqscale_nsink_*_vllm",
                2,
                4,
                256,
                False,
                guard_val,
                None,
            ),
            (
                "fmha_batch_prefill_d64_bf16_group_ps64_b256x64*_nlogits_nbias_*mask_nlse_ndropout_nqscale_nsink_*_vllm",
                4,
                2,
                512,
                False,
                guard_val,
                None,
            ),
            (
                # 8-wave (256 threads, 94 KiB LDS) tile: physical residency is 1 WG/CU
                # (2 waves/SIMD <= 512 VGPRs/wave); ROCm 10.1/10.2/10.3 use 342/334/338 VGPRs, 0 scratch.
                "fmha_batch_prefill_d64_bf16_group_ps64_b256x128*_nlogits_nbias_mask_nlse_ndropout_nqscale_nsink_vectorized_vllm",
                1,
                2 if guard_val == "1" else 0,
                512,
                False,
                guard_val,
                None,
            ),
            (
                "fmha_batch_prefill_d64_bf16_group_ps64_b128x128*_logits_nbias_mask_nlse_ndropout_nqscale_nsink_linear_vllm",
                1,
                0,
                1024,
                False,
                guard_val,
                (0, 36),
            ),
            (
                "fmha_batch_prefill_d64_bf16_group_ps16_b128x128*_nlogits_nbias_nmask_nlse_ndropout_nqscale_nsink_linear_vllm",
                1,
                2,
                512,
                False,
                guard_val,
                (24, 24),
            ),
            (
                # ROCm 10.3 uses 0 B scratch; ROCm 10.2 clang 24 reserves a 20 B MainOffset
                # stack frame with 0 scratch_load/scratch_store VGPR spill instructions (checked below).
                "fmha_batch_prefill_d64_bf16_group_ps16_b128x128*_nlogits_nbias_nmask_nlse_ndropout_nqscale_nsink_vectorized_vllm",
                1,
                2,
                512,
                True,
                guard_val,
                (24, 24),
            ),
            (
                "fmha_batch_prefill_d64_bf16_group_ps16_b128x128*_nlogits_nbias_mask_nlse_ndropout_nqscale_nsink_*_vllm",
                2,
                2,
                512,
                False,
                guard_val,
                (24, 24),
            ),
            (
                "fmha_batch_prefill_d64_bf16_group_ps16_b128x128*_logits_nbias_mask_nlse_ndropout_nqscale_nsink_linear_vllm",
                1,
                2,
                512,
                False,
                guard_val,
                (0, 36),
            ),
            (
                "fmha_batch_prefill_d64_bf16_group_ps16_b128x128*_logits_nbias_mask_nlse_ndropout_nqscale_nsink_vectorized_vllm",
                1,
                2,
                512,
                False,
                guard_val,
                (8, 8),
            ),
            (
                "fmha_batch_prefill_d64_bf16_group_ps16_b128x128*_nlogits_nbias_mask_nlse_ndropout_nqscale_sink_*_vllm",
                2,
                2,
                512,
                False,
                guard_val,
                (8, 8),
            ),
            (
                "fmha_batch_prefill_d64_bf16_group_ps16_b128x128*_nlogits_alibi_mask_nlse_ndropout_nqscale_nsink_*_vllm",
                2,
                2,
                512,
                False,
                guard_val,
                (8, 8),
            ),
            (
                "fmha_batch_prefill_d128_bf16_group_ps64_b128x128*_nlogits_nbias_mask_nlse_ndropout_nqscale_nsink_*_vllm",
                2,
                2 if guard_val == "1" else 0,
                512 if guard_val == "1" else 1024,
                False,
                guard_val,
                None,
            ),
            (
                "fmha_batch_prefill_d128_bf16_group_ps64_b128x128*_nlogits_nbias_mask_lse_ndropout_nqscale_nsink_*_vllm",
                2,
                2 if guard_val == "1" else 0,
                512 if guard_val == "1" else 1024,
                False,
                guard_val,
                None,
            ),
            (
                "fmha_batch_prefill_d128_bf16_group_ps16_b128x128*_nlogits_nbias_*mask_nlse_ndropout_nqscale_nsink_linear_vllm",
                2,
                2 if guard_val == "1" else 0,
                512 if guard_val == "1" else 1024,
                False if guard_val == "1" else True,
                guard_val,
                (0, 204) if guard_val == "1" else (36, 24),
            ),
            (
                "fmha_batch_prefill_d128_bf16_group_ps16_b128x128*_nlogits_nbias_mask_nlse_ndropout_nqscale_sink_linear_vllm",
                1,
                2 if guard_val == "1" else 0,
                512 if guard_val == "1" else 1024,
                False if guard_val == "1" else True,
                guard_val,
                (0, 68) if guard_val == "1" else None,
            ),
            (
                "fmha_batch_prefill_d128_bf16_group_ps16_b128x128*_nlogits_alibi_nmask_nlse_ndropout_nqscale_nsink_linear_vllm",
                1,
                2 if guard_val == "1" else 0,
                512 if guard_val == "1" else 1024,
                False if guard_val == "1" else True,
                guard_val,
                (0, 68) if guard_val == "1" else None,
            ),
            (
                # ROCm 10.3 = 488 VGPRs (Occ=2), ROCm 10.2 = 526 VGPRs (Occ=1); 0 B scratch on both.
                "fmha_batch_prefill_d128_bf16_group_ps16_b128x128*_nlogits_alibi_mask_nlse_ndropout_nqscale_nsink_linear_vllm",
                1,
                0,
                1024,
                False if guard_val == "1" else True,
                guard_val,
                (0, 68) if guard_val == "1" else None,
            ),
            (
                # ROCm 10.3 = 514 VGPRs (Occ=1), ROCm 10.2 = 482 VGPRs (Occ=2); 0 B scratch on both.
                "fmha_batch_prefill_d128_bf16_group_ps16_b128x128*_logits_nbias_mask_nlse_ndropout_nqscale_nsink_linear_vllm",
                1,
                0,
                1024,
                False,
                guard_val,
                (0, 68),
            ),
            (
                "fmha_batch_prefill_d128_bf16_group_ps16_b128x128*_nlogits_nbias_nmask_nlse_ndropout_nqscale_nsink_vectorized_vllm",
                1,
                2,
                512,
                False,
                guard_val,
                (36, 24),
            ),
            (
                "fmha_batch_prefill_d128_bf16_group_ps16_b128x128*_nlogits_nbias_mask_nlse_ndropout_nqscale_nsink_vectorized_vllm",
                1,
                2,
                512,
                True,
                guard_val,
                (36, 24),
            ),
            (
                "fmha_batch_prefill_d128_bf16_group_ps64_b128x128*_nlogits_alibi_mask_nlse_ndropout_nqscale_nsink_linear_vllm",
                1,
                2 if guard_val == "1" else 0,
                512 if guard_val == "1" else 1024,
                False if guard_val == "1" else True,
                guard_val,
                (0, 68) if guard_val == "1" else None,
            ),
            (
                "fmha_batch_prefill_d128_bf16_group_ps64_b128x128*_nlogits_nbias_mask_nlse_ndropout_nqscale_sink_linear_vllm",
                1,
                2 if guard_val == "1" else 0,
                512 if guard_val == "1" else 1024,
                False if guard_val == "1" else True,
                guard_val,
                (0, 68) if guard_val == "1" else None,
            ),
            (
                "fmha_batch_prefill_d128_bf16_group_ps64_b128x128*_logits_nbias_mask_nlse_ndropout_nqscale_nsink_linear_vllm",
                1,
                0,
                1024,
                False,
                guard_val,
                (0, 68),
            ),
            (
                "fmha_batch_prefill_d128_bf16_group_ps64_b256x128*_nlogits_nbias_mask_nlse_ndropout_nqscale_nsink_*_vllm",
                2,
                2,
                512,
                False,
                guard_val,
                None,
            ),
            (
                "fmha_batch_prefill_d128_bf16_group_ps64_b256x128*_nlogits_nbias_nmask_lse_ndropout_nqscale_nsink_*_vllm",
                2,
                2,
                512,
                False,
                guard_val,
                None,
            ),
        ]
        if clang_major >= 24:
            # Explicitly compile and ISA-scan the software guard override (=0) on clang >= 24
            # across the four policy families that switch behavior between guard=1 and guard=0
            # (FP8 M128 linear, masked BF16 D64 M128 linear, P16 BF16 D128 M128 linear, and
            # 3-slot BF16 D128 M256 linear) so =0 software drains/fences cannot bit-rot silently.
            specs.extend(
                [
                    (
                        "fmha_batch_prefill_d64_fp8bf16_group_ps64_b128*_nmask_nlse_ndropout_pertensor_nsink_linear_vllm",
                        1,
                        0,
                        1024,
                        False,
                        "0",
                        (6, 6),
                    ),
                    (
                        "fmha_batch_prefill_d64_bf16_group_ps64_b128x128*_nlogits_nbias_mask_nlse_ndropout_nqscale_nsink_linear_vllm",
                        1,
                        0,
                        1024,
                        False,
                        "0",
                        (24, 24),
                    ),
                    (
                        "fmha_batch_prefill_d128_bf16_group_ps16_b128x128*_nlogits_nbias_mask_nlse_ndropout_nqscale_nsink_linear_vllm",
                        1,
                        0,
                        1024,
                        True,
                        "0",
                        (36, 24),
                    ),
                    (
                        "fmha_batch_prefill_d128_bf16_group_ps64_b256x128*_nlogits_nbias_mask_nlse_ndropout_nqscale_nsink_linear_vllm",
                        1,
                        2,
                        512,
                        True,
                        "0",
                        None,
                    ),
                ]
            )
        jobs = []
        for pat, want_cnt, min_occ, max_vgprs, allow_scratch, g_override, sw_expected in specs:
            _, ks = get_fwd_blobs(pat, 200, [-1], "simplified", ["gfx1250"])
            self.assertEqual(len(ks), want_cnt, pat)
            for kobj in ks:
                jobs.append((kobj, min_occ, max_vgprs, allow_scratch, g_override, sw_expected))

        def compile_and_inspect(item):
            kobj, min_occ, max_vgprs, allow_scratch, g_override, sw_expected = item
            with tempfile.TemporaryDirectory() as d:
                src = Path(d) / kobj.filename
                asm = Path(d) / "kernel.s"
                src.write_text(kobj.template)
                cmd = [
                    self.compiler,
                    "-x",
                    "hip",
                    "--cuda-device-only",
                    "--offload-arch=gfx1250",
                    "-O3",
                    "-std=c++20",
                    "-S",
                    "-fno-offload-uniform-block",
                    "-mllvm",
                    "--lsr-drop-solution=1",
                    "-mllvm",
                    "-enable-post-misched=0",
                    "-mllvm",
                    "-amdgpu-early-inline-all=true",
                    "-mllvm",
                    "-amdgpu-function-calls=false",
                    "-mllvm",
                    "-amdgpu-expert-scheduling-mode",
                    "-fgpu-flush-denormals-to-zero",
                    "-DUSE_NEW_UNIFIED_FRAMEWORK=0",
                    "-DCK_TILE_USE_WMMA=1",
                    "-DCK_TILE_USE_OCP_FP8",
                    "-DCK_TILE_FMHA_FWD_FAST_EXP2=1",
                    "-DCK_TILE_FMHA_PAGE_TILE_EXPERT_SCHEDULING=1",
                    f"-DCK_TILE_FMHA_PAGE_TILE_COMPILER_GUARDS_WMMA_OPERANDS={g_override}",
                    f"-I{self.ck_build / 'include'}",
                    f"-I{self.ck_root / 'include'}",
                    f"-I{self.ck_root / 'library/include'}",
                    f"-I{self.ck_root / 'example/ck_tile/01_fmha'}",
                    str(src),
                    "-o",
                    str(asm),
                ]
                if re.match(d128_structurize_rx, kobj.filename):
                    cmd.extend(["-mllvm", "-structurizecfg-skip-uniform-regions"])
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
                fname = f"{kobj.filename}[guard={g_override}]"
                isa = asm.read_text() if proc.returncode == 0 else ""
                war_scan = None
                if (
                    proc.returncode == 0
                    and "_ps64_b128x64" not in fname
                    and "_b256x64" not in fname
                ):
                    strict_va0 = _requires_strict_va0(fname)
                    wmma_cnt, protected_cnt, hazards = scan_wmma_operand_war_hazards(
                        isa,
                        require_protected_per_func=True,
                        require_zero_va_vdst=strict_va0,
                    )
                    stripped = re.sub(r"(?m)^\s*s_wait_alu\b.*$", "", isa)
                    _, _, stripped_hazards = scan_wmma_operand_war_hazards(
                        stripped, require_zero_va_vdst=strict_va0
                    )
                    downgraded_cnt = None
                    if strict_va0:
                        downgraded = re.sub(r"depctr_va_vdst\(0\)", "depctr_va_vdst(1)", isa)
                        _, _, downgraded_hazards = scan_wmma_operand_war_hazards(
                            downgraded, require_zero_va_vdst=True
                        )
                        downgraded_cnt = len(downgraded_hazards)
                    war_scan = (
                        strict_va0,
                        wmma_cnt,
                        protected_cnt,
                        hazards,
                        len(stripped_hazards),
                        downgraded_cnt,
                    )
                return (
                    fname,
                    min_occ,
                    max_vgprs,
                    allow_scratch,
                    g_override,
                    sw_expected,
                    proc.returncode,
                    proc.stderr,
                    isa,
                    war_scan,
                )

        # Schedule heaviest TUs first (LPT): D128 -> D64 C++ -> D64 ASM.
        def _job_priority(item):
            fn = item[0].filename
            if "_d128_" in fn:
                return 0
            if "_ps64_b128x64" in fn or "_b256x64" in fn:
                return 2
            return 1

        jobs.sort(key=_job_priority)

        with concurrent.futures.ThreadPoolExecutor(
            max_workers=_resolve_max_workers(len(jobs))
        ) as pool:
            results = list(pool.map(compile_and_inspect, jobs))

        for (
            fname,
            min_occ,
            max_vgprs,
            allow_scratch,
            g_override,
            sw_expected,
            rc,
            stderr,
            isa,
            war_scan,
        ) in results:
            self.assertEqual(rc, 0, f"{fname}:\n{stderr[:2500]}")
            vgprs = max(int(x) for x in re.findall(r"; NumVgprs: (\d+)", isa))
            scratch = max(int(x) for x in re.findall(r"; ScratchSize: (\d+)", isa))
            occ = min(int(x) for x in re.findall(r"; Occupancy: (\d+)", isa) if int(x) < 16)
            if not allow_scratch:
                self.assertEqual(scratch, 0, f"{fname} spilled scratch={scratch}")
            elif "_d64_" in fname and "_ps16_" in fname:
                # Vectorized unmasked P16 D64 may carry a small frame reservation on older
                # clang 24 snapshots (ROCm 10.2: 20 B on MainOffset), but must have 0 VGPR spills.
                vgpr_spills = re.findall(r"(?m)^\s*scratch_(?:load|store)_\w+", isa)
                self.assertEqual(
                    vgpr_spills,
                    [],
                    f"{fname}: P16 D64 emitted VGPR scratch spills: {vgpr_spills[:4]}",
                )
            if max_vgprs > 0:
                self.assertLessEqual(
                    vgprs, max_vgprs, f"{fname} exceeded {max_vgprs} VGPRs: {vgprs}"
                )
                if max_vgprs <= 256:
                    msb_ops = re.findall(r"\bs_set_vgpr_msb\b", isa)
                    self.assertEqual(
                        msb_ops,
                        [],
                        f"{fname}: Occ=4 (<=256 VGPR) kernel emitted {len(msb_ops)} s_set_vgpr_msb",
                    )
            if min_occ > 0:
                self.assertGreaterEqual(
                    occ, min_occ, f"{fname} occupancy dropped below {min_occ}: {occ}"
                )
            if "_qr_tdm_sched_" in fname:
                f64_ops = re.findall(r"^\s*(v_[a-z0-9_]+_f64)\b", isa, re.M)
                self.assertEqual(
                    f64_ops,
                    [],
                    f"{fname}: unexpected FP64 VALU ops in 16-bit page-tile ISA: {f64_ops[:5]}",
                )

            # 1. M-13 / PLAT-216123: exec_lo = 0x3f precedes v_mov_b32 in 6-lane LDS flush.
            asm_blocks = re.findall(r";;#ASMSTART(.*?);;#ASMEND", isa, re.S)
            flush_blocks = [b for b in asm_blocks if "ds_or_b32" in b]

            self.assertGreaterEqual(len(flush_blocks), 1, fname)
            for fb in flush_blocks:
                m_exec = re.search(r"exec_lo,\s*(?:0x3f|63)\b", fb)
                self.assertIsNotNone(
                    m_exec, f"{fname}: missing exec_lo=0x3f/63 in flush block:\n{fb}"
                )
                m_ds = re.search(r"\bds_or_b32\s+(v\d+),\s*(v\d+)\b", fb)
                self.assertIsNotNone(m_ds, f"{fname}: missing ds_or_b32 in flush block:\n{fb}")
                m_wait = re.search(r"\bs_wait_alu\s+depctr_va_vdst\(0\)", fb)
                self.assertIsNotNone(
                    m_wait, f"{fname}: missing depctr_va_vdst(0) in flush block:\n{fb}"
                )
                self.assertLess(
                    m_exec.start(),
                    m_ds.start(),
                    f"{fname}: exec_lo=0x3f/63 must precede ds_or_b32:\n{fb}",
                )
                self.assertLess(
                    m_wait.start(),
                    m_ds.start(),
                    f"{fname}: depctr_va_vdst(0) must precede ds_or_b32:\n{fb}",
                )
                if m_ds.group(1) == m_ds.group(2):
                    # Scratch-overwrite flush (amd_gfx1250_lds_flush_scratch_direct_copy) may run
                    # under divergent EXEC: exec_lo=0x3f/63 must precede v_mov_b32.
                    self.assertLess(
                        m_exec.start(),
                        fb.index("v_mov_b32"),
                        f"{fname}: exec_lo=0x3f/63 must precede v_mov_b32:\n{fb}",
                    )
                else:
                    # Value-preserving OR-with-0 flush (ck_tile::lds_flush in core/arch/arch.hpp,
                    # called from full-wave fmha_tdm_sched_output.hpp): materializes vaddr and 0
                    # under caller EXEC, waits depctr_va_vdst(0), then sets exec_lo=0x3f.
                    self.assertIsNotNone(
                        re.search(r"\bv_mov_b32\w*\s+v\d+,\s*0\b", fb),
                        f"{fname}: value-preserving lds_flush must materialize zero VGPR:\n{fb}",
                    )
                    self.assertLess(
                        fb.index("v_mov_b32"),
                        m_wait.start(),
                        f"{fname}: v_mov_b32 must precede depctr_va_vdst(0) in lds_flush:\n{fb}",
                    )

            def _assert_asm_entry_lds_flushes(
                chunk: str,
                require_outside_tdm_load: bool,
                require_exit_tdm_store: bool,
            ) -> None:
                # Per-kernel PLAT-216123 ordering contract:
                # 1. Every C++ tensor_load_to_lds outside [0x76543210, 0x7654321f] (including
                #    out-of-line blocks placed after s_endpgm) must be preceded in the same
                #    straight-line basic block by a completed ds_or_b32 + s_wait_dscnt 0.
                # 2. A separate completed all-wave bridge flush must precede 0x76543210 (and
                #    follow any inline pre-ASM tensor_load_to_lds).
                # 3. A completed exit flush must follow 0x7654321f before s_endpgm (and before
                #    any epilogue tensor_store_from_lds).
                lines = chunk.splitlines()
                kname = lines[0].strip() if lines else "<unknown>"
                entry_re = re.compile(r"\bs_mov_b32\s+s58,\s+(?:0x76543210|1985229328)\b")
                exit_re = re.compile(r"\bs_mov_b32\s+s58,\s+(?:0x7654321f|1985229343)\b")
                cold_re = re.compile(r"\bs_mov_b32\s+s\d+,\s+(?:0x7654322e|1985229358)\b")
                wait0_re = re.compile(r"\bs_wait_dscnt\s+(?:0x0+|0)(?!\w)")
                label_re = re.compile(r"^\s*\.[A-Za-z0-9_.$]+:")
                cf_re = re.compile(r"\bs_(?:c?branch\w*|setpc\w*|swappc\w*|endpgm)\b")
                cf_or_bar_re = re.compile(
                    r"\bs_(?:c?branch\w*|setpc\w*|swappc\w*|endpgm|barrier_\w+)\b"
                )

                s_idx = next((i for i, l in enumerate(lines) if entry_re.search(l)), -1)
                e_idx = next(
                    (i for i in range(s_idx + 1, len(lines)) if exit_re.search(lines[i])),
                    -1,
                ) if s_idx >= 0 else -1
                endpgm_idx = next(
                    (
                        i
                        for i in range(e_idx + 1, len(lines))
                        if re.search(r"\bs_endpgm\b", lines[i]) or cold_re.search(lines[i])
                    ),
                    -1,
                ) if e_idx >= 0 else -1
                self.assertGreaterEqual(s_idx, 0, f"{fname} ({kname}): missing ASM entry sentinel")
                self.assertGreater(e_idx, s_idx, f"{fname} ({kname}): missing ASM exit sentinel")
                self.assertGreater(endpgm_idx, e_idx, f"{fname} ({kname}): missing post-ASM s_endpgm")

                # 1. Every C++ tensor_load_to_lds outside [s_idx, e_idx] (including after s_endpgm).
                outside_tdm_loads = 0
                blk_flush_pending = False
                blk_flush_done = False
                for i, l in enumerate(lines):
                    if s_idx <= i <= e_idx:
                        blk_flush_pending = False
                        blk_flush_done = False
                        continue
                    if label_re.match(l):
                        blk_flush_pending = False
                        blk_flush_done = False
                    if re.search(r"\bds_or_b32\b", l):
                        blk_flush_pending = True
                        blk_flush_done = False
                    elif blk_flush_pending and wait0_re.search(l):
                        blk_flush_done = True
                        blk_flush_pending = False
                    if re.search(r"\btensor_load_to_lds\b", l):
                        outside_tdm_loads += 1
                        self.assertTrue(
                            blk_flush_done,
                            f"{fname} ({kname}): C++ tensor_load_to_lds at chunk line {i} "
                            f"lacks a preceding same-block ds_or_b32 + s_wait_dscnt 0 (PLAT-216123)",
                        )
                    if cf_or_bar_re.search(l):
                        blk_flush_pending = False
                        blk_flush_done = False
                if require_outside_tdm_load:
                    self.assertGreaterEqual(
                        outside_tdm_loads,
                        1,
                        f"{fname} ({kname}): expected >= 1 pre-ASM C++ tensor_load_to_lds (Wave-0 Q TDM)",
                    )

                # 2. All-wave entry bridge flush strictly after any inline pre-ASM TDM load.
                has_entry_flush = False
                entry_flush_pending = False
                for l in lines[:s_idx]:
                    if label_re.match(l) or cf_re.search(l):
                        entry_flush_pending = False
                    if re.search(r"\bds_or_b32\b", l):
                        entry_flush_pending = True
                    elif entry_flush_pending and wait0_re.search(l):
                        has_entry_flush = True
                        entry_flush_pending = False
                    elif re.search(r"\btensor_load_to_lds\b", l):
                        has_entry_flush = False
                        entry_flush_pending = False
                self.assertTrue(
                    has_entry_flush,
                    f"{fname} ({kname}): missing completed all-wave ds_or_b32 + s_wait_dscnt 0 "
                    f"before ASM entry sentinel 0x76543210",
                )

                # 3. Exit flush after 0x7654321f (and strictly before any epilogue tensor_store_from_lds).
                has_exit_flush = False
                exit_flush_pending = False
                exit_tdm_stores = 0
                for l in lines[e_idx + 1 : endpgm_idx]:
                    if label_re.match(l) or cf_re.search(l):
                        exit_flush_pending = False
                    if re.search(r"\bds_or_b32\b", l):
                        exit_flush_pending = True
                    elif exit_flush_pending and wait0_re.search(l):
                        has_exit_flush = True
                        exit_flush_pending = False
                    if re.search(r"\btensor_store_from_lds\b", l):
                        exit_tdm_stores += 1
                        self.assertTrue(
                            has_exit_flush,
                            f"{fname} ({kname}): epilogue tensor_store_from_lds precedes "
                            f"completed exit ds_or_b32 + s_wait_dscnt 0",
                        )
                self.assertTrue(
                    has_exit_flush,
                    f"{fname} ({kname}): missing completed exit ds_or_b32 + s_wait_dscnt 0 "
                    f"after ASM exit sentinel 0x7654321f",
                )
                if require_exit_tdm_store:
                    self.assertGreaterEqual(
                        exit_tdm_stores,
                        1,
                        f"{fname} ({kname}): expected >= 1 epilogue tensor_store_from_lds",
                    )

            if "_ps64_b128x64" in fname:
                self.assertLessEqual(vgprs, 256, f"{fname} exceeded 256 VGPRs: {vgprs}")
                self.assertEqual(occ, 4, f"{fname} expected Occ=4, got {occ}")
                self.assertGreaterEqual(
                    len(flush_blocks),
                    9,
                    f"{fname}: expected >= 9 PLAT-216123 LDS flush blocks "
                    f"(3 ASM entries x [Wave-0 pre-Q-TDM, entry bridge, exit])",
                )
                self.assertNotIn(
                    "tensor_store_from_lds",
                    isa,
                    f"{fname}: D64 M128xN64 ASM must not emit epilogue tensor_store_from_lds",
                )
                flat_ops = re.findall(r"(?m)^\s*flat_(?:load|store)_\w+", isa)
                self.assertEqual(
                    flat_ops,
                    [],
                    f"{fname}: D64 M128xN64 ASM emitted unexpected flat memory ops: {flat_ops[:4]}",
                )
                fn_chunks = re.split(r"(?m)^\s*\.type\s+", isa)[1:]
                asm_chunks = [
                    (fc, len(re.findall(r"\bv_wmma_f32_16x16x32_bf16\b", fc)))
                    for fc in fn_chunks
                ]
                asm_chunks = [(fc, c) for fc, c in asm_chunks if c > 0]
                self.assertEqual(
                    len(asm_chunks),
                    3,
                    f"{fname}: expected 3 ASM kernel entries (unsplit/split/main), got {[c for _, c in asm_chunks]}",
                )
                for fc, cnt in asm_chunks:
                    self.assertGreaterEqual(
                        cnt, 108, f"{fname}: expected >= 108 WMMAs per ASM entry, got {cnt}"
                    )
                    _assert_asm_entry_lds_flushes(
                        fc, require_outside_tdm_load=True, require_exit_tdm_store=False
                    )
                merge_chunks = [
                    fc
                    for fc in fn_chunks
                    if "FmhaBatchPrefillSplitMergeNKernel" in fc.splitlines()[0]
                    and "@function" in fc.splitlines()[0]
                ]
                self.assertEqual(
                    len(merge_chunks),
                    2,
                    f"{fname}: expected both R=1 and R=2 SplitMergeNKernel entries, got {len(merge_chunks)}",
                )
                for mc in merge_chunks:
                    st64 = len(re.findall(r"\bglobal_store_b64\b", mc))
                    sload = len(re.findall(r"\bs_load_b(?:64|128)\b", mc))
                    self.assertGreaterEqual(
                        st64,
                        1,
                        f"{fname}: SplitMergeNKernel missing bf16x4 global_store_b64",
                    )
                    self.assertGreaterEqual(
                        sload,
                        1,
                        f"{fname}: SplitMergeNKernel missing SMEM s_load_b64/b128 for LSE",
                    )
                continue

            if "_b256x64" in fname:
                self.assertGreaterEqual(vgprs, 500, f"{fname} unexpected low vgprs={vgprs}")
                self.assertEqual(occ, 2, f"{fname} expected Occ=2, got {occ}")
                self.assertGreaterEqual(
                    len(flush_blocks),
                    18,
                    f"{fname}: expected >= 18 PLAT-216123 LDS flush blocks "
                    f"(9 ASM entries x [entry bridge, exit])",
                )
                flat_ops = re.findall(r"(?m)^\s*flat_(?:load|store)_\w+", isa)
                self.assertEqual(
                    flat_ops,
                    [],
                    f"{fname}: D64 M256xN64 ASM emitted unexpected flat memory ops: {flat_ops[:4]}",
                )
                fn_chunks = re.split(r"(?m)^\s*\.type\s+", isa)[1:]
                asm_chunks = [
                    (fc, len(re.findall(r"\bv_wmma_f32_16x16x32_bf16\b", fc)))
                    for fc in fn_chunks
                ]
                asm_chunks = [(fc, c) for fc, c in asm_chunks if c > 0]
                self.assertEqual(
                    len(asm_chunks),
                    9,
                    f"{fname}: expected 9 ASM kernel entries (NoLM/GuardedMax/QPrescale x unsplit/split/main), got {[c for _, c in asm_chunks]}",
                )
                for fc, cnt in asm_chunks:
                    self.assertGreaterEqual(
                        cnt, 216, f"{fname}: expected >= 216 WMMAs per ASM entry, got {cnt}"
                    )
                    _assert_asm_entry_lds_flushes(
                        fc, require_outside_tdm_load=False, require_exit_tdm_store=True
                    )
                continue

            # Non-flush inline-asm software guard blocks (GroupedDrain s_wait_alu depctr_va_vdst(0)
            # and WaitWmmaOperandsRead v_mov_b32 RAW fences): must be emitted on guard=0 and on the
            # explicit-wait guard=1 classes (linear soft-cap, P16, linear spilling D128 M128, and
            # unmasked linear D64 M128/M64), and omitted on the remaining compiler-guarded
            # (guard=1) TUs. Separate drain and RAW-fence counts ensure mutating any single
            # kGuardWaits site fails immediately.
            sw_drain_blocks = [
                b for b in asm_blocks if "ds_or_b32" not in b and "depctr_va_vdst(0)" in b
            ]
            sw_raw_fence_blocks = [
                b
                for b in asm_blocks
                if "ds_or_b32" not in b
                and re.search(r"\bv_mov_b32(?:_e32|_e64)?\s+v\d+,\s*v\d+\b", b)
            ]
            if g_override == "0":
                if sw_expected is not None:
                    self.assertEqual(
                        (len(sw_drain_blocks), len(sw_raw_fence_blocks)),
                        sw_expected,
                        f"{fname}: unexpected (drain, raw_fence) inline-asm block counts",
                    )
                else:
                    self.assertGreaterEqual(
                        len(sw_drain_blocks) + len(sw_raw_fence_blocks),
                        4,
                        f"{fname}: guard=0 failed to emit software WMMA guard inline-asm blocks",
                    )
            elif g_override == "1":
                is_linear_d128_spills = (
                    "_qr_tdm_sched_" in fname
                    and "_d128_" in fname
                    and "_b128x128" in fname
                    and "_linear_" in fname
                    and ("_ps16_" in fname or "_sink_" in fname or "_alibi_" in fname)
                )
                is_unmasked_linear_d64_explicit = (
                    "_qr_tdm_sched_" in fname
                    and "_d64_" in fname
                    and "_nmask_" in fname
                    and "_linear_" in fname
                    and (
                        ("_b128x128" in fname and "_ps128_" not in fname)
                        or "_b64x128" in fname
                    )
                )
                if (
                    ("_logits_" in fname and "_linear_" in fname)
                    or "_ps16_" in fname
                    or is_linear_d128_spills
                    or is_unmasked_linear_d64_explicit
                ) and sw_expected is not None:
                    # Explicit depctr_va_vdst(0) classes under guard=1: linear soft-cap, all P16
                    # tiles, all linear spilling D128 M128 tiles (P16 + P>=64 sink/ALiBi via
                    # fmha_page_tile_linear_d128_spills_raw_fences_v), unmasked linear D64 M128
                    # (P!=128 via fmha_page_tile_unmasked_linear_d64_m128_guard_waits_v), and
                    # unmasked linear D64 M64 (via fmha_page_tile_unmasked_linear_d64_m64_raw_fences_v).
                    self.assertEqual(
                        (len(sw_drain_blocks), len(sw_raw_fence_blocks)),
                        sw_expected,
                        f"{fname}: explicit-wait guard=1 class must retain expected (drain, raw_fence) counts",
                    )
                elif not allow_scratch:
                    self.assertEqual(
                        (len(sw_drain_blocks), len(sw_raw_fence_blocks)),
                        (0, 0),
                        f"{fname}: non-spilling guard=1 unexpectedly emitted software guard blocks",
                    )
                if re.match(
                    r"^fmha_batch_prefill_d64_bf16_group_ps64_b128x128.*_nlogits_nbias_mask_nlse_ndropout_nqscale_nsink_.*_vllm\.cpp\[guard=1\]$",
                    fname,
                ):
                    flat_ops = re.findall(r"(?m)^\s*flat_(?:load|store)_\w+", isa)
                    self.assertEqual(
                        flat_ops,
                        [],
                        f"{fname}: D64 exact online-softmax emitted generic flat memory ops: {flat_ops[:4]}",
                    )
                    fn_chunks = re.split(r"(?m)^\s*\.type\s+", isa)[1:]
                    wmma64_blocks = [
                        len(re.findall(r"\bv_wmma_f32_16x16x32_bf16\b", fc)) // 64
                        for fc in fn_chunks
                    ]
                    nonzero_blocks = [b for b in wmma64_blocks if b > 0]
                    self.assertEqual(
                        nonzero_blocks,
                        [1, 1, 1],
                        f"{fname}: expected 1 exact online-softmax wmma64 loop block (Anchor-Max disabled) on "
                        f"unsplit, SplitPartial, and MainOffset entries, got {wmma64_blocks}",
                    )

            # 2. WMMA operand-WAR scan: every ds_load refill overlapping a prior v_wmma A/B
            #    source register is preceded by a sufficient depctr_va_vdst wait. On every
            #    explicit full-drain / RAW-fence class (all P16 tiles, linear soft-cap, linear
            #    spilling D128 M128 [P16 + P>=64 sink/ALiBi], unmasked linear D64 M128 [P!=128],
            #    and unmasked linear D64 M64), enforce strict depctr_va_vdst(0)-only retirement
            #    so counted depctr_va_vdst(N>0) refills fail.
            self.assertIsNotNone(war_scan, f"{fname}: missing overlapped WAR scan result")
            (
                strict_va0,
                wmma_cnt,
                protected_cnt,
                hazards,
                stripped_hazard_cnt,
                downgraded_hazard_cnt,
            ) = war_scan
            self.assertGreater(wmma_cnt, 0, fname)
            self.assertGreater(
                protected_cnt,
                0,
                f"{fname}: expected scanner to observe protected WMMA/ds_load overlaps",
            )
            self.assertEqual(
                hazards,
                [],
                f"{fname}: unguarded WMMA operand WAR hazards (strict_va0={strict_va0}): {hazards[:5]}",
            )
            # Negative control on real ISA: stripping s_wait_alu must surface those overlaps.
            self.assertGreater(
                stripped_hazard_cnt,
                0,
                f"{fname}: stripping s_wait_alu failed to trigger WAR detector",
            )
            if strict_va0:
                # Strict negative control: downgrading depctr_va_vdst(0) to counted
                # depctr_va_vdst(1) on real ISA must trigger the strict va_vdst(0)-only scanner.
                self.assertGreater(
                    downgraded_hazard_cnt,
                    0,
                    f"{fname}: downgrading depctr_va_vdst(0) to (1) failed strict WAR detector",
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--compiler", default=None)
    parser.add_argument("--ck-root", required=True)
    parser.add_argument("--ck-build", default="")
    ns, rest = parser.parse_known_args()
    TestBatchPrefillFlagsAndIsa.compiler = ns.compiler or ""
    TestBatchPrefillFlagsAndIsa.compiler_explicit = ns.compiler is not None
    TestBatchPrefillFlagsAndIsa.ck_root = Path(ns.ck_root)
    TestBatchPrefillFlagsAndIsa.ck_build = (
        Path(ns.ck_build) if ns.ck_build else Path(ns.ck_root) / "build"
    )
    unittest.main(argv=[sys.argv[0]] + rest)
