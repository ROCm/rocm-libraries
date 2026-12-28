# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""
Shared fail-closed full-CFG WAVE_SCHED_MODE=2 hazard and LDS flush safety audit for
gfx1250 FMHA inline-ASM generators (Forward M128xN128/M128xN256 and Batch Prefill D64).
"""

from __future__ import annotations
import re
import textwrap
from typing import Dict, Optional, Tuple


def parse_vregs_for_audit(tok: str, bank: int) -> list[int]:
    raw = tok.strip().rstrip(",")
    if not raw:
        return []
    # Strip trailing instruction modifiers (e.g. "v18 offset:9408", "v[20:21] op_sel_hi:[0,1,1]").
    base = raw.split()[0]
    # Strip leading sign / abs / neg wrappers (e.g. "-v126", "|v126|", "-|v126|", "abs(v3)", "neg(v3)").
    changed = True
    while changed:
        changed = False
        if base.startswith("-"):
            base = base[1:]
            changed = True
        if base.startswith("|") and base.endswith("|"):
            base = base[1:-1]
            changed = True
        for fn in ("abs(", "neg("):
            if base.startswith(fn) and base.endswith(")"):
                base = base[len(fn) : -1]
                changed = True
    m = re.match(r"^v\[(\d+):(\d+)\]$", base)
    if m:
        lo, hi = int(m.group(1)), int(m.group(2))
        if hi < lo or hi >= 256:
            raise AssertionError(f"Out-of-range VGPR range in WSM=2 audit: {tok!r}")
        return [bank * 256 + r for r in range(lo, hi + 1)]
    m = re.match(r"^v(\d+)$", base)
    if m:
        r = int(m.group(1))
        if r >= 256:
            raise AssertionError(f"Out-of-range VGPR index in WSM=2 audit: {tok!r}")
        return [bank * 256 + r]
    # Fail closed on any VGPR-like operand that did not match (vcc/vcc_lo/vcc_hi are scalar condition masks).
    if re.match(r"^v(?:\d|\[)", base):
        raise AssertionError(f"Unparseable VGPR operand in WSM=2 audit: {tok!r}")
    return []


# Fail-closed vector opcode allow-lists for gfx1250 WSM=2 auditing.
# Any unlisted v_* or v_dual_* opcode raises AssertionError instead of silently falling through to
# a generic 1-cycle VALU (which would misclassify new TRANS/multi-cycle/special-operand vector ops).
_KNOWN_TRANS_OPS = frozenset({
    "v_exp_f32",
    "v_rcp_f32",
    "v_log_f32",
    "v_rsq_f32",
    "v_sqrt_f32",
    "v_sin_f32",
    "v_cos_f32",
})

_KNOWN_VOPD_OPS = frozenset({
    "v_dual_add_f32",
    "v_dual_add_nc_u32",
    "v_dual_cndmask_b32",
    "v_dual_fmaak_f32",
    "v_dual_fmamk_f32",
    "v_dual_lshlrev_b32",
    "v_dual_max_f32",
    "v_dual_max_num_f32",
    "v_dual_min_f32",
    "v_dual_min_num_f32",
    "v_dual_mov_b32",
    "v_dual_mul_f32",
    "v_dual_sub_f32",
    "v_dual_subrev_f32",
})

_KNOWN_CARRY_VALU_OPS = frozenset({
    "v_add_co_u32",
    "v_add_co_ci_u32",
    "v_sub_co_u32",
    "v_sub_co_ci_u32",
    "v_subrev_co_u32",
    "v_subrev_co_ci_u32",
})

_KNOWN_VALU_OPS = frozenset({
    "v_add_f32",
    "v_add_nc_u32",
    "v_and_b32",
    "v_bfe_u32",
    "v_cndmask_b32",
    "v_cvt_pk_bf16_f32",
    "v_cvt_pk_f16_f32",
    "v_fma_f32",
    "v_lshl_add_u32",
    "v_lshlrev_b32",
    "v_lshrrev_b32",
    "v_max3_num_f32",
    "v_max_i32",
    "v_max_num_f32",
    "v_min_i32",
    "v_min_num_f32",
    "v_mov_b32",
    "v_mul_f32",
    "v_mul_lo_u32",
    "v_or_b32",
    "v_permlanex16_b32",
    "v_pk_add_f32",
    "v_pk_fma_f32",
    "v_pk_mul_f32",
    "v_sub_f32",
    "v_sub_nc_u32",
    "v_subrev_nc_u32",
    "v_xor_b32",
})

_V_CMP_OP_RE = re.compile(
    r"^v_cmp_(?:eq|neq|lt|le|gt|ge|lg|o|u|nge|nlg|ngt|nle|neq|nlt)_(?:f32|i32|u32)(?:_e32|_e64)?$"
)


def _strip_vop_encoding_suffix(op: str) -> str:
    if op.endswith(("_e32", "_e64")):
        return op[:-4]
    return op


# gfx1250 WAVE_SCHED_MODE=2 minimum spacing thresholds under the concurrent-issue lower-bound
# model: age = max(wmma_cycles, other_cycles) with WMMA=8c (16x16x32 b16), TRANS=4c, VALU/DS=1c,
# SALU/TDM=0c, EXCEPT WAR:WMMA->VALU and WAR:WMMA->TRANS use intervening non-WMMA cycles
# (other_cycles) when wmma_cycles < 16 (no second intervening WMMA) so 0c/1c overwrites on the
# concurrent non-WMMA pipe are never masked behind WMMA's own 8c issue cost (for default >=16c
# floors both metrics are equivalent; relaxed <16c BP overrides rely on other_cycles). Because a
# wave may co-execute VALU/TRANS under its own WMMA, taking max() for all other rules prevents
# additive over-counting of overlapping VALUs. Thresholds are conservative schedule audit bounds
# for gfx1250 WSM=2 spacing (WMMA dst/acc >= 16-24c, TRANS >= 8c, VALU->DS >= 8c, DS src-read
# WAR >= 8c); DS-load RAW/RAW_ACC dependencies are never waived by issue distance and must be
# explicitly retired by FIFO s_wait_dscnt.
WSM2_MIN_RULES: dict[str, int] = {
    "RAW:WMMA->VALU": 24,
    "RAW:WMMA->TRANS": 24,
    "RAW:TRANS->VALU": 8,
    "RAW:VALU->TRANS": 1,
    "RAW:VALU->VALU": 1,
    "RAW:VALU->WMMA": 8,
    "RAW:VALU->DS": 8,
    "RAW_ACC:VALU->WMMA": 16,
    "RAW_ACC:WMMA->WMMA": 16,
    "RAW_ACC:TRANS->WMMA": 16,
    "WAR:WMMA->VALU": 16,
    "WAR:WMMA->TRANS": 16,
    "WAR:WMMA->DS": 16,
    "WAR:WMMA->WMMA": 16,
    "WAR:VALU->VALU": 1,
    "WAR:VALU->TRANS": 1,
    "WAR:VALU->WMMA": 1,
    "WAR:VALU->DS": 1,
    "WAR:TRANS->VALU": 8,
    "WAR:TRANS->TRANS": 8,
    "WAR:TRANS->WMMA": 8,
    "WAR:DS->VALU": 8,
    "WAR:DS->WMMA": 8,
    "WAR:VMEM->WMMA": 16,
    "WAW:WMMA->WMMA": 16,
    "WAW:WMMA->VALU": 16,
    "WAW:WMMA->TRANS": 16,
    "WAW:TRANS->VALU": 8,
    "WAW:TRANS->WMMA": 8,
    "WAW:VALU->WMMA": 8,
    "WAW:VALU->TRANS": 1,
    "WAW:VALU->VALU": 1,
    "WAW:VALU->DS": 8,
    "WAW:DS->DS": 1,
}


def format_wsm2_hazard_contract(rules: dict[str, int] = WSM2_MIN_RULES) -> str:
    """Render the exact WSM=2 hazard contract lines directly from WSM2_MIN_RULES."""
    groups = ("RAW", "RAW_ACC", "WAR", "WAW")
    lines: list[str] = []
    for grp in groups:
        items = [
            f"{k.split(':', 1)[1]}>={v}c"
            for k, v in rules.items()
            if k.startswith(grp + ":")
        ]
        if items:
            lines.append(
                textwrap.fill(
                    ", ".join(items),
                    width=100,
                    initial_indent=f"// - {grp}: ",
                    subsequent_indent="//   ",
                    break_long_words=False,
                    break_on_hyphens=False,
                )
            )
    lines.append(
        textwrap.fill(
            "any unwaited RAW/RAW_ACC from DS load fails closed regardless of issue distance "
            "(requires FIFO s_wait_dscnt)",
            width=100,
            initial_indent="// - DS_LOAD_RAW: ",
            subsequent_indent="//   ",
            break_long_words=False,
            break_on_hyphens=False,
        )
    )
    return "\n".join(lines)


def audit_wsm2_hazards(
    asm_body: str,
    quiet: bool = False,
    name: str = "M128xN128",
    *,
    kernel_tag: str | None = None,
    min_rules_override: dict[str, int] | None = None,
) -> dict[str, int]:
    """Full-CFG fixpoint RAW/WAR/WAW audit across all WAVE_SCHED_MODE=2 regions.

    - Splits basic blocks both at labels and immediately after every branch instruction so
      taken mid-block branches are never credited with skipped instructions.
    - Tracks producers/readers across BOTH WSM=0 and WSM=2 so mode-0 producers read after
      switching to WSM=2 are audited rather than silently skipped.
    - Propagates per-(physical_vgpr, op_kind) 2-tuple ages (wmma_cycles, other_cycles) to a
      CFG fixpoint and checks age = max(wmma_cycles, other_cycles), EXCEPT WAR:WMMA->VALU and
      WAR:WMMA->TRANS check other_cycles when wmma_cycles < 16 (no second WMMA intervened) so
      concurrent-pipe 0c/1c overwrites are not masked by WMMA's 8c issue slot.
    - Models wait granularity:
        * s_wait_alu depctr_va_vdst(0) clears WMMA/VALU/TRANS write ages only (not DS reads).
        * s_wait_alu depctr_vm_vsrc(0) clears DS/VMEM read ages.
        * s_wait_alu scalar waits (e.g. depctr_va_sdst(0)) do NOT clear VGPR ages.
        * s_wait_dscnt N retires only DS writes/reads with at least N newer DS ops behind them
          in the per-wave FIFO (partial waits keep the newest N DS ops in flight).
        * unrecognized s_wait_alu / s_wait_dscnt forms fail closed.
        * s_barrier_wait does NOT clear ALU dependency ages.
    - Fails closed on any observed WSM=2 RAW/RAW_ACC/WAR/WAW dependency kind missing from
      WSM2_MIN_RULES.
    """
    if kernel_tag is not None:
        name = kernel_tag
    rules = dict(WSM2_MIN_RULES)
    if min_rules_override:
        rules.update(min_rules_override)
    raw_items: list[tuple[str, str]] = []
    for raw in asm_body.splitlines():
        ln = raw.strip()
        if not ln or ln.startswith("//") or ln.startswith("@"):
            continue
        if ln.endswith(":"):
            raw_items.append(("LBL", ln[:-1]))
        else:
            raw_items.append(("INS", ln))

    # Build basic blocks split at EVERY label AND immediately after EVERY branch instruction.
    blocks: dict[str, list[str]] = {}
    block_order: list[str] = []
    cur_lbl = "__entry__"
    cur: list[str] = []
    anon_id = 0

    def flush_block() -> None:
        nonlocal cur
        blocks[cur_lbl] = cur
        block_order.append(cur_lbl)
        cur = []

    for tag, val in raw_items:
        if tag == "LBL":
            if cur or cur_lbl not in blocks:
                flush_block()
            cur_lbl = val
            if cur_lbl in blocks:
                raise AssertionError(f"Duplicate label in {name} ASM: {cur_lbl}")
        else:
            cur.append(val)
            if re.match(r"^s_(?:c)?branch", val):
                flush_block()
                anon_id += 1
                cur_lbl = f"__post_br_{anon_id}__"
    flush_block()

    succs: dict[str, list[tuple[str, str]]] = {}
    for bi, lbl in enumerate(block_order):
        ins = blocks[lbl]
        outs: list[tuple[str, str]] = []
        uncond = False
        if ins:
            last = ins[-1]
            m = re.match(r"^s_branch\s+(\.L_\w+)", last)
            if m:
                outs.append(("U", m.group(1)))
                uncond = True
            else:
                mc = re.match(r"^s_cbranch_(scc[01])\s+(\.L_\w+)", last)
                if mc:
                    outs.append((mc.group(1), mc.group(2)))
                else:
                    mc_other = re.match(r"^s_cbranch_\w+\s+(\.L_\w+)", last)
                    if mc_other:
                        outs.append(("C", mc_other.group(1)))
        if not uncond and bi + 1 < len(block_order):
            outs.append(("F", block_order[bi + 1]))
        succs[lbl] = outs

    # Sound context sensitivity for pure constant dispatch tags (e.g. out-of-line helper return tags):
    # track an SGPR sK iff:
    #   1. sK is compared against an immediate right before a conditional s_cbranch_scc{0,1},
    #   2. EVERY mention of sK across the entire kernel (including inside any s[lo:hi] range) is
    #      either `s_mov_b32 sK, <imm>` or `s_cmp_{eq,lt,ge,gt,le,lg}_u32 sK, <imm>`, and
    #   3. sK is assigned >= 2 distinct immediate values (a multi-caller dispatch/return tag).
    # State splitting is restricted to blocks where sK is backward-live so mainloop state space is
    # unaffected, and branch pruning only evaluates `s_cmp_*_u32` immediately preceding `s_cbranch_scc*`
    # (no intervening instruction can clobber scc).
    tag_mov_re = re.compile(r"^s_mov_b32\s+(s\d+),\s*(0x[0-9a-fA-F]+|\d+)$")
    tag_cmp_re = re.compile(
        r"^s_cmp_(eq|lt|ge|gt|le|lg)_u32\s+(s\d+),\s*(0x[0-9a-fA-F]+|\d+)$"
    )
    sreg_single_re = re.compile(r"\bs(\d+)\b")
    sreg_range_re = re.compile(r"\bs\[(\d+):(\d+)\]")

    cand_tags: set[str] = set()
    for lbl in block_order:
        ins = blocks[lbl]
        if len(ins) >= 2 and ins[-1].startswith("s_cbranch_scc"):
            mc = tag_cmp_re.match(ins[-2])
            if mc:
                cand_tags.add(mc.group(2))
    tag_sregs: list[str] = []
    for sr in sorted(cand_tags):
        snum = int(sr[1:])
        is_pure = True
        imm_vals: set[int] = set()
        for lbl in block_order:
            for ln in blocks[lbl]:
                mentioned = any(
                    int(m.group(1)) == snum for m in sreg_single_re.finditer(ln)
                ) or any(
                    int(m.group(1)) <= snum <= int(m.group(2))
                    for m in sreg_range_re.finditer(ln)
                )
                if not mentioned:
                    continue
                mm = tag_mov_re.match(ln)
                if mm and mm.group(1) == sr:
                    imm_vals.add(int(mm.group(2), 0))
                    continue
                mc = tag_cmp_re.match(ln)
                if mc and mc.group(2) == sr:
                    continue
                is_pure = False
                break
            if not is_pure:
                break
        if is_pure and len(imm_vals) >= 2:
            tag_sregs.append(sr)

    tag_idx: dict[str, int] = {sr: i for i, sr in enumerate(tag_sregs)}
    # Backward liveness per tag SGPR: live_in[b] holds tag indices live on entry to block b.
    tag_live_in: dict[str, set[int]] = {lbl: set() for lbl in block_order}
    if tag_sregs:
        tag_use: dict[str, set[int]] = {}
        tag_def: dict[str, set[int]] = {}
        for lbl in block_order:
            u_set: set[int] = set()
            d_set: set[int] = set()
            for ln in blocks[lbl]:
                mm = tag_mov_re.match(ln)
                if mm and mm.group(1) in tag_idx:
                    d_set.add(tag_idx[mm.group(1)])
                    continue
                mc = tag_cmp_re.match(ln)
                if mc and mc.group(2) in tag_idx:
                    ti = tag_idx[mc.group(2)]
                    if ti not in d_set:
                        u_set.add(ti)
            tag_use[lbl] = u_set
            tag_def[lbl] = d_set
        lv_changed = True
        while lv_changed:
            lv_changed = False
            for lbl in reversed(block_order):
                out_lv: set[int] = set()
                for _, s in succs[lbl]:
                    out_lv |= tag_live_in[s]
                in_lv = tag_use[lbl] | (out_lv - tag_def[lbl])
                if in_lv != tag_live_in[lbl]:
                    tag_live_in[lbl] = in_lv
                    lv_changed = True

    def decode_inst(ln: str, msb: int):
        b_s0, b_s1, b_s2, b_d = (
            (msb >> 0) & 3,
            (msb >> 2) & 3,
            (msb >> 4) & 3,
            (msb >> 6) & 3,
        )
        if "::" in ln or ln.startswith("v_dual_"):
            halves = [h.strip() for h in ln.split("::")]
            if len(halves) != 2:
                raise AssertionError(
                    f"{name} WSM=2 audit malformed VOPD instruction: {ln!r}"
                )
            if not (b_s0 == b_s1 == b_s2 == b_d):
                raise AssertionError(
                    f"{name} WSM=2 audit VOPD requires uniform bank MSB ({hex(msb)}): {ln!r}"
                )
            w_all: list[int] = []
            r_all: list[int] = []
            for half in halves:
                h_parts = half.split(None, 1)
                h_op = h_parts[0]
                if h_op not in _KNOWN_VOPD_OPS or len(h_parts) < 2:
                    raise AssertionError(
                        f"{name} WSM=2 audit unrecognized VOPD half {half!r} in {ln!r}"
                    )
                h_op_str = re.sub(
                    r"\s+(?:op_sel\w*|offset|neg_\w+|mul|th)\s*:\S*|\s+clamp\b",
                    "",
                    h_parts[1],
                )
                h_ops = [x.strip() for x in h_op_str.split(",")]
                if len(h_ops) < 2:
                    raise AssertionError(
                        f"{name} WSM=2 audit VOPD half missing operands {half!r} in {ln!r}"
                    )
                w_all.extend(parse_vregs_for_audit(h_ops[0], b_d))
                for idx, tok in enumerate(h_ops[1:]):
                    r_all.extend(
                        parse_vregs_for_audit(
                            tok, (b_s0, b_s1, b_s2)[idx] if idx < 3 else b_s0
                        )
                    )
            return ("VALU", 0, 1, w_all, r_all, [])
        parts = ln.split(None, 1)
        op = parts[0]
        if len(parts) > 1:
            # Strip trailing modifiers (e.g. op_sel_hi:[0,1,1], offset:9408, clamp) before splitting operands on commas.
            op_str = re.sub(
                r"\s+(?:op_sel\w*|offset|neg_\w+|mul|th)\s*:\S*|\s+clamp\b",
                "",
                parts[1],
            )
            ops = [x.strip() for x in op_str.split(",")]
        else:
            ops = []
        # Known VGPR-free scalar / barrier / TDM instructions.
        if op.startswith("s_") or op in ("tensor_load_to_lds", "tensor_store_from_lds"):
            return None
        if op.startswith("v_wmma_"):
            return (
                "WMMA",
                8,
                0,
                parse_vregs_for_audit(ops[0], b_d),
                parse_vregs_for_audit(ops[1], b_s0)
                + parse_vregs_for_audit(ops[2], b_s1),
                parse_vregs_for_audit(ops[3], b_s2),
            )
        base_op = _strip_vop_encoding_suffix(op)
        if base_op in _KNOWN_TRANS_OPS:
            return (
                "TRANS",
                0,
                4,
                parse_vregs_for_audit(ops[0], b_d),
                parse_vregs_for_audit(ops[1], b_s0),
                [],
            )
        if op.startswith("v_"):
            if op == "v_nop":
                return ("VALU", 0, 1, [], [], [])
            if base_op in ("v_readfirstlane_b32", "v_readlane_b32"):
                return ("VALU", 0, 1, [], parse_vregs_for_audit(ops[1], b_s0), [])
            if _V_CMP_OP_RE.match(op):
                r: list[int] = []
                for idx, tok in enumerate(ops[1:]):
                    r.extend(
                        parse_vregs_for_audit(
                            tok, (b_s0, b_s1, b_s2)[idx] if idx < 3 else 0
                        )
                    )
                return ("VALU", 0, 1, [], r, [])
            if base_op in _KNOWN_CARRY_VALU_OPS:
                # ops[0] = vdst, ops[1] = scalar carry-out (vcc_lo / sK), ops[2:] = src0, src1, [src2]
                if len(ops) < 4 or parse_vregs_for_audit(ops[1], b_d):
                    raise AssertionError(
                        f"{name} WSM=2 audit unexpected carry-out operand in {ln!r}"
                    )
                r: list[int] = []
                for idx, tok in enumerate(ops[2:]):
                    r.extend(
                        parse_vregs_for_audit(
                            tok, (b_s0, b_s1, b_s2)[idx] if idx < 3 else 0
                        )
                    )
                return ("VALU", 0, 1, parse_vregs_for_audit(ops[0], b_d), r, [])
            if base_op in _KNOWN_VALU_OPS:
                r: list[int] = []
                for idx, tok in enumerate(ops[1:]):
                    r.extend(
                        parse_vregs_for_audit(
                            tok, (b_s0, b_s1, b_s2)[idx] if idx < 3 else 0
                        )
                    )
                return ("VALU", 0, 1, parse_vregs_for_audit(ops[0], b_d), r, [])
            raise AssertionError(
                f"{name} WSM=2 audit unrecognized vector instruction: {ln!r}"
            )
        if op.startswith("ds_load"):
            return (
                "DS",
                0,
                1,
                parse_vregs_for_audit(ops[0], b_d),
                parse_vregs_for_audit(ops[1], b_s0),
                [],
            )
        if op.startswith("ds_store") or op.startswith("ds_or"):
            return (
                "DS",
                0,
                1,
                [],
                parse_vregs_for_audit(ops[0], b_s0)
                + parse_vregs_for_audit(ops[1], b_s1),
                [],
            )
        if op.startswith("global_store"):
            return (
                "VMEM",
                0,
                1,
                [],
                parse_vregs_for_audit(ops[0], b_s0)
                + parse_vregs_for_audit(ops[1], b_s1),
                [],
            )
        raise AssertionError(
            f"{name} WSM=2 audit unrecognized instruction: {ln!r}"
        )

    # Full-CFG worklist fixpoint on minimum cycle ages (capped at HORIZON=256 cycles).
    # Maps are indexed as vr -> {op_kind: (wmma_cycles, other_cycles)} for O(1) per-VGPR lookup.
    # State is keyed by (block_label, wsm, msb) so shared subroutines entered under different
    # s_set_vgpr_msb banks are audited independently in EVERY reachable bank.
    HORIZON = 256
    DS_HORIZON = 64
    AgeMap = Dict[int, Dict[str, Tuple[int, int]]]
    DsPosMap = Dict[int, int]
    TagState = Tuple[Optional[int], ...]
    init_tags: TagState = tuple(None for _ in tag_sregs)
    in_state: dict[
        tuple[str, int, int, TagState], tuple[AgeMap, AgeMap, DsPosMap, DsPosMap]
    ] = {("__entry__", 0, 0, init_tags): ({}, {}, {}, {})}
    work: list[tuple[str, int, int, TagState]] = [("__entry__", 0, 0, init_tags)]
    in_work: set[tuple[str, int, int, TagState]] = {("__entry__", 0, 0, init_tags)}
    mins: dict[str, int] = {}
    worst: dict[str, tuple[str, int, str]] = {}

    def clone_map(src: AgeMap) -> AgeMap:
        return {vr: dict(km) for vr, km in src.items()}

    def filter_kinds(src: AgeMap, drop_kinds: tuple[str, ...]) -> AgeMap:
        out: AgeMap = {}
        for vr, km in src.items():
            nkm = {k: v for k, v in km.items() if k not in drop_kinds}
            if nkm:
                out[vr] = nkm
        return out

    def advance_map(
        src: AgeMap, dw: int, do: int, keep_kinds: tuple[str, ...] = ()
    ) -> AgeMap:
        out: AgeMap = {}
        for vr, km in src.items():
            nkm = {}
            for k, (wc, oc) in km.items():
                nwc = wc + dw
                noc = oc + do
                if k in keep_kinds:
                    nkm[k] = (
                        nwc if nwc < HORIZON else HORIZON,
                        noc if noc < HORIZON else HORIZON,
                    )
                elif (nwc if nwc >= noc else noc) < HORIZON:
                    nkm[k] = (nwc, noc)
            if nkm:
                out[vr] = nkm
        return out

    def record_min(key: str, dist: int, blk: str, vr: int, line: str) -> None:
        if key not in mins or dist < mins[key]:
            mins[key] = dist
            worst[key] = (blk, vr, line)

    while work:
        b, wsm, msb, tags = work.pop(0)
        in_work.discard((b, wsm, msb, tags))
        w_in, r_in, dsw_in, dsr_in = in_state[(b, wsm, msb, tags)]
        w_ages = clone_map(w_in)
        r_ages = clone_map(r_in)
        ds_w_pos = dict(dsw_in)
        ds_r_pos = dict(dsr_in)
        cur_tags = list(tags)
        for ln in blocks[b]:
            m = re.match(
                r"^s_setreg_imm32_b32 hwreg\(HW_REG_WAVE_SCHED_MODE, 0, 2\), (\d+)", ln
            )
            if m:
                wsm = int(m.group(1))
                continue
            m = re.match(r"^s_set_vgpr_msb\s+(0x[0-9a-fA-F]+|\d+)", ln)
            if m:
                msb = int(m.group(1), 0)
                continue
            if tag_sregs:
                mm = tag_mov_re.match(ln)
                if mm and mm.group(1) in tag_idx:
                    cur_tags[tag_idx[mm.group(1)]] = int(mm.group(2), 0)
            if ln.startswith("s_wait_alu"):
                handled = False
                if "depctr_va_vdst(0)" in ln:
                    w_ages = filter_kinds(w_ages, ("WMMA", "VALU", "TRANS"))
                    handled = True
                if "depctr_vm_vsrc(0)" in ln:
                    r_ages = filter_kinds(r_ages, ("DS", "VMEM"))
                    ds_r_pos.clear()
                    handled = True
                if any(
                    tok in ln
                    for tok in (
                        "depctr_va_sdst(0)",
                        "depctr_sa_sdst(0)",
                        "depctr_va_scc(0)",
                        "depctr_va_vcc(0)",
                        "depctr_va_exec(0)",
                    )
                ):
                    handled = True
                if not handled:
                    raise AssertionError(
                        f"{name} WSM=2 audit unrecognized s_wait_alu: {ln!r}"
                    )
                continue
            if ln.startswith("s_wait_dscnt"):
                m = re.match(r"^s_wait_dscnt\s+(0x[0-9a-fA-F]+|\d+)$", ln)
                if not m:
                    raise AssertionError(
                        f"{name} WSM=2 audit unparseable s_wait_dscnt: {ln!r}"
                    )
                wait_n = int(m.group(1), 0)
                for vr in [v for v, pos in ds_w_pos.items() if pos >= wait_n]:
                    del ds_w_pos[vr]
                    km = w_ages.get(vr)
                    if km and "DS" in km:
                        del km["DS"]
                        if not km:
                            del w_ages[vr]
                for vr in [v for v, pos in ds_r_pos.items() if pos >= wait_n]:
                    del ds_r_pos[vr]
                    km = r_ages.get(vr)
                    if km and "DS" in km:
                        del km["DS"]
                        if not km:
                            del r_ages[vr]
                continue
            info = decode_inst(ln, msb)
            if info is None:
                continue
            kind, wcost, ocost, w, r, r_acc = info
            if wsm == 2:
                for vr in r:
                    km = w_ages.get(vr)
                    if km:
                        for wk, (wc, oc) in km.items():
                            dist = wc if wc >= oc else oc
                            if wk == "DS":
                                raise AssertionError(
                                    f"{name} WSM=2 unwaited DS load RAW:DS->{kind} on v{vr} "
                                    f"(age={dist}c, dscnt_pos={ds_w_pos.get(vr)}) in {b}: {ln}"
                                )
                            record_min(f"RAW:{wk}->{kind}", dist, b, vr, ln)
                for vr in r_acc:
                    km = w_ages.get(vr)
                    if km:
                        for wk, (wc, oc) in km.items():
                            dist = wc if wc >= oc else oc
                            if wk == "DS":
                                raise AssertionError(
                                    f"{name} WSM=2 unwaited DS load RAW_ACC:DS->{kind} on v{vr} "
                                    f"(age={dist}c, dscnt_pos={ds_w_pos.get(vr)}) in {b}: {ln}"
                                )
                            record_min(f"RAW_ACC:{wk}->{kind}", dist, b, vr, ln)
                for vr in w:
                    rkm = r_ages.get(vr)
                    if rkm:
                        for rk, (wc, oc) in rkm.items():
                            # When no second WMMA intervened (wc < 16), a VALU/TRANS issues on
                            # the non-WMMA pipe concurrently with WMMA operand reads rather than
                            # waiting for WMMA's 8c issue slot; use intervening non-WMMA cycles
                            # (oc) so 0c/1c WAR hazards are not masked behind WMMA's own 8c wcost.
                            war_dist = (
                                oc
                                if (rk == "WMMA" and kind in ("VALU", "TRANS") and wc < 16)
                                else (wc if wc >= oc else oc)
                            )
                            record_min(f"WAR:{rk}->{kind}", war_dist, b, vr, ln)
                    wkm = w_ages.get(vr)
                    if wkm:
                        for wk, (wc, oc) in wkm.items():
                            record_min(
                                f"WAW:{wk}->{kind}", wc if wc >= oc else oc, b, vr, ln
                            )
            # Advance all ages (pruning non-DS beyond HORIZON; DS writes persist until retired by
            # FIFO s_wait_dscnt) and record current op in BOTH WSM=0 and WSM=2.
            w_ages = advance_map(w_ages, wcost, ocost, keep_kinds=("DS",))
            r_ages = advance_map(r_ages, wcost, ocost)
            if kind == "DS":
                ds_w_pos = {
                    vr: (pos + 1 if pos + 1 < DS_HORIZON else DS_HORIZON)
                    for vr, pos in ds_w_pos.items()
                    if "DS" in w_ages.get(vr, ())
                }
                ds_r_pos = {
                    vr: (pos + 1 if pos + 1 < DS_HORIZON else DS_HORIZON)
                    for vr, pos in ds_r_pos.items()
                    if "DS" in r_ages.get(vr, ())
                }
                for vr in w:
                    ds_w_pos[vr] = 0
                for vr in r:
                    ds_r_pos[vr] = 0
            for vr in w:
                w_ages.setdefault(vr, {})[kind] = (wcost, ocost)
            for vr in r + r_acc:
                r_ages.setdefault(vr, {})[kind] = (wcost, ocost)

        branch_scc: Optional[bool] = None
        if (
            tag_sregs
            and len(blocks[b]) >= 2
            and blocks[b][-1].startswith("s_cbranch_scc")
        ):
            mc = tag_cmp_re.match(blocks[b][-2])
            if mc and mc.group(2) in tag_idx:
                tv = cur_tags[tag_idx[mc.group(2)]]
                if tv is not None:
                    cmp_op = mc.group(1)
                    imm = int(mc.group(3), 0)
                    if cmp_op == "eq":
                        branch_scc = tv == imm
                    elif cmp_op == "lt":
                        branch_scc = tv < imm
                    elif cmp_op == "ge":
                        branch_scc = tv >= imm
                    elif cmp_op == "gt":
                        branch_scc = tv > imm
                    elif cmp_op == "le":
                        branch_scc = tv <= imm
                    elif cmp_op == "lg":
                        branch_scc = tv != imm

        cond_kinds = [ek for ek, _ in succs[b] if ek in ("scc0", "scc1")]
        for edge_kind, s in succs[b]:
            if branch_scc is not None:
                if edge_kind == "scc1" and not branch_scc:
                    continue
                if edge_kind == "scc0" and branch_scc:
                    continue
                if edge_kind == "F" and cond_kinds:
                    if (cond_kinds[0] == "scc1" and branch_scc) or (
                        cond_kinds[0] == "scc0" and not branch_scc
                    ):
                        continue
            s_live = tag_live_in[s]
            next_tags = tuple(
                cur_tags[i] if i in s_live else None for i in range(len(tag_sregs))
            )
            sk = (s, wsm, msb, next_tags)
            if sk not in in_state:
                in_state[sk] = (
                    clone_map(w_ages),
                    clone_map(r_ages),
                    dict(ds_w_pos),
                    dict(ds_r_pos),
                )
                work.append(sk)
                in_work.add(sk)
            else:
                sw, sr, sdsw, sdsr = in_state[sk]
                changed = False
                for src_m, dst_m in ((w_ages, sw), (r_ages, sr)):
                    for vr, km in src_m.items():
                        dkm = dst_m.get(vr)
                        if dkm is None:
                            dst_m[vr] = dict(km)
                            changed = True
                        else:
                            for k, (wc, oc) in km.items():
                                cur_v = dkm.get(k)
                                if cur_v is None:
                                    dkm[k] = (wc, oc)
                                    changed = True
                                else:
                                    nwc = wc if wc < cur_v[0] else cur_v[0]
                                    noc = oc if oc < cur_v[1] else cur_v[1]
                                    if nwc != cur_v[0] or noc != cur_v[1]:
                                        dkm[k] = (nwc, noc)
                                        changed = True
                for src_p, dst_p in ((ds_w_pos, sdsw), (ds_r_pos, sdsr)):
                    for vr, pos in src_p.items():
                        cur_p = dst_p.get(vr)
                        if cur_p is None or pos < cur_p:
                            dst_p[vr] = pos
                            changed = True
                if changed and sk not in in_work:
                    work.append(sk)
                    in_work.add(sk)

    unruled = sorted(k for k in mins if k not in rules)
    if unruled:
        raise AssertionError(
            f"{name} WSM=2 unruled hazard kind(s) observed: { {k: (mins[k], worst[k]) for k in unruled} }"
        )
    for key, req in rules.items():
        if key in mins and mins[key] < req:
            raise AssertionError(
                f"{name} WSM=2 hazard violation {key}: min={mins[key]} < {req} cycles at {worst[key]}"
            )
    if not quiet:
        key_summary = ", ".join(
            f"{k}={mins[k]}c"
            for k in (
                "RAW:WMMA->VALU",
                "RAW:TRANS->VALU",
                "RAW:VALU->WMMA",
                "RAW_ACC:VALU->WMMA",
                "RAW_ACC:WMMA->WMMA",
                "WAR:WMMA->VALU",
                "WAR:WMMA->DS",
                "WAR:WMMA->WMMA",
            )
            if k in mins
        )
        print(
            f"  {name} WSM=2 full-CFG fixpoint hazard audit ({len(blocks)} blocks): {key_summary}"
        )
    return mins


def audit_lds_flush_safety(
    asm_body: str,
    smem_base_sreg: int,
    lds_bridge: int,
    bridge_size: int,
    tdm_ranges: tuple[tuple[str, int, int], ...],
    br_base_sreg: int | None = None,
    name: str = "M128xN128",
) -> list[int]:
    """Audit every tensor_store_from_lds for a preceding non-TDM ds_or_b32 flush + s_wait_dscnt 0.

    Symbolically tracks LDS byte offsets from the preceding workgroup barrier (s_barrier_wait -1)
    to each tensor_store_from_lds so a ds_or_b32 write-queue flush can never land on any TDM load
    or staging buffer (LDS_K / LDS_V / LDS_Q) that could overlap an in-flight tensor_load_to_lds.
    """
    lines = [
        raw.strip()
        for raw in asm_body.splitlines()
        if raw.strip()
        and not raw.strip().startswith("//")
        and not raw.strip().startswith("@")
    ]
    store_indices = [
        i for i, ln in enumerate(lines) if ln.startswith("tensor_store_from_lds")
    ]
    if not store_indices:
        raise AssertionError(f"{name} LDS flush audit found no tensor_store_from_lds")

    flush_offsets: list[int] = []
    for st_idx in store_indices:
        start_idx = st_idx - 1
        while start_idx >= 0:
            if lines[start_idx] == "s_barrier_wait -1":
                break
            start_idx -= 1
        if start_idx < 0:
            raise AssertionError(
                f"{name} LDS flush audit: tensor_store_from_lds at line {st_idx} has no preceding s_barrier_wait -1"
            )

        s_off: dict[str, int] = {f"s{smem_base_sreg}": 0}
        if br_base_sreg is not None:
            s_off[f"s{br_base_sreg}"] = lds_bridge
        v_off: dict[str, int] = {}
        v_imm: dict[str, int] = {}
        saw_flush = False
        saw_wait = False

        for ln in lines[start_idx + 1 : st_idx]:
            if ln.endswith(":"):
                if saw_flush:
                    raise AssertionError(
                        f"{name} LDS flush audit: label {ln!r} between ds_or_b32 and tensor_store_from_lds"
                    )
                continue
            m = re.match(
                r"^s_add(?:_co)?_u32\s+(s\d+),\s*(s\d+),\s*(0x[0-9a-fA-F]+|\d+)$", ln
            )
            if m:
                dst, src, imm = m.group(1), m.group(2), int(m.group(3), 0)
                if src in s_off:
                    s_off[dst] = s_off[src] + imm
                else:
                    s_off.pop(dst, None)
                continue
            m = re.match(r"^s_mov_b32\s+(s\d+),\s*(s\d+)$", ln)
            if m:
                dst, src = m.group(1), m.group(2)
                if src in s_off:
                    s_off[dst] = s_off[src]
                else:
                    s_off.pop(dst, None)
                continue
            m = re.match(r"^v_mov_b32\s+(v\d+),\s*(s\d+|0x[0-9a-fA-F]+|\d+)$", ln)
            if m:
                dst, src = m.group(1), m.group(2)
                if src in s_off:
                    v_off[dst] = s_off[src]
                    v_imm.pop(dst, None)
                elif src.startswith("s"):
                    v_off.pop(dst, None)
                    v_imm.pop(dst, None)
                else:
                    v_imm[dst] = int(src, 0)
                    v_off.pop(dst, None)
                continue
            m = re.match(
                r"^v_add_nc_u32\s+(v\d+),\s*(0x[0-9a-fA-F]+|\d+),\s*(s\d+)$", ln
            )
            if m:
                dst, imm, src = m.group(1), int(m.group(2), 0), m.group(3)
                if src in s_off:
                    v_off[dst] = s_off[src] + imm
                else:
                    v_off.pop(dst, None)
                v_imm.pop(dst, None)
                continue
            m = re.match(
                r"^v_add_nc_u32\s+(v\d+),\s*(s\d+),\s*(0x[0-9a-fA-F]+|\d+)$", ln
            )
            if m:
                dst, src, imm = m.group(1), m.group(2), int(m.group(3), 0)
                if src in s_off:
                    v_off[dst] = s_off[src] + imm
                else:
                    v_off.pop(dst, None)
                v_imm.pop(dst, None)
                continue
            m = re.match(
                r"^ds_or_b32\s+(v\d+),\s*(v\d+)(?:\s+offset:(0x[0-9a-fA-F]+|\d+))?$", ln
            )
            if m:
                vaddr, vzero = m.group(1), m.group(2)
                imm_off = int(m.group(3), 0) if m.group(3) else 0
                if v_imm.get(vzero) != 0:
                    raise AssertionError(
                        f"{name} LDS flush audit: ds_or_b32 zero operand {vzero} not proven 0 in {ln!r}"
                    )
                if vaddr not in v_off:
                    raise AssertionError(
                        f"{name} LDS flush audit: ds_or_b32 address {vaddr} not statically resolved in {ln!r}"
                    )
                flush_off = v_off[vaddr] + imm_off
                if (flush_off & 3) != 0:
                    raise AssertionError(
                        f"{name} LDS flush audit: unaligned flush offset {flush_off}"
                    )
                for rname, rlo, rhi in tdm_ranges:
                    if not (flush_off + 4 <= rlo or flush_off >= rhi):
                        raise AssertionError(
                            f"{name} LDS flush audit: ds_or_b32 flush address [{flush_off}, {flush_off + 4}) "
                            f"overlaps TDM region {rname} [{rlo}, {rhi})"
                        )
                if not (
                    lds_bridge <= flush_off
                    and flush_off + 4 <= lds_bridge + bridge_size
                ):
                    raise AssertionError(
                        f"{name} LDS flush audit: ds_or_b32 flush address [{flush_off}, {flush_off + 4}) "
                        f"outside non-TDM bridge [{lds_bridge}, {lds_bridge + bridge_size})"
                    )
                flush_offsets.append(flush_off)
                saw_flush = True
                saw_wait = False
                continue
            if ln.startswith("ds_store"):
                # Any LDS store emitted after ds_or_b32/s_wait_dscnt invalidates the prior flush.
                saw_flush = False
                saw_wait = False
                continue
            m = re.match(r"^s_wait_dscnt\s+(0x[0-9a-fA-F]+|\d+)$", ln)
            if m and saw_flush and int(m.group(1), 0) == 0:
                saw_wait = True
                continue
            m = re.match(r"^(?:s_|v_readfirstlane)\S+\s+(s\d+),", ln)
            if m:
                s_off.pop(m.group(1), None)
            m = re.match(r"^(?:v_|ds_load)\S+\s+(v\d+),", ln)
            if m:
                v_off.pop(m.group(1), None)
                v_imm.pop(m.group(1), None)

        if not saw_flush or not saw_wait:
            raise AssertionError(
                f"{name} LDS flush audit: tensor_store_from_lds missing ds_or_b32 + s_wait_dscnt 0x0 "
                f"(saw_flush={saw_flush}, saw_wait={saw_wait})"
            )
    return flush_offsets


