#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Memory-model checks: every construct of tests/mm/mm.jitkc compiled with jitkc on the target
classes it matters for; asserts the LLVM IR / ISA it must produce, and the diagnostics of the refused
forms. CPU only.

  python3 tests/mm/check_mm.py <build-dir>
"""
import json
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "tools"))
import jitkc_ctypes  # noqa: E402

DESC = os.path.join(HERE, "mm.jitkcd.json")

# (case, target, expected): expected is {"ll": [...], "pre_ll": [...], "s": [...], "not_s": [...]} for a compile
# that must succeed, or {"diag": [...]} for one that must be refused with a diagnostic containing every string.
# "ll" is the optimized LLVM IR; "pre_ll" is the IR as jitkc emits it, before O3 (JITKC_LLVM_PREOPT), for
# forms LLVM's optimizer canonicalizes (LLVM 24 turns an atomicrmw sub of a constant into an atomicrmw add of
# its negation, and folds fcmp uno into the fcmp ord of the same operands). In "ll", %IGNORE_DENORMAL% is the
# float-atomic denormal metadata kind of the LLVM that compiled the case (LLVM 24 renamed it).
CASES = [
    (
        "rmw_all",
        "gfx942",
        {
            "ll": [
                "atomicrmw add ptr addrspace(1)",
                "atomicrmw umin",
                "atomicrmw umax",
                "atomicrmw xchg",
                "atomicrmw and",
                "atomicrmw or",
                "atomicrmw xor",
                "atomicrmw max",
                "atomicrmw min",
                'syncscope("agent") acq_rel',
                "i64 5 seq_cst",
            ],
            "pre_ll": ["atomicrmw sub ptr addrspace(1)"],
        },
    ),
    # gfx11 keeps add / xchg native; LLVM expands the other agent-scope ops on possibly fine-grained memory to
    # CAS loops unless the op says no_fine_grained (rmw_md)
    (
        "rmw_all",
        "gfx1151",
        {
            "s": [
                "global_atomic_add_u32",
                "global_atomic_swap_b32",
                "global_atomic_add_u64",
            ]
        },
    ),
    (
        "rmw_md",
        "gfx1151",
        {
            "s": [
                "global_atomic_min_u32",
                "global_atomic_max_i32",
                "global_atomic_xor_b32",
            ],
            "not_s": ["cmpswap"],
        },
    ),
    # fp32 atomic add becomes the hardware instruction with !amdgpu.no.fine.grained.memory (not a CAS loop)
    (
        "fadd_native",
        "gfx90a",
        {
            "ll": [
                "!amdgpu.no.fine.grained.memory",
                "!amdgpu.no.remote.memory",
                "!%IGNORE_DENORMAL%",
            ],
            "s": ["global_atomic_add_f32"],
            "not_s": ["cmpswap"],
        },
    ),
    ("fadd_native", "gfx1151", {"s": ["global_atomic_add_f32"], "not_s": ["cmpswap"]}),
    ("fadd_native", "gfx942", {"s": ["global_atomic_add_f32"], "not_s": ["cmpswap"]}),
    ("fadd_plain", "gfx90a", {"s": ["global_atomic_cmpswap"]}),
    (
        "fmax_native",
        "gfx1151",
        {"s": ["global_atomic_max_f32", "global_atomic_min_f32"]},
    ),
    ("pk_f16", "gfx942", {"s": ["global_atomic_pk_add_f16"], "not_s": ["cmpswap"]}),
    ("pk_f16", "gfx90a", {"s": ["global_atomic_pk_add_f16"], "not_s": ["cmpswap"]}),
    ("pk_f16", "gfx1201", {"s": ["global_atomic_pk_add_f16"], "not_s": ["cmpswap"]}),
    ("pk_bf16", "gfx950", {"s": ["global_atomic_pk_add_bf16"], "not_s": ["cmpswap"]}),
    ("pk_bf16", "gfx90a", {"diag": ["has no packed atomic add instruction", "gfx942"]}),
    ("pk_f16", "gfx1151", {"diag": ["has no packed atomic add instruction"]}),
    (
        "pk_lds",
        "gfx950",
        {"s": ["ds_pk_add_rtn_f16", "ds_pk_add_rtn_bf16"], "not_s": ["ds_cmpst"]},
    ),
    ("pk_lds", "gfx90a", {"diag": ["in LDS", "has no packed atomic add instruction"]}),
    ("lds_atomics", "gfx1151", {"s": ["ds_add_rtn_u32", "ds_add_rtn_f32"]}),
    (
        "cas",
        "gfx942",
        {
            "ll": [
                "cmpxchg ptr addrspace(1)",
                'syncscope("agent") acq_rel acquire',
                "cmpxchg weak",
                'syncscope("workgroup") seq_cst monotonic',
            ],
            "s": ["global_atomic_cmpswap"],
        },
    ),
    (
        "fence",
        "gfx942",
        {
            "ll": [
                'fence syncscope("agent") release',
                'fence syncscope("workgroup") acquire',
                'fence syncscope("wavefront") acq_rel',
                "fence seq_cst",
                'fence syncscope("agent") acq_rel',
            ]
        },
    ),
    (
        "flags",
        "gfx942",
        {
            "ll": [
                "store atomic i32 1, ptr addrspace(1)",
                'syncscope("agent") release',
                "load atomic i32, ptr addrspace(1)",
                'syncscope("agent") acquire',
            ]
        },
    ),
    (
        "spin",
        "gfx942",
        {"ll": ["load atomic i32", 'syncscope("agent") acquire'], "s": ["s_cbranch"]},
    ),
    ("spin", "gfx1151", {"s": ["s_cbranch"]}),
    ("wait", "gfx942", {"s": ["s_waitcnt vmcnt(0)"]}),
    ("wait", "gfx1151", {"s": ["s_waitcnt vmcnt(0)", "s_waitcnt_vscnt null, 0"]}),
    (
        "wait",
        "gfx1201",
        {
            "s": [
                "s_wait_loadcnt 0x0",
                "s_wait_storecnt 0x0",
                "dscnt 0x0",
                "s_wait_kmcnt 0x0",
            ]
        },
    ),
    # an LDS count above KMCNT's 5 bits: dscnt takes it as is, kmcnt saturates (not cut to its low bits)
    (
        "wait_wide",
        "gfx1201",
        {
            "s": ["s_wait_dscnt 0x28", "s_wait_kmcnt 0x1f"],
            "not_s": ["s_wait_kmcnt 0x28"],
        },
    ),
    (
        "wait_wide",
        "gfx942",
        {"diag": ["lgkm = 40 is more than the lgkm counter holds on gfx942 (15)"]},
    ),
    # gfx1250 has gfx12's split counters except expcnt (and adds XCNT, which LLVM places itself)
    (
        "wait",
        "gfx1250",
        {
            "s": [
                "s_wait_loadcnt 0x0",
                "s_wait_storecnt 0x0",
                "dscnt 0x0",
                "s_wait_kmcnt 0x0",
            ],
            # no export counter on gfx1250: the exp wait emits nothing
            "not_s": ["s_waitcnt vmcnt", "s_waitcnt lgkmcnt", "s_wait_expcnt"],
        },
    ),
    ("lds_nowait", "gfx1151", {"s": ["s_barrier"]}),
    ("lds_nowait", "gfx1201", {"s": ["s_barrier", "s_wait_dscnt"]}),
    ("cluster", "gfx1250", {"ll": ['syncscope("cluster")']}),
    ("cluster", "gfx1151", {"diag": ["scope 'cluster' exists on gfx1250 only"]}),
    ("last_use", "gfx1201", {"ll": ["!amdgpu.last.use"]}),
    ("last_use", "gfx1151", {"diag": ["last_use", "gfx12 and gfx1250 only"]}),
    ("invariant", "gfx1151", {"ll": ["!invariant.load"]}),
    ("umin", "gfx1151", {"ll": ["@llvm.umin.i32", "@llvm.umax.i32"]}),
    ("nontemporal", "gfx942", {"ll": ["!nontemporal"], "s": [" nt"]}),
    ("facts", "gfx942", {"ll": ["range(i32 1, 4097)", "@llvm.assume"]}),
    # inline asm, pointer forms, shuffles, unordered compares, trunc, alias scopes
    (
        "asm",
        "gfx1151",
        {
            "ll": [
                'asm sideeffect "s_nop 1", ""',
                'asm sideeffect "", "~{memory}"',
                'asm "v_add_u32 $0, $1, $2"',
            ],
            "s": ["s_nop 1", "v_mov_b32"],
        },
    ),
    ("asm", "gfx942", {"s": ["s_nop 1"]}),
    ("asm_ptr", "gfx942", {"ll": ['asm "", "=s,0"(ptr addrspace(1)']}),
    ("shuffle", "gfx1151", {"ll": ["shufflevector <4 x float>"]}),
    ("fcmp", "gfx1151", {"pre_ll": ["fcmp one", "fcmp uno", "fcmp ord", "fcmp ult"]}),
    ("trunc", "gfx1151", {"s": ["cast %", " trunc"], "ll": ["and i32"]}),
    ("ptr_select", "gfx1151", {"ll": ["select i1"]}),
    ("ptrtoint32", "gfx942", {"ll": ["ptrtoint ptr addrspace(1)"]}),
    (
        "alias",
        "gfx942",
        {"ll": ["!alias.scope", "!noalias", "distinct !{", '!"tiles"', '!"A"']},
    ),
    ("bad_asm", "gfx1151", {"diag": ["v_bogus_instruction"]}),
    ("bad_shuffle", "gfx1151", {"diag": ["shuffle: mask lane 9 is outside -1..7"]}),
    ("bad_fcmp_int", "gfx1151", {"diag": ["fcmp uno: needs float operands"]}),
    ("bad_alias", "gfx1151", {"diag": ["jitkc.alias: expected an alias scope"]}),
    (
        "bad_fence_relaxed",
        "gfx1151",
        {"diag": ["fence: order must be acquire, release, acq_rel or seq_cst"]},
    ),
    (
        "bad_load_release",
        "gfx1151",
        {"diag": ["atomic load: order must be relaxed, acquire or seq_cst"]},
    ),
    (
        "bad_store_acquire",
        "gfx1151",
        {"diag": ["atomic store: order must be relaxed, release or seq_cst"]},
    ),
    (
        "bad_cas_fail",
        "gfx1151",
        {"diag": ["fail_order must be relaxed, acquire or seq_cst"]},
    ),
    ("bad_scope", "gfx1151", {"diag": ["unknown scope 'device'"]}),
    ("bad_md", "gfx1151", {"diag": ["ignore_denormal applies to float atomics only"]}),
    ("bad_type", "gfx1151", {"diag": ["atomic umax: needs an i32 or i64 value"]}),
    ("bad_vec_atomic", "gfx1151", {"diag": ["vec<f32,2> is not an atomic type"]}),
    ("bad_opt_key", "gfx1151", {"diag": ["unknown option 'ordr'"]}),
    ("bad_repeat", "gfx1151", {"diag": ["repeat_until", "not a device i1"]}),
    # s.setreg fields are allowed per target class (src/core/intrinsics.cpp kSetreg)
    (
        "setreg_mode24",
        "gfx1250",
        {"s": ["s_setreg_imm32_b32 hwreg(HW_REG_WAVE_MODE, 24, 1), 1"]},
    ),
    (
        "setreg_mode24",
        "gfx942",
        {"diag": ["may only write the hardware-register fields", "DX10_CLAMP"]},
    ),
    (
        "setreg_clamp",
        "gfx942",
        {"s": ["s_setreg_imm32_b32 hwreg(HW_REG_MODE, 8, 1), 0"]},
    ),
    (
        "setreg_clamp",
        "gfx1250",
        {
            "diag": [
                "may only write the hardware-register fields",
                "hwreg(HW_REG_MODE, 24, 1), on gfx1250",
            ]
        },
    ),
    ("setreg_clamp", "gfx1151", {"diag": ["llvm.amdgcn.s.setreg", "gfx1151"]}),
    # scalar data prefetch on gfx12 and gfx1250, per-lane global prefetch on gfx1250 only
    ("prefetch", "gfx1250", {"s": ["s_prefetch_data", "global_prefetch_b8"]}),
    ("prefetch", "gfx1201", {"s": ["s_prefetch_data"]}),
    ("prefetch", "gfx1151", {"diag": ["llvm.amdgcn.s.prefetch.data.p1", "gfx1151"]}),
    ("prefetch", "gfx950", {"diag": ["llvm.amdgcn.s.prefetch.data.p1", "gfx950"]}),
    # inline asm with several outputs: a struct return, one extractvalue per result; constraint checks
    (
        "asm_multi",
        "gfx942",
        {
            "ll": [
                'call { i32, i32 } asm sideeffect "v_mov_b32 $0, $3',
                '"=&v,=&v,v,v"',
                "extractvalue { i32, i32 }",
            ],
            "s": ["v_mov_b32"],
        },
    ),
    ("asm_multi", "gfx1151", {"s": ["v_mov_b32"]}),
    (
        "asm_multi_count",
        "gfx942",
        {"diag": ["asm: 1 output constraint(s) for 2 result type(s)"]},
    ),
    (
        "asm_multi_tied",
        "gfx942",
        {"diag": ["input #1 is tied to output 1 but is i32, not f32"]},
    ),
    (
        "asm_order",
        "gfx942",
        {"diag": ["an output constraint after an input or clobber"]},
    ),
    ("asm_inputs", "gfx942", {"diag": ["2 input constraint(s) for 1 argument(s)"]}),
]


def barrier_waits(s_text):
    """The s_waitcnt lines right before each s_barrier in the kernel body."""
    lines = [l.strip() for l in s_text.splitlines()]
    out = []
    for k, l in enumerate(lines):
        if l.startswith("s_barrier"):
            j, w = k - 1, []
            while j >= 0 and lines[j].startswith("s_wait"):
                w.append(lines[j])
                j -= 1
            out.append(" ".join(w))
    return out


FMF = re.compile(r"\b(fcmp)((?: (?:fast|reassoc|nnan|ninf|nsz|arcp|contract|afn))+) ")


def strip_fmf(ll):
    """The IR with fast-math flags dropped from fcmp ("fcmp contract one" reads "fcmp one"): every float op
    carries contract by default, and the cases check predicates, not flags."""
    return FMF.sub(r"\1 ", ll)


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    build = os.path.abspath(sys.argv[1])
    tmp = tempfile.mkdtemp(prefix="jitkc-mm-")
    bad = 0

    def compile_case(case, target, pre_opt=False):
        out = os.path.join(tmp, "%s.%s%s" % (case, target, ".pre" if pre_opt else ""))
        env = dict(os.environ, JITKC_LLVM_PREOPT="1") if pre_opt else None
        p = subprocess.run(
            [
                jitkc_ctypes.jitkc_path(build),
                "compile",
                DESC,
                "--target",
                target,
                "--knob",
                "case=" + case,
                "--emit",
                "bir,llvm,isa",
                "-o",
                out,
            ],
            capture_output=True,
            text=True,
            env=env,
        )
        j = json.loads(p.stdout)
        ll = strip_fmf(open(out + ".ll").read()) if j.get("ok") else ""
        s = open(out + ".s").read() if j.get("ok") else ""
        s += (
            open(out + ".bir").read() if j.get("ok") else ""
        )  # BIR text joins the ISA for "s" checks
        if j.get("ok"):
            j["llvm_major"] = int(
                json.load(open(out + ".json"))["compiler"]["llvm"].split(".")[0]
            )
        return j, ll, s

    def expand(names, j):
        kind = (
            "atomic.ignore.denormal.mode"
            if j.get("llvm_major", 0) >= 24
            else "amdgpu.ignore.denormal.mode"
        )
        return [n.replace("%IGNORE_DENORMAL%", kind) for n in names]

    for case, target, exp in CASES:
        j, ll, s = compile_case(case, target)
        pre_ll = compile_case(case, target, pre_opt=True)[1] if "pre_ll" in exp else ""
        if "diag" in exp:
            d = j.get("diagnostic", "")
            ok = j.get("ok") is False and all(n in d for n in exp["diag"])
            detail = d[:300]
        else:
            miss = (
                [n for n in expand(exp.get("ll", []), j) if n not in ll]
                + [n for n in exp.get("pre_ll", []) if n not in pre_ll]
                + [n for n in exp.get("s", []) if n not in s]
            )
            extra = [n for n in exp.get("not_s", []) if n in s]
            ok = j.get("ok") is True and not miss and not extra
            detail = (
                j.get("diagnostic", "")[:300]
                if not j.get("ok")
                else "missing %s; unexpected %s" % (miss, extra)
            )
        bad += not ok
        print(
            "%-20s %-8s %s%s"
            % (case, target, "PASS" if ok else "FAIL", "" if ok else "  " + detail)
        )

    # A buffer->LDS DMA crosses barrier("lds_nowait") in flight: no vmcnt wait before that s_barrier;
    # barrier("lds") waits for it.
    for t in ("gfx942", "gfx950"):
        _, _, sn = compile_case("dma_nowait", t)
        _, _, sl = compile_case("dma_lds", t)
        wn, wl = barrier_waits(sn), barrier_waits(sl)
        ok = bool(wn) and "vmcnt" not in wn[0] and bool(wl) and "vmcnt" in wl[0]
        bad += not ok
        print(
            "%-20s %-8s %s  (before the first s_barrier: lds_nowait '%s', lds '%s')"
            % (
                "dma across barrier",
                t,
                "PASS" if ok else "FAIL",
                wn[0] if wn else "?",
                wl[0] if wl else "?",
            )
        )
    print("%d failure(s)" % bad)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
