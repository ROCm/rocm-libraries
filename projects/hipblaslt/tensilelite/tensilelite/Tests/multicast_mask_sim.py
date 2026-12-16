# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Evaluate the multicast-mask code a kernel emits, for one WG of one cluster.

The multicast masks are computed at runtime from the launched cluster shape
(TTMP6), so tests check their values by executing the emitted scalar code
instead of searching the asm for mask immediates.
"""

import re

_MASK = 0xFFFFFFFF


def run_scalar(lines, regs, hwregs=None):
    """Execute scalar instructions; returns the register map.

    ``lines`` is asm text lines; ``regs`` maps operand spellings (``s68``,
    ``s[sgprWaveIdx]``, ``ttmp6``) to values. Covers the opcodes of the
    workgroup-id decode and the multicast-mask block; anything else raises.
    """
    code = [l.split("//")[0].strip() for l in lines]
    code = [l for l in code if l and not l.startswith("/*")]
    labels = {l[:-1]: i for i, l in enumerate(code) if l.endswith(":")}
    regs = dict(regs)
    hwregs = hwregs or {}
    state = {"scc": 0}

    def val(op):
        if op in regs:
            return regs[op]
        if re.fullmatch(r"s\d+|s\[\w+\]|ttmp\d+", op):
            raise KeyError("read of unset register %s" % op)
        return int(op, 0) & _MASK

    def setScc(cond):
        state["scc"] = int(bool(cond))

    pc = 0
    while pc < len(code):
        line = code[pc]
        pc += 1
        if line.endswith(":"):
            continue
        opcode, _, rest = line.partition(" ")
        if opcode == "s_getreg_b32":
            dst, hw = rest.split(",", 1)
            regs[dst.strip()] = hwregs[hw.strip()]
            continue
        ops = [o.strip() for o in rest.split(",")]
        if opcode == "s_mov_b32":
            regs[ops[0]] = val(ops[1])
        elif opcode == "s_mul_i32":
            regs[ops[0]] = (val(ops[1]) * val(ops[2])) & _MASK
        elif opcode == "s_mul_hi_u32":
            regs[ops[0]] = (val(ops[1]) * val(ops[2])) >> 32
        elif opcode == "s_add_u32":
            r = val(ops[1]) + val(ops[2])
            regs[ops[0]] = r & _MASK
            setScc(r > _MASK)
        elif opcode == "s_addc_u32":
            r = val(ops[1]) + val(ops[2]) + state["scc"]
            regs[ops[0]] = r & _MASK
            setScc(r > _MASK)
        elif opcode == "s_sub_u32":
            a, b = val(ops[1]), val(ops[2])
            regs[ops[0]] = (a - b) & _MASK
            setScc(b > a)
        elif opcode == "s_min_u32":
            regs[ops[0]] = min(val(ops[1]), val(ops[2]))
        elif opcode == "s_and_b32":
            regs[ops[0]] = val(ops[1]) & val(ops[2])
            setScc(regs[ops[0]])
        elif opcode == "s_or_b32":
            regs[ops[0]] = val(ops[1]) | val(ops[2])
            setScc(regs[ops[0]])
        elif opcode == "s_lshl_b32":
            regs[ops[0]] = (val(ops[1]) << (val(ops[2]) & 31)) & _MASK
            setScc(regs[ops[0]])
        elif opcode == "s_lshr_b32":
            regs[ops[0]] = val(ops[1]) >> (val(ops[2]) & 31)
            setScc(regs[ops[0]])
        elif opcode == "s_bfe_u32":
            ctl = val(ops[2])
            offset, width = ctl & 31, (ctl >> 16) & 0x7F
            regs[ops[0]] = (val(ops[1]) >> offset) & ((1 << width) - 1)
            setScc(regs[ops[0]])
        elif opcode == "s_bfm_b32":
            regs[ops[0]] = (((1 << (val(ops[1]) & 31)) - 1) << (val(ops[2]) & 31)) & _MASK
        elif opcode == "s_lshr_b64":
            m = re.fullmatch(r"s\[(\d+):(\d+)\]", ops[0])
            lo, hi = "s" + m.group(1), "s" + m.group(2)
            assert ops[1] == ops[0], line
            r = (regs[lo] | (regs[hi] << 32)) >> (val(ops[2]) & 63)
            regs[lo], regs[hi] = r & _MASK, r >> 32
            setScc(r)
        elif opcode == "s_cmp_eq_u32":
            setScc(val(ops[0]) == val(ops[1]))
        elif opcode == "s_cmp_lg_u32":
            setScc(val(ops[0]) != val(ops[1]))
        elif opcode == "s_cselect_b32":
            regs[ops[0]] = val(ops[1]) if state["scc"] else val(ops[2])
        elif opcode == "s_bitcmp1_b32":
            setScc((val(ops[0]) >> val(ops[1])) & 1)
        elif opcode == "s_cbranch_scc0":
            if not state["scc"]:
                pc = labels[ops[0]]
        elif opcode == "s_cbranch_scc1":
            if state["scc"]:
                pc = labels[ops[0]]
        elif opcode == "s_branch":
            pc = labels[ops[0]]
        else:
            raise AssertionError("unsupported opcode: %s" % line)
    return regs


def ttmp_regs(cluster_dim, wg, cluster=(0, 0, 0)):
    """TTMP6/7/9 for the WG at ``wg`` (x, y) of cluster ``cluster`` (x, y, z)."""
    cx, cy = cluster_dim
    wgX, wgY = wg
    ttmp6 = wgX | (wgY << 4) | ((cx - 1) << 12) | ((cy - 1) << 16)
    return {"ttmp6": ttmp6, "ttmp7": cluster[1] | (cluster[2] << 16), "ttmp9": cluster[0]}


def kernel_multicast_masks(src, cluster_dim, wg=(0, 0), wave=0, sgprs=None,
                           cluster=(0, 0, 0)):
    """Run a kernel's cluster workgroup-id decode and multicast-mask block for
    WG ``wg`` of cluster ``cluster``; returns ``{"MulticastMask*": value}`` for
    every mask it sets.

    ``sgprs`` supplies named SGPRs the block reads (``SizeI``, ``SizeJ`` and
    ``GSU`` for the boundary-cluster reduction).
    """
    lines = src.splitlines()
    start = next(i for i, l in enumerate(lines) if "// cluster_id" in l)
    end = max(i for i, l in enumerate(lines) if "keep workgroup_mask bits 15:0" in l)
    block = lines[start:end + 1]
    if "label_setMulticastMaskEnd:" in "\n".join(lines[end:end + 2]):
        block.append("label_setMulticastMaskEnd:")
    regs = ttmp_regs(cluster_dim, wg, cluster)
    regs["s[sgprWaveIdx]"] = wave
    for name, value in (sgprs or {}).items():
        regs["s[sgpr%s]" % name] = value
    out = run_scalar(block, regs, hwregs={"hwreg(28,6,4)": 1})
    return {m.group(1): v for k, v in out.items()
            for m in [re.fullmatch(r"s\[sgpr(MulticastMask\w*)\]", k)] if m}
