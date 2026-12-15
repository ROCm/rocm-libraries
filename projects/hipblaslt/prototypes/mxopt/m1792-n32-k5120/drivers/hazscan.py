#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""hazscan.py: gfx950 software-managed hazard scanner / fixer for hand-written or generated assembly (and code objects).

  hazscan.py scan  K.s|K.o|K.hsaco [--json OUT]       list every hazard site (needed wait states > 0)
  hazscan.py fix   IN.s OUT.s [--rules r1,r2]         insert s_nop before each consumer's source line, repeat until clean

Scans the disassembly (clang -x assembler -g, llvm-objdump -d -l --mcpu=gfx950), so TensileLite macros and symbolic
register names are resolved. Control flow: branch targets from labels or simm16 offsets; a consumer's producers are
searched backwards over all predecessors (as GCNHazardRecognizer's getWaitStatesSince). Wait states: s_nop N = N+1,
every other instruction 1.

Rules follow llvm-project main GCNHazardRecognizer.cpp (ee2a053d, 2026-12-03) for gfx950 (GFX9 generation,
HasGFX940Insts, HasGFX950Insts); window sizes were confirmed with ROCm 7.2.3 llc -run-pass=post-RA-hazard-rec on MIR
pairs (llc/mk_mir.py) except store-war-sgpr-soffset (main 62b7cf96, after ROCm 7.2.3: 0 there, 1 on main).
"""
import json, os, re, subprocess, sys, tempfile, shutil
from pathlib import Path

LLVM = os.environ.get('LLVM', '/opt/rocm/llvm/bin')

# ------------------------------------------------------------------ disassembly
def disassemble(path):
    path = Path(path)
    tmp = Path(tempfile.mkdtemp())
    if path.suffix == '.s':
        obj = tmp / 'k.o'
        src = path.read_text()
        tid = re.search(r'^\s*\.amdgcn_target\s+"([^"]+)"', src, re.M)
        triple = tid.group(1).rsplit('-', 1)[0].rstrip('-') if tid else 'amdgcn-amd-amdhsa'
        flags = ['-x', 'assembler', '-target', triple, '-mcpu=gfx950', '-g']
        if not re.search(r'^\s*\.amdhsa_code_object_version', src, re.M): flags.append('-mcode-object-version=5')
        subprocess.run([f'{LLVM}/clang', *flags, '-c', str(path), '-o', str(obj)], check=True)
    else:
        obj = path
        if path.read_bytes()[:4] != b'\x7fELF':   # offload bundle -> unbundle gfx950
            obj = tmp / 'k.o'
            subprocess.run([f'{LLVM}/clang-offload-bundler', '--unbundle', '--type=o', f'--input={path}',
                            f'--output={obj}', '--targets=hipv4-amdgcn-amd-amdhsa--gfx950'], check=True)
    sym = sym_range(obj, os.environ['HZ_SYM']) if os.environ.get('HZ_SYM') else []
    dis = subprocess.run([f'{LLVM}/llvm-objdump', '-d', '-l', '--mcpu=gfx950', *sym, str(obj)],
                         check=True, capture_output=True, text=True).stdout
    syms = subprocess.run([f'{LLVM}/llvm-objdump', '-t', str(obj)], check=True, capture_output=True, text=True).stdout
    entries=list(re.finditer(r'^([0-9a-f]{16})\s.*\.text\s+[0-9a-f]+\s+(\S+)$', syms, re.M))
    if sym:
        # Tensile code objects reuse local label names across kernels. Only the
        # selected function's labels may resolve its direct branch targets.
        lo=int(sym[0].split('=',1)[1],0)
        hi=int(sym[1].split('=',1)[1],0) if len(sym)>1 else None
        entries=[m for m in entries if int(m.group(1),16)>=lo and (hi is None or int(m.group(1),16)<hi)]
    result = dis + '\n' + '\n'.join(f'SYM {m.group(1)} {m.group(2)}' for m in entries)
    shutil.rmtree(tmp)
    return result

def sym_range(obj, name):
    """[start, stop) of function symbol NAME: symbol sizes are 0 in TensileLite code objects, so stop = next function."""
    t = subprocess.run([f'{LLVM}/llvm-objdump', '-t', str(obj)], check=True, capture_output=True, text=True).stdout
    fns = sorted({int(m.group(1), 16): m.group(2) for m in re.finditer(r'^([0-9a-f]{16})\s.*\sF\s+\.text\s+[0-9a-f]+\s+(?:\.\w+\s+)?(\S+)$', t, re.M)}.items())
    k = next(i for i, (a, n) in enumerate(fns) if n == name)
    a = fns[k][0]; b = fns[k + 1][0] if k + 1 < len(fns) else None
    return [f'--start-address={a:#x}'] + ([f'--stop-address={b:#x}'] if b else [])

INS = re.compile(r'^\s+([a-z][a-z0-9_]*)\s*(.*?)\s*//\s*([0-9A-Fa-f]+):')
def parse(dis):
    ins, labels, cur_line = [], {}, None
    for l in dis.split('\n'):
        m = re.match(r'^([0-9a-f]{16}) <(.+)>:', l) or re.match(r'^SYM ([0-9a-f]{16}) (\S+)$', l)
        if m: labels[m.group(2)] = int(m.group(1), 16); continue
        m = re.match(r'^; (\S+):(\d+)', l)
        if m: cur_line = int(m.group(2)); continue
        m = INS.match(l)
        if not m: continue
        op, rest, addr = m.group(1), m.group(2), int(m.group(3), 16)
        ops, mods = split_ops(rest)
        ins.append(dict(op=op, ops=ops, mods=mods, addr=addr, line=cur_line, text=(op + ' ' + rest).strip()))
    return ins, labels

def split_ops(rest):
    parts, depth, cur = [], 0, ''
    for ch in rest:
        if ch in '[(': depth += 1
        if ch in '])': depth -= 1
        if ch == ',' and depth == 0: parts.append(cur.strip()); cur = ''
        else: cur += ch
    if cur.strip(): parts.append(cur.strip())
    mods = []
    if parts:
        last = parts[-1].split()
        if len(last) > 1 or (last and ':' in last[0] and not re.match(r'^[sva]\[', last[0])):
            # trailing modifiers: everything after the first token of the last operand
            if re.match(r'^(offen|idxen|lds|glc|slc|nt|sc0|sc1|off|offset:)', last[0]) and len(parts) > 1 and False:
                pass
            parts[-1] = last[0]; mods = last[1:]
        # operands that are really modifiers (e.g. 'offen' when no soffset printed)
    return parts, mods

def regs(tok):
    tok = tok.strip().lstrip('-').strip('|')
    tok = re.sub(r'^(neg|abs|sext)\((.*)\)$', r'\2', tok)
    m = re.match(r'^([sva])\[(\d+):(\d+)\]$', tok)
    if m: return {(m.group(1), r) for r in range(int(m.group(2)), int(m.group(3)) + 1)}
    m = re.match(r'^([sva])(\d+)$', tok)
    if m: return {(m.group(1), int(m.group(2)))}
    if tok == 'vcc': return {('s', 106), ('s', 107)}
    if tok == 'vcc_lo': return {('s', 106)}
    if tok == 'vcc_hi': return {('s', 107)}
    if tok in ('exec', 'exec_lo', 'exec_hi'): return {('exec', 0)}
    if tok == 'm0': return {('m0', 0)}
    return set()

SMEM_P = ('s_load', 's_buffer_load', 's_store', 's_buffer_store', 's_atomic', 's_buffer_atomic', 's_dcache', 's_memtime',
          's_memrealtime', 's_scratch')
SALU_NODEF = ('s_cmp', 's_bitcmp', 's_cbranch', 's_branch', 's_waitcnt', 's_nop', 's_barrier', 's_endpgm', 's_setprio',
              's_sleep', 's_sendmsg', 's_trap', 's_setreg', 's_set_gpr_idx', 's_ttracedata', 's_icache', 's_setkill',
              's_setvskip', 's_incperflevel', 's_decperflevel', 's_cmpk', 's_setpc')
TWO_DST = ('v_add_co_u32', 'v_sub_co_u32', 'v_subrev_co_u32', 'v_addc_co_u32', 'v_subb_co_u32', 'v_subbrev_co_u32',
           'v_mad_u64_u32', 'v_mad_i64_i32', 'v_div_scale')
TRANS = re.compile(r'^v_(exp|log|rcp|rcp_iflag|rsq|sqrt|sin|cos)_(f32|f16|legacy_f32)')
VOP3P = ('v_pk_', 'v_mfma', 'v_smfmac', 'v_dot', 'v_fma_mix', 'v_mad_mix')

def classify(i):
    op, ops, mods = i['op'], i['ops'], i['mods']
    R = [regs(o) for o in ops]
    smem = op.startswith(SMEM_P)
    salu = op.startswith('s_') and not smem
    valu = op.startswith('v_')
    mfma = op.startswith(('v_mfma', 'v_smfmac'))
    vmem = op.startswith(('buffer_', 'global_', 'flat_', 'scratch_', 'tbuffer_'))
    ldsdma = vmem and ('lds' in mods or op.startswith('global_load_lds'))
    ds = op.startswith('ds_')
    defs, uses = set(), set()
    allr = set().union(*R) if R else set()
    if salu:
        if not op.startswith(SALU_NODEF) and R:
            defs = set(R[0]); uses = set().union(*R[1:]) if len(R) > 1 else set()
            if op.startswith(('s_cmov', 's_addk', 's_mulk')): uses |= R[0]
            if 'saveexec' in op: defs |= {('exec', 0)}
        else: uses = allr
    elif smem:
        if op.startswith(('s_load', 's_buffer_load', 's_memtime', 's_memrealtime')) and R: defs = set(R[0]); uses = set().union(*R[1:]) if len(R) > 1 else set()
        else: uses = allr
    elif valu:
        if op.startswith('v_cmpx'): defs = set(R[0]) | {('exec', 0)} if R else {('exec', 0)}; uses = set().union(*R[1:]) if len(R) > 1 else set()
        elif op.startswith(('v_permlane16_swap', 'v_permlane32_swap')): defs = R[0] | R[1]; uses = R[0] | R[1]
        elif op.startswith('v_writelane'): defs = set(R[0]); uses = allr
        elif op.startswith(TWO_DST) and len(R) > 1 and R[1] and next(iter(R[1]))[0] == 's': defs = R[0] | R[1]; uses = set().union(*R[2:]) if len(R) > 2 else set()
        elif op.startswith('v_nop'): pass
        elif R: defs = set(R[0]); uses = set().union(*R[1:]) if len(R) > 1 else set()
        if op.startswith(('v_mac', 'v_fmac', 'v_pk_fmac', 'v_dot2c')) and R: uses |= R[0]
        if 'sdwa' in op and R: uses |= R[0]
    elif vmem:
        if ldsdma or '_store' in op: uses = allr
        elif '_atomic' in op:
            uses = allr
            if any(m in mods for m in ('glc', 'sc0')) and R: defs = set(R[0])
        elif R: defs = set(R[0]); uses = set().union(*R[1:]) if len(R) > 1 else set()
        if ldsdma: uses |= {('m0', 0)}
    elif ds:
        if re.match(r'ds_(read|load|swizzle|permute|bpermute|append|consume|.*_rtn_)', op) and R: defs = set(R[0]); uses = set().union(*R[1:]) if len(R) > 1 else set()
        else: uses = allr
    i.update(R=R, salu=salu, valu=valu, mfma=mfma, vmem=vmem, ldsdma=ldsdma, ds=ds, smem=smem, defs=defs, uses=uses,
             lvalu=valu and not mfma, trans=bool(TRANS.match(op)), ws=(int(ops[0], 0) + 1) if op == 's_nop' else 1)
    # store data (> 64 bits) for the wide-store WAR hazard
    i['store_data'] = set(); i['store_soffset_sgpr'] = False
    if vmem and not ldsdma and ('_store' in op or '_atomic' in op):
        d = R[0] if op.startswith(('buffer_', 'tbuffer_')) else (R[1] if len(R) > 1 else set())
        if len(d) > 2: i['store_data'] = d
        if op.startswith(('buffer_', 'tbuffer_')) and len(R) > 3: i['store_soffset_sgpr'] = bool(R[3])
    if mfma:
        cb = next((int(m.split(':')[1]) for m in mods if m.startswith('cbsz:')), 0)
        bg = next((int(m.split(':')[1]) for m in mods if m.startswith('blgp:')), 0)
        f8 = cb <= 1 and bg <= 1
        if '16x16x128_f8f6f4' in op: p = 8 if f8 else 4
        elif '32x32x64_f8f6f4' in op: p = 16 if f8 else 8
        elif '4x4' in op: p = 2
        elif '16x16' in op: p = 8
        else: p = 16
        i['passes'] = p; i['srcC'] = R[3] if len(R) > 3 else set()
        i['mfma_key'] = (op, cb, bg)
    # dst-sel forwarding producer (SDWA dst_sel != DWORD, VOP3 dst op_sel, FP8/FP4 conversions)
    fw = False
    if valu and not mfma:
        ds_ = next((m for m in mods if m.startswith('dst_sel:')), None)
        if 'sdwa' in op and ds_ and ds_ != 'dst_sel:DWORD': fw = True
        osel = next((m for m in mods if m.startswith('op_sel:')), None)
        if osel and not op.startswith(VOP3P):
            bits = [int(x) for x in osel[len('op_sel:['):-1].split(',')]
            if bits and bits[-1] and len(bits) == len(ops):   # last bit selects the destination half
                fw = True
        if re.match(r'v_cvt_(scalef32_)?(pk_|sr_)?(fp8|bf8)', op) and osel and any(c == '1' for c in osel): fw = True
        if re.match(r'v_cvt_scalef32_.*fp4', op): fw = True
    i['fwd'] = fw
    return i

M0CONS = lambda i: i['ldsdma'] or i['op'].startswith(('s_sendmsg', 's_ttracedata', 's_movrel', 'v_interp', 'ds_gws')) or 'addtid' in i['op']
RLANE = ('v_readlane_b32', 'v_readfirstlane_b32')

def cfg(ins, labels):
    by_addr = {x['addr']: k for k, x in enumerate(ins)}
    preds = [[] for _ in ins]; warn = []
    for k, x in enumerate(ins):
        op = x['op']
        fall = not (op in ('s_branch', 's_setpc_b64', 's_endpgm') or op.startswith('s_endpgm'))
        if fall and k + 1 < len(ins): preds[k + 1].append(k)
        if op == 's_branch' or op.startswith('s_cbranch'):
            t = x['ops'][0] if x['ops'] else ''
            if t in labels: ta = labels[t]
            else:
                try: v = int(t, 0); v = v - 65536 if v >= 32768 else v; ta = x['addr'] + 4 + 4 * v
                except ValueError: warn.append(f"unresolved branch {x['text']}"); continue
            if ta in by_addr: preds[by_addr[ta]].append(k)
            else: warn.append(f"branch target {ta:#x} not an instruction: {x['text']}")
        if op == 's_setpc_b64': warn.append(f"s_setpc at {x['addr']:#x}: computed target not followed")
    return preds, warn

def back(preds, ins, i, maxw):
    best = {}; st = [(p, 0) for p in preds[i]]
    while st:
        j, d = st.pop()
        if d >= maxw or best.get(j, 1 << 30) <= d: continue
        best[j] = d
        for p in preds[j]: st.append((p, d + ins[j]['ws']))
    return best

def check(ins, preds, i):
    c = ins[i]; need = {}; c['why'] = {}
    def want(rule, n):
        if n > need.get(rule, 0): need[rule] = n; c['why'][rule] = (ins[j]['addr'], ins[j]['text'][:80], d)
    B = back(preds, ins, i, 21)
    near = sorted(B.items(), key=lambda kv: kv[1])
    for j, d in near:
        p = ins[j]
        # 1. SALU write of M0 -> LDS-DMA / s_sendmsg / movrel / addtid (checkReadM0Hazards, 1)
        if M0CONS(c) and p['salu'] and ('m0', 0) in p['defs']: want('m0-ldsdma' if c['ldsdma'] else 'm0-other', 1 - d)
        # 2. VALU SGPR write -> VMEM SGPR read (checkVMEMHazards, 5)
        if c['vmem'] and p['valu'] and not p['ldsdma']:
            if {r for r in p['defs'] if r[0] in ('s', 'm0')} & {r for r in c['uses'] if r[0] in ('s', 'm0')}: want('valu-sgpr-vmem', 5 - d)
        if c['valu']:
            # 3. VALU SGPR write -> VALU SGPR read (checkVALUHazards VALUWriteSGPRVALUReadWaitstates, 2)
            if p['valu'] and not p['ldsdma'] and {r for r in p['defs'] if r[0] == 's'} & {r for r in c['uses'] if r[0] == 's'}: want('valu-sgpr-valu', 2 - d)
            if c['op'] in RLANE:   # 4. VALU VGPR write -> readlane src0 (1); VALU EXEC write -> rw lane (4)
                if p['valu'] and not p['ldsdma'] and c['R'] and len(c['R']) > 1 and p['defs'] & c['R'][1]: want('valu-vgpr-readlane', 1 - d)
            if c['op'] in RLANE + ('v_writelane_b32',):
                if p['valu'] and ('exec', 0) in p['defs']: want('valu-exec-rwlane', 4 - d)
                # 5. VALU write of the lane-select SGPR -> readlane / writelane (checkRWLaneHazards, 4)
                if c['op'] != 'v_readfirstlane_b32' and len(c['R']) > 2 and p['valu'] and p['defs'] & c['R'][2]: want('valu-sgpr-lanesel', 4 - d)
            # 6. TRANS -> non-TRANS VALU use (1)
            if not c['trans'] and p['trans'] and p['defs'] & c['uses']: want('trans-use', 1 - d)
            # 7. dst-sel forwarding (1)
            if p['fwd'] and p['defs'] & (c['uses'] | c['defs']): want('dstsel-fwd', 1 - d)
            # 8. wide store data WAR (1 with SGPR soffset (main), 2 otherwise)
            if p['store_data'] and p['store_data'] & {r for r in c['defs'] if r[0] in ('v', 'a')}:
                want('store-war-sgpr-soffset' if p['store_soffset_sgpr'] else 'store-war', (1 if p['store_soffset_sgpr'] else 2) - d)
        # 9. MFMA consumers (checkMAIHazards90A)
        if c['mfma']:
            if p['lvalu'] and ('exec', 0) in p['defs']: want('valu-exec-mfma', 4 - d)
            if p['lvalu'] and not p['op'].startswith('v_dot') and p['defs'] & c['uses']: want('valu-mfma-src', 2 - d)
            if p['mfma'] and p['defs']:
                for k, Rk in enumerate(c['R'][1:], 1):
                    ov = p['defs'] & Rk
                    if not ov: continue
                    if k == 3:   # srcC
                        if Rk == p['defs'] and p['mfma_key'] == c['mfma_key']: continue
                        want('mfma-mfma-srcc', p['passes'] + 2 - d)
                    else: want('mfma-mfma-srcab', p['passes'] + 3 + (p['passes'] != 2) - d)
        # 10. MFMA -> VALU / VMEM / DS (checkMAIVALUHazards): RAW, WAW (passes+3+1), WAR on srcC (3/7/15)
        if (c['lvalu'] or c['vmem'] or c['ds']) and p['mfma']:
            w = p['passes'] + 3 + (p['passes'] != 2)
            if p['defs'] & c['uses']: want('mfma-raw', w - d)
            if p['defs'] & c['defs']: want('mfma-waw', w - d)
            if p['srcC'] & {r for r in c['defs'] if r[0] in ('v', 'a')}: want('mfma-srcc-war', {2: 1, 4: 3, 8: 7}.get(p['passes'], 15) - d)
        # 11. gfx950 permlane swap operands written by a VALU (2); v_cmpx -> permlane (4)
        if c['op'].startswith(('v_permlane16_swap', 'v_permlane32_swap')):
            if p['valu'] and p['defs'] & c['uses']: want('valu-permlane', 2 - d)
            if p['op'].startswith('v_cmpx'): want('vcmpx-permlane', 4 - d)
    return {k: v for k, v in need.items() if v > 0}

def pk_opsel(i):
    if i['op'] in ('v_pk_add_f32', 'v_pk_mul_f32'):
        osel = next((m for m in i['mods'] if m.startswith('op_sel:')), 'op_sel:[0,0]')
        b = [int(x) for x in osel[8:-1].split(',')]
        if len(b) >= 2 and b[1] == 1 and b[0] == 0 and all(r and next(iter(r))[0] == 'v' for r in i['R'][1:3]): return True
    if i['op'] == 'v_pk_fma_f32':
        osel = next((m for m in i['mods'] if m.startswith('op_sel:')), 'op_sel:[0,0,0]')
        b = [int(x) for x in osel[8:-1].split(',')]
        if len(b) >= 3 and (b[1] or b[2]): return True
    return False

def scan(path):
    ins, labels = parse(disassemble(path))
    for x in ins: classify(x)
    preds, warn = cfg(ins, labels)
    starts = sorted((a, n) for n, a in labels.items())
    import bisect
    keys = [a for a, n in starts]
    def lab_of(k):
        t = bisect.bisect_right(keys, ins[k]['addr']) - 1
        return starts[t][1] if t >= 0 else None
    hits = []
    for k in range(len(ins)):
        n = check(ins, preds, k)
        if n: hits.append(dict(addr=ins[k]['addr'], line=ins[k]['line'], text=ins[k]['text'], need=n, label=lab_of(k),
                               producer={r: ins[k]['why'][r] for r in n}))
    bad_pk = [dict(addr=x['addr'], line=x['line'], text=x['text']) for x in ins if pk_opsel(x)]
    counts = {}
    for h in hits:
        for r in h['need']: counts[r] = counts.get(r, 0) + 1
    return dict(file=str(path), instructions=len(ins), sites=len(hits), counts=counts, pk_f32_invalid_opsel=len(bad_pk),
                setreg=sum(x['op'].startswith(('s_setreg', 's_getreg')) for x in ins), warnings=warn[:20], hits=hits, pk=bad_pk)

def fix(src, dst, rules=None, maxit=8):
    text = Path(src).read_text().split('\n'); total = {}
    cur = Path(dst); cur.write_text('\n'.join(text))
    for it in range(maxit):
        r = scan(cur)
        hits = [h for h in r['hits'] if rules is None or set(h['need']) & rules]
        if not hits: break
        add = {}
        for h in hits:
            n = max(v for k, v in h['need'].items() if rules is None or k in rules)
            ln = h['line']
            assert ln is not None, h
            add[ln] = max(add.get(ln, (0, ''))[0], n), '+'.join(sorted(h['need']))
            for k in h['need']: total[k] = total.get(k, 0) + 1
        lines = cur.read_text().split('\n'); out = []
        for k, l in enumerate(lines, 1):
            if k in add:
                n, why = add[k]; ind = re.match(r'^\s*', l).group(0)
                while n > 0:
                    q = min(n, 8); out.append(f'{ind}s_nop {q - 1} // hazscan: {why}'); n -= q
            out.append(l)
        cur.write_text('\n'.join(out))
    r = scan(cur)
    left = [h for h in r['hits'] if rules is None or set(h['need']) & rules]
    return dict(src=str(src), dst=str(dst), fixed_sites=total, iterations=it + 1, remaining=len(left), remaining_hits=left[:10])

if __name__ == '__main__' and sys.argv[1] in ('scan', 'fix'):
    a = sys.argv[1:]
    if a[0] == 'scan':
        out = None
        if '--json' in a: k = a.index('--json'); out = a[k + 1]; del a[k:k + 2]
        res = [scan(p) for p in a[1:]]
        for r in res:
            print('HAZSCAN', Path(r['file']).name, f"ins={r['instructions']} sites={r['sites']}", ' '.join(f'{k}={v}' for k, v in sorted(r['counts'].items())),
                  f"pkf32_opsel={r['pk_f32_invalid_opsel']} setreg={r['setreg']} warn={len(r['warnings'])}")
        if out: Path(out).write_text(json.dumps(res, indent=1))
    elif a[0] == 'fix':
        rules = None
        if '--rules' in a: k = a.index('--rules'); rules = set(a[k + 1].split(',')); del a[k:k + 2]
        r = fix(a[1], a[2], rules)
        print('HAZFIX2', Path(a[2]).name, json.dumps(r['fixed_sites']), 'iterations', r['iterations'], 'remaining', r['remaining'])
        for h in r['remaining_hits']: print('  LEFT', h)


# ------------------------------------------------------------------ vmcnt ordering (loads vs stores)
def vmkind(x):
    """'L' for VMEM ops that return data (loads, LDS-DMA loads, atomics with return), 'S' for stores / atomics without
    return / other VMEM; None for non-VMEM."""
    if not x['vmem']: return None
    op = x['op']
    if x['ldsdma']: return 'L'
    if '_store' in op: return 'S'
    if '_atomic' in op: return 'L' if any(m in x['mods'] for m in ('glc', 'sc0')) else 'S'
    if '_load' in op: return 'L'
    return 'S'

def vm_wait(x):
    if x['op'] != 's_waitcnt': return None
    m = re.search(r'vmcnt\((\d+)\)', x['text'])
    return int(m.group(1)) if m else None

def used_after(ins, i, maxn=400):
    """Registers read and whether LDS is read (ds_read*) after instruction i, following the fall-through path until the
    next s_waitcnt with a vmcnt (it covers later uses), an unconditional branch / s_endpgm, or maxn instructions."""
    regs_, lds = set(), False
    for x in ins[i + 1:i + 1 + maxn]:
        if vm_wait(x) is not None: break
        regs_ |= {r for r in x['uses'] if r[0] in ('v', 'a')}
        if x['ds'] and x['defs']: lds = True
        if x['op'] in ('s_branch', 's_endpgm', 's_setpc_b64'): break
    return regs_, lds

def vmcnt_check(ins, preds, maxpaths=20000):
    """For every s_waitcnt vmcnt(N): the loads whose results are used after the wait (destination VGPR/AGPR read before
    the next vmcnt wait; LDS-DMA loads count as used when a ds_read follows) must be complete. Along every CFG path list
    the VMEM ops issued before the wait, newest first; for the newest used load L: ops_newer(L) = all VMEM ops issued
    after it, loads_newer(L) = loads issued after it. In-order model (CDNA4 ISA 4.4, LLVM SIInsertWaitcnts without
    vscnt): N <= ops_newer(L) suffices. Loads-only model (stores may retire out of order relative to loads): N <=
    loads_newer(L) is needed. Flag waits with loads_newer(L) < N <= ops_newer(L) (correct only if stores retire in
    order); report N_safe = min loads_newer(L) over paths. Earlier waits bound the search."""
    out = []
    for i, x in enumerate(ins):
        N = vm_wait(x)
        if N is None or N >= 63 or not preds[i]: continue
        uregs, ulds = used_after(ins, i)
        worst = None; npaths = 0
        st = [(p, [], 1 << 30) for p in preds[i]]
        while st and npaths < maxpaths:
            j, ops, lim = st.pop()
            y = ins[j]; k = vmkind(y)
            if k: ops = ops + [(k, j)]
            w = vm_wait(y)
            if w is not None: lim = min(lim, len(ops) + w)
            if len(ops) >= lim or not preds[j] or len(ops) > 64:
                npaths += 1
                for q, (kk, jj) in enumerate(ops[:lim]):
                    if kk != 'L': continue
                    z = ins[jj]
                    used = (ulds if z['ldsdma'] else bool(z['defs'] & uregs))
                    if not used: continue
                    nl = sum(1 for kk2, _ in ops[:q] if kk2 == 'L')
                    if nl < N <= q and (worst is None or nl < worst): worst = nl
                    break   # the newest used load decides (older loads complete before it under both models)
                continue
            for p in preds[j]: st.append((p, ops, lim))
        if worst is not None:
            out.append(dict(addr=x['addr'], line=x['line'], text=x['text'], N=N, safe=worst, store_target=False, paths=npaths))
    return out

def vmscan(path):
    ins, labels = parse(disassemble(path))
    for x in ins: classify(x)
    preds, warn = cfg(ins, labels)
    return vmcnt_check(ins, preds)

def vmfix(src, dst, maxit=1):
    """One pass: each flagged wait gets the loads-only count of the load its ORIGINAL count targeted (re-scanning the
    result would re-target newer loads and lower the counts further, which is stricter than needed)."""
    from pathlib import Path as P
    P(dst).write_text(P(src).read_text()); n = 0
    for it in range(maxit):
        hits = vmscan(dst)
        if not hits: break
        lines = P(dst).read_text().split('\n')
        for h in hits:
            k = h['line'] - 1
            new = re.sub(r'vmcnt\(\d+\)', f"vmcnt({h['safe']})", lines[k], count=1)
            if new != lines[k]: lines[k] = new.rstrip() + f'  // vmscan: was vmcnt({h["N"]}), stores counted'; n += 1
        P(dst).write_text('\n'.join(lines))
    return n, vmscan(dst)

if __name__ == '__main__' and sys.argv[1] in ('vmscan', 'vmfix'):
    if sys.argv[1] == 'vmscan':
        for p in sys.argv[2:]:
            h = vmscan(p)
            print('VMSCAN', Path(p).name, 'flagged', len(h), 'store_target', sum(x['store_target'] for x in h),
                  ' '.join(f"{x['line']}:{x['N']}->{x['safe']}" for x in h[:12]))
    else:
        n, left = vmfix(sys.argv[2], sys.argv[3])
        print('VMFIX', Path(sys.argv[3]).name, 'rewritten', n)
