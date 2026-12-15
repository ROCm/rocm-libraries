"""spec.py IN.s OUT.s [options]: launch-specialized fast path for the 1-wave MT32x32x256 4-way split-K kernel
(M=1152/1792 N=32 K=5120, preshuffled weights straight to registers, activations through an LDS ring).

Inserted at the kernarg-preload entry (code offset 0x100), ahead of the generic preload path, which stays as the
fallback. Closed-form setup for this launch class: tile/split from the workgroup id (XCD-grouped as the chain's
xcd-grouping step), buffer descriptors and per-lane offsets computed directly, a straight-line 5-K-tile body with
exact vmcnt waits, and the split-K epilogue (partial store, arrival atomic, last-arrival reload and lean BF16 store)
entered directly after the last MFMA with every address computed in the prologue.

Guards: preloaded (before any load): gemm info == 1 (arg type 0, one GEMM), N == 32, batch == 1, K == 5120,
M % 32 == 0, numWG == M / 8 and numWG % 8 == 0. After the kernarg wait: ItersPerTile 20, SKItersPerWG 5,
skGrid == numWG, skTiles == M / 32, uniform summation order off, alpha != 0, beta == 0, flags != 0, strides A/B
== K, no scale-alpha vector, no bias, activation type 0. A failed late guard drains vmcnt and takes the generic path.

Options:
  --early N     weight K tiles issued before the kernarg wait from preloaded kernargs (0: all loads after it)
  --wbuf N      weight register buffers (4: v[20:51],v[112:143],v[144:175],v[176:207]; 5 adds v[208:239])
  --ring R      activation/scale LDS ring stages (3 or 5)
  --spre        whole-split scale panels loaded once into LDS (scale-preload) instead of per K tile
  --plain-part  plain (default cache policy) partial stores and reload-free scope (diagnostic)
"""
import argparse
import re

p = argparse.ArgumentParser()
p.add_argument('inp'); p.add_argument('out')
p.add_argument('--early', type=int, default=0)
p.add_argument('--wbuf', type=int, default=4)
p.add_argument('--ring', type=int, default=3)
p.add_argument('--spre', action='store_true')
p.add_argument('--seq', default='', help='explicit fill order, e.g. "W0,W1|B0,B1,W2,B2" (| = kernarg wait)')
p.add_argument('--order', default='', help='diagnostic issue-order variants')
p.add_argument('--pad', action='store_true', help="FlyDSL's split-K grid: pid %% 8 = XCD for all splits of a tile, tiles padded to 8")
p.add_argument('--plain', action='store_true', help='plain partial stores, device-scope arrival atomic (needs same-XCD splits)')
p.add_argument('--diag-mfma-last', action='store_true', help='diagnostic: MFMAs only for the last K tile (wrong results)')
p.add_argument('--diag-nob', action='store_true', help='diagnostic: no activation/scale loads (wrong results)')
p.add_argument('--no-war-nop', action='store_true', help='drop the per-tile s_nop WAR padding')
p.add_argument('--compact', action='store_true', help='compact LDS: scale panels 0..4K, 8 KB activation stages from 4K (needs --spre)')
p.add_argument('--loader', default='', help='second wave loads these tiles into LDS, e.g. "W3,W4|B3,B4" (needs --compact)')
p.add_argument('--idle-waves', action='store_true', help='diagnostic: waves >= 1 exit at entry (launch with a larger block)')
p.add_argument('--preload14', action='store_true', help='preload 14 kernarg dwords (through B): activation loads before the kernarg wait')
p.add_argument('--pksum', action='store_true', help="last arrival: packed adds as each partial lands (FlyDSL's staged sum)")
p.add_argument('--reload', default='sc0 sc1', help='cache bits of the last-arrival partial reloads')
p.add_argument('--out-bits', default='nt', help='cache bits of the final BF16 stores')
p.add_argument('--splits', type=int, default=4, help='K splits per tile (4 or 5; 5 needs --pad --pksum)')
p.add_argument('--trap-fallback', action='store_true', help='s_trap if the generic fallback is taken')
a = p.parse_args()
if a.loader:
    assert a.compact and a.ring >= 5
if a.compact:
    assert a.spre

K, DU = 5120, 256
SPLITS = a.splits; NT = 20 // SPLITS          # splits per tile, K tiles per split
assert SPLITS == 4 or (a.pad and a.pksum)
STAGE = 8192 if a.compact else 18432          # ring stage pitch (stock layout: B at 0x2000, MXSA 0x4000, MXSB 0x4400)
BB = 0x1000 if a.compact else 0x2000          # LDS address of activation stage 0
WL = BB + a.ring * STAGE                      # loader weight tiles (LDS), 8 KB each
LW = [int(x[1:]) for x in a.loader.replace('|', ',').split(',') if x.startswith('W')] if a.loader else []
LB = [int(x[1:]) for x in a.loader.replace('|', ',').split(',') if x.startswith('B')] if a.loader else []
WB = [20, 112, 144, 176, 208][:a.wbuf]
L = []
e = L.append

# ---------------- issue bookkeeping (vmcnt is in-order for loads) ----------------
issued = []


def wload(t):
    vb = WB[t % len(WB)]
    e(f'/* W{t} -> v[{vb}:{vb + 31}] */')
    for i, (so, off) in enumerate([(0, 0), (0, 1024), ('s19', 0), ('s19', 1024), (0, 2048), (0, 3072), ('s19', 2048), ('s19', 3072)]):
        e(f'buffer_load_dwordx4 v[{vb + 4 * i}:{vb + 4 * i + 3}], v1, s[80:83], {so} offen offset:{off} nt')
        issued.append(f'W{t}')
    e('s_add_u32 s80, s80, 4096'); e('s_addc_u32 s81, s81, 0')


def bload(t):
    if a.diag_nob:
        return
    stg = (t % a.ring) * STAGE
    e(f'/* B{t} -> LDS stage {t % a.ring} */')
    for (vr, so, off, m) in [('v7', 0, 0, 0), ('v8', 0, 0, 1024), ('v7', 0, 128, 3968), ('v8', 0, 128, 4992),
                             ('v7', 's19', 0, 2048), ('v8', 's19', 0, 3072), ('v7', 's19', 128, 6016), ('v8', 's19', 128, 7040)]:
        e(f's_mov_b32 m0, {BB + stg + m}')
        e(f'buffer_load_dwordx4 {vr}, s[84:87], {so} offen offset:{off} lds')
        issued.append(f'B{t}')
    e('s_add_u32 s84, s84, 256'); e('s_addc_u32 s85, s85, 0')
    if not a.spre:
        e(f's_mov_b32 m0, {0x4000 + stg}')
        e('buffer_load_dwordx4 v13, s[88:91], 0 offen offset:0 lds'); issued.append(f'S{t}')
        e(f's_mov_b32 m0, {0x4400 + stg}')
        e('buffer_load_dwordx4 v16, s[92:95], 0 offen offset:0 lds'); issued.append(f'S{t}')
        e('s_add_u32 s88, s88, 256'); e('s_addc_u32 s89, s89, 0')
        e('s_add_u32 s92, s92, 256'); e('s_addc_u32 s93, s93, 0')


def spre_load():
    if a.diag_nob:
        return
    # whole split: 5 K tiles x 256 B per operand; lanes 0..63 cover 1 KB, a second load the last 256 B.
    e('/* scale panels for the whole split (scale-preload) */')
    # A scales -> LDS [SA0, SA0+1280), B scales -> [SB0, SB0+1280)
    for (lds, srd, tag) in ((SA0, 88, 'SA'), (SB0, 92, 'SB')):
        e(f's_mov_b32 m0, {lds}')
        e(f'buffer_load_dwordx4 v13, s[{srd}:{srd + 3}], 0 offen offset:0 lds'); issued.append('S')
        e(f's_mov_b32 m0, {lds} // LDS-DMA adds the instruction offset to the LDS address too')
        e(f'buffer_load_dwordx4 v13, s[{srd}:{srd + 3}], 0 offen offset:1024 lds'); issued.append('S')


def vmwait(tags, note):
    if not any(x in tags for x in issued):
        e(f's_waitcnt vmcnt(63) // {note} (nothing to wait for)'); return
    last = max(i for i, x in enumerate(issued) if x in tags)
    n = min(63, len(issued) - 1 - last)
    e(f's_waitcnt vmcnt({n}) // {note}')


SA0 = 0x0      # scale panels in stage 0's unused A region (weights go to registers)
SB0 = SA0 + 0x800

LATE = (['s_cmpk_eq_u32 s38, 20 // ItersPerTile'] + ([] if a.pad else ['s_cmpk_eq_u32 s41, 5 // SKItersPerWG']) +
        ['s_cmp_eq_u32 s42, s5 // skGrid', 's_bitcmp0_b32 s40, 29 // uniform summation order off', 's_cmpk_eq_u32 s45, 0 // beta == 0',
         f's_cmpk_eq_u32 s28, {K} // strideA', f's_cmpk_eq_u32 s32, {K} // strideB',
         's_cmp_eq_u64 s[68:69], 0 // no scale-alpha vector', 's_cmp_eq_u64 s[70:71], 0 // no bias',
         's_cmp_eq_u32 s73, 0 // activation none', 's_lshr_b32 s20, s6, 5\ns_cmp_eq_u32 s43, s20 // skTiles'])
LATE1 = ['s_and_b32 s20, s44, 0x7fffffff\ns_cmp_eq_u32 s20, 0 // alpha != 0', 's_cmp_eq_u64 s[36:37], 0 // flags']
def bsetup():
    e('v_lshrrev_b32 v108, 3, v95 // B: row in wave')
    e('v_and_b32 v100, 7, v95 // colId')
    e('v_bfe_u32 v107, v95, 4, 1')
    e('v_lshlrev_b32 v107, 2, v107')
    e('v_xor_b32 v100, v100, v107 // swizzled colId')
    e('v_lshlrev_b32 v109, 4, v100 // col0 bytes')
    e('v_and_b32 v107, 4, v100')
    e('v_add_u32 v106, 2, v100')
    e('v_and_b32 v106, 3, v106')
    e('v_or_b32 v106, v106, v107')
    e('v_lshlrev_b32 v110, 4, v106 // col1 bytes')
    e(f's_mov_b32 s20, {K}')
    e('v_mad_u32_u24 v7, v108, s20, v109 // B GR offset 0')
    e('v_mad_u32_u24 v8, v108, s20, v110')
    e(f'v_add_u32 v8, {8 * K}, v8 // B GR offset 1 (row + 8)')
# ---------------- early guards on preloaded kernargs ----------------
e('/* ===== m32b specialized fast path (spec.py) ===== */')
e('v_readfirstlane_b32 s99, v0')
e('s_lshr_b32 s99, s99, 6 // wave id')
e('v_and_b32 v95, 63, v0 // lane')
if a.idle_waves:
    e('s_cmp_eq_u32 s99, 0'); e('s_cbranch_scc0 label_SP_Idle')
e('s_cmp_eq_u32 s2, 1 // SP guard: arg type 0, one GEMM')
e('s_cbranch_scc0 label_SP_Generic')
e('s_cmp_eq_u32 s7, 32 // SP guard: N == 32')
e('s_cbranch_scc0 label_SP_Generic')
e('s_cmp_eq_u32 s8, 1 // SP guard: batch == 1')
e('s_cbranch_scc0 label_SP_Generic')
e(f's_cmpk_eq_u32 s9, {K} // SP guard: K')
e('s_cbranch_scc0 label_SP_Generic')
e('s_and_b32 s16, s6, 31 // SP guard: M % 32 == 0')
e('s_cmp_eq_u32 s16, 0')
e('s_cbranch_scc0 label_SP_Generic')
if a.pad:
    e(f's_add_u32 s16, s6, 255 // numWG == ceil(M/32 / 8) * 8 * {SPLITS}')
    e('s_lshr_b32 s16, s16, 8')
    e(f's_mul_i32 s16, s16, {8 * SPLITS}')
else:
    e('s_lshr_b32 s16, s6, 3 // numWG == M/32 * 4')
e('s_cmp_eq_u32 s5, s16')
e('s_cbranch_scc0 label_SP_Generic')
e('s_and_b32 s16, s5, 7 // numWG % 8 == 0 (XCD grouping)')
e('s_cmp_eq_u32 s16, 0')
e('s_cbranch_scc0 label_SP_Generic')
if a.pad:
    # FlyDSL: tile = pid // 32 * 8 + pid % 8, split = pid // 8 % 4; pids past the last tile exit
    if SPLITS == 4:
        e('s_lshr_b32 s17, s13, 5')
        e('s_lshl_b32 s17, s17, 3')
        e('s_and_b32 s16, s13, 7')
        e('s_add_u32 s17, s17, s16 // tile')
        e('s_bfe_u32 s18, s13, 0x20003 // split = pid >> 3 & 3')
    else:
        e('s_lshr_b32 s18, s13, 3 // q = pid / 8')
        e('s_mul_i32 s17, s18, 0xcccd')
        e(f's_lshr_b32 s17, s17, 18 // q / {SPLITS} (exact for q < 2^14)')
        e(f's_mul_i32 s16, s17, {SPLITS}')
        e('s_sub_u32 s18, s18, s16 // split = q % S')
        e('s_lshl_b32 s17, s17, 3')
        e('s_and_b32 s16, s13, 7')
        e('s_add_u32 s17, s17, s16 // tile')
    e('s_lshr_b32 s16, s6, 5')
    e('s_cmp_ge_u32 s17, s16')
    e('s_cbranch_scc1 label_SP_Idle')
    e(f's_mul_i32 s16, s17, {SPLITS}')
    e('s_add_u32 s16, s16, s18 // slot L = tile*S + split')
else:
    # XCD-grouped index L = (h % 8) * (G / 8) + h / 8; tile = L / 4, split = L % 4
    e('s_lshr_b32 s16, s5, 3')
    e('s_and_b32 s17, s13, 7')
    e('s_mul_i32 s16, s17, s16')
    e('s_lshr_b32 s17, s13, 3')
    e('s_add_u32 s16, s16, s17 // L')
    e('s_lshr_b32 s17, s16, 2 // tile')
    e('s_and_b32 s18, s16, 3 // split')
e(f's_mov_b32 s19, {16 * K} // 16 rows of A or B')
# weight SRD: A + tile*32*K + split*NT*4096
e(f's_mul_i32 s20, s17, {32 * K}')
e(f's_mul_i32 s21, s18, {NT * 4096}')
e('s_add_u32 s20, s20, s21')
e('s_add_u32 s80, s10, s20')
e('s_addc_u32 s81, s11, 0')
e(f's_mov_b32 s82, {31 * K + 256}')
e('s_mov_b32 s83, 0x20000')
e('v_lshlrev_b32 v1, 4, v95 // weight lane chunk')
if a.loader:
    e('s_cmp_eq_u32 s99, 0')
    e('s_cbranch_scc0 label_SP_Loader')
if a.seq:
    pre, post = a.seq.split('|')
    pre = [x for x in pre.split(',') if x]; post = [x for x in post.split(',') if x]
else:
    pre = [f'W{t}' for t in range(a.early)]
    post = None
pre_b = 0
if a.preload14:
    e(f's_mul_i32 s20, s18, {NT * 256} // split K offset (bytes of B)')
    e('s_add_u32 s84, s14, s20'); e('s_addc_u32 s85, s15, 0'); e(f's_mov_b32 s86, {31 * K + 256}'); e('s_mov_b32 s87, 0x20000')
    BSETUP_EARLY = True
else:
    assert all(x[0] == 'W' for x in pre)
for x in pre:
    if x[0] == 'B':
        if pre_b == 0:
            bsetup()
        assert int(x[1:]) == pre_b; bload(pre_b); pre_b += 1
    else:
        wload(int(x[1:]))
# remaining kernargs (abs offsets): MXSA hi 44, B.. 48-111, 112-175, ScaleA/B/SAV/bias 176-207, activation 224
e('s_load_dword s23, s[0:1], 44')
e('s_load_dwordx16 s[24:39], s[0:1], 48')
e('s_load_dwordx16 s[40:55], s[0:1], 112')
e('s_load_dwordx8 s[64:71], s[0:1], 176')
e('s_load_dword s73, s[0:1], 224')
if not (a.preload14 and pre_b):
    bsetup()
# B LDS-read offsets
e('v_and_b32 v100, 15, v95 // lane16')
e('v_bfe_u32 v101, v95, 4, 2 // lane16 group')
e('v_lshrrev_b32 v102, 3, v100')
e('v_lshlrev_b32 v102, 1, v102 // rotation')
e('v_add_u32 v104, v101, v102')
e('v_and_b32 v104, 3, v104')
e('v_bfe_u32 v102, v100, 1, 1')
e('v_lshlrev_b32 v102, 2, v102')
e('v_add_u32 v104, v104, v102 // colOffset0')
e('v_xor_b32 v105, 4, v104 // colOffset1')
e('v_lshlrev_b32 v103, 7, v100 // row offset')
e('v_lshl_add_u32 v9, v104, 4, v103')
e(f'v_add_u32 v9, {BB}, v9 // B LR 0')
e('v_lshl_add_u32 v11, v105, 4, v103')
e(f'v_add_u32 v11, {BB}, v11 // B LR 1')
# scales
if a.spre:
    e('v_lshlrev_b32 v13, 4, v95 // scale panel lane chunk (contiguous 1280 B per split)')
    e('v_mov_b32 v16, v13')
    e('v_lshlrev_b32 v14, 2, v95'); e(f'v_add_u32 v17, {SB0}, v14'); e(f'v_add_u32 v14, {SA0}, v14')
else:
    e('v_lshrrev_b32 v100, 4, v95')
    e(f'v_mul_u32_u24 v100, {K}, v100 // group * span')
    e('v_and_b32 v13, 15, v95')
    e('v_lshl_add_u32 v13, v13, 4, v100 // MXSA GR offset')
    e('v_mov_b32 v16, v13 // MXSB GR offset')
    e('v_lshlrev_b32 v14, 2, v95'); e('v_add_u32 v17, 0x4400, v14 // MXSB LR'); e('v_add_u32 v14, 0x4000, v14 // MXSA LR')
# epilogue lane constants: D offsets (lean store) and partner lane
e('v_lshlrev_b32 v94, 4, v95 // partial slot lane offset')
e('v_mov_b32 v93, v95')
e('s_nop 1')
e('v_permlane32_swap_b32 v93, v93')
e('s_nop 1')
e('v_permlane16_swap_b32 v93, v93')
e('s_nop 1')
e('v_mov_b32 v96, v95')
e('s_mov_b32 s20, 0x0000ffff')
e('s_mov_b32 s21, 0xffff0000')
e('v_cndmask_b32 v93, v93, v96, s[20:21]')
e('v_lshlrev_b32 v93, 2, v93 // partner lane * 4')
e('s_waitcnt lgkmcnt(0) // kernargs')
# ---------------- late guards ----------------
for cond in LATE:
    e(cond); e('s_cbranch_scc0 label_SP_Late')
for cond in LATE1:
    e(cond); e('s_cbranch_scc1 label_SP_Late')
# scalar scales for alpha' = alpha * scaleA * scaleB (stock order)
e('s_mov_b32 s74, 1.0'); e('s_cmp_eq_u64 s[64:65], 0'); e('s_cbranch_scc1 label_SP_KSA'); e('s_load_dword s74, s[64:65], 0')
e('label_SP_KSA:')
e('s_mov_b32 s75, 1.0'); e('s_cmp_eq_u64 s[66:67], 0'); e('s_cbranch_scc1 label_SP_KSB'); e('s_load_dword s75, s[66:67], 0')
e('label_SP_KSB:')
# SRDs: B (activations), MXSA (weight scales), MXSB (activation scales)
e(f's_mul_i32 s20, s18, {NT * 256} // split K offset (bytes of B, scales)')
if not a.preload14:
    e('s_add_u32 s84, s24, s20'); e('s_addc_u32 s85, s25, 0'); e(f's_mov_b32 s86, {31 * K + 256}'); e('s_mov_b32 s87, 0x20000')
e(f's_mul_i32 s21, s17, {K} // tile * scale span')
e('s_add_u32 s21, s21, s20')
e('s_add_u32 s88, s12, s21'); e('s_addc_u32 s89, s23, 0')
e('s_add_u32 s92, s26, s20'); e('s_addc_u32 s93, s27, 0')
e(f's_mov_b32 s90, {NT * 256 if a.spre else 256}'); e(f's_mov_b32 s94, {NT * 256 if a.spre else 256}')
e('s_mov_b32 s91, 0x20000'); e('s_mov_b32 s95, 0x20000')
# epilogue SRDs: partial slot WS + L*4K, counters flags + (L-split)*4, reload base WS + (L-split)*4K, D
e('s_lshl_b32 s20, s16, 12'); e('s_add_u32 s56, s46, s20'); e('s_addc_u32 s57, s47, 0')
e('s_mov_b32 s58, 0xfffff000'); e('s_mov_b32 s59, 0x20000')
e('s_sub_u32 s97, s16, s18 // w0 = first slot of this tile')
e('s_lshl_b32 s20, s97, 12'); e('s_add_u32 s76, s46, s20'); e('s_addc_u32 s77, s47, 0')
e('s_mov_b32 s78, 0xfffff000'); e('s_mov_b32 s79, 0x20000')
e('s_lshl_b32 s97, s97, 2 // counter offset')
e('s_mov_b64 s[60:61], s[36:37]'); e('s_mov_b32 s62, 0xfffff000'); e('s_mov_b32 s63, 0x20000')
if not a.preload14:
    e('s_mov_b64 s[12:13], s[48:49] // SrdD (wg1 = wg2 = 0)'); e('s_mov_b32 s14, 0xfffff000'); e('s_mov_b32 s15, 0x20000')
e('s_mul_i32 s98, s52, 32 // next 16 columns of D')
# D lane offsets (stock lean store): coord1 = lane%16, coord0 = tile*32 + (lane/16)*4
e('v_and_b32 v2, 15, v95')
e('v_mul_lo_u32 v5, v2, s52')
e('v_bfe_u32 v6, v95, 4, 2')
e('v_lshlrev_b32 v6, 2, v6')
e('s_lshl_b32 s20, s17, 5')
e('v_add_u32 v6, s20, v6')
e('v_add_lshl_u32 v92, v5, v6, 1 // D byte offset')
e('v_bfe_u32 v6, v95, 4, 2')
e('v_lshl_add_u32 v92, v6, 3, v92 // + lane group * 8')
# ---------------- loads after the kernarg wait ----------------
NBW = len(WB)
OWNW = [t for t in range(NT) if t not in LW]
OWNB = [t for t in range(NT) if t not in LB]
wdone = sum(1 for x in pre if x[0] == 'W')
if a.spre:
    spre_load()
if post is not None:
    bdone = pre_b
    for x in post:
        if x[0] == 'W':
            assert int(x[1:]) == OWNW[wdone]; wload(OWNW[wdone]); wdone += 1
        else:
            assert int(x[1:]) == OWNB[bdone] and OWNB[bdone] < a.ring, 'B tile beyond the ring in the fill'; bload(OWNB[bdone]); bdone += 1
else:
  for t in range(min(a.ring, NT)):
    if wdone <= t:
        wload(wdone); wdone += 1
    bload(t)
  bdone = min(a.ring, NT)
if a.order == 'wahead':
    while wdone < min(NT, NBW):
        wload(wdone); wdone += 1
e('v_accvgpr_write acc0, 0')
for i in range(1, 16):
    e(f'v_accvgpr_write acc{i}, 0')
# ---------------- straight-line K loop ----------------
for t in range(NT):
    stg = (t % a.ring) * STAGE
    vb = WB[t % len(WB)]
    need = [f'W{t}', f'B{t}'] + (['S'] if a.spre else [f'S{t}'])
    if t in LW or t in LB:
        if any(x in need for x in issued):
            vmwait(need, f'K tile {t}: own loads landed')
        e(f's_barrier // K tile {t}: loader wave data in LDS')
        if t in LW:
            slot = LW.index(t)
            e(f'v_add_u32 v106, {WL + slot * 8192}, v1')
            for i in range(8):
                e(f'ds_read_b128 v[{vb + 4 * i}:{vb + 4 * i + 3}], v106 offset:{i * 1024} // W{t} from LDS')
    else:
        vmwait(need, f'K tile {t} landed')
    r0, r1, base = 'v9', 'v11', stg
    if stg + 6144 > 65535:
        e(f'v_add_u32 v102, {stg}, v9'); e(f'v_add_u32 v103, {stg}, v11'); r0, r1, base = 'v102', 'v103', 0
    for i, off in enumerate([0, 0, 2048, 2048, 4096, 4096, 6144, 6144]):
        e(f'ds_read_b128 v[{52 + 4 * i}:{55 + 4 * i}], {r0 if i % 2 == 0 else r1} offset:{base + off}')
    so = t * 256 if a.spre else stg
    if so > 65535:
        e(f'v_add_u32 v104, {so}, v14'); e(f'v_add_u32 v105, {so}, v17')
        e('ds_read_b32 v19, v104 // MXSA'); e('ds_read_b32 v85, v105 // MXSB')
    else:
        e(f'ds_read_b32 v19, v14 offset:{so} // MXSA')
        e(f'ds_read_b32 v85, v17 offset:{so} // MXSB')
    e('s_waitcnt lgkmcnt(0)')
    # refills: W_j once tile j-NBW's MFMAs are done; B_j once stage (j % ring) has been read (tile j-ring)
    while wdone < len(OWNW) and OWNW[wdone] <= t - 1 + NBW:
        wload(OWNW[wdone]); wdone += 1
    while bdone < len(OWNB) and OWNB[bdone] <= t + a.ring:
        bload(OWNB[bdone]); bdone += 1
    A = [f'v[{vb + 8 * j}:{vb + 8 * j + 7}]' for j in range(4)]
    Bv = ['v[52:59]', 'v[60:67]', 'v[68:75]', 'v[76:83]']
    for (acc, ai, bi, os_, oh) in [('0:3', 0, 0, '[0,0]', '[0,0]'), ('8:11', 0, 1, '[0,1]', '[0,0]'),
                                   ('4:7', 1, 0, '[1,0]', '[0,0]'), ('12:15', 1, 1, '[1,1]', '[0,0]'),
                                   ('0:3', 2, 2, '[0,0]', '[1,1]'), ('8:11', 2, 3, '[0,1]', '[1,1]'),
                                   ('4:7', 3, 2, '[1,0]', '[1,1]'), ('12:15', 3, 3, '[1,1]', '[1,1]')]:
        if not a.diag_mfma_last or t == NT - 1:
            e(f'v_mfma_scale_f32_16x16x128_f8f6f4 acc[{acc}], {A[ai]}, {Bv[bi]}, acc[{acc}], v19, v85 op_sel:{os_} op_sel_hi:{oh} cbsz:0 blgp:0')
    if not a.no_war_nop or t == NT - 1:
        e('s_nop 7'); e('s_nop 7 // WAR: MFMA source reads before the next LDS read / load overwrite')
assert wdone == len(OWNW) and bdone == len(OWNB), (wdone, bdone)
# ---------------- split-K epilogue ----------------
e('s_nop 7 // MFMA results -> accvgpr reads')
for i in range(16):
    e(f'v_accvgpr_read_b32 v{20 + i}, acc{i}')
e('v_mov_b32 v11, 1')
for i in range(4):
    e(f'buffer_store_dwordx4 v[{20 + 4 * i}:{23 + 4 * i}], v94, s[56:59], 0 offen offset:{1024 * i}{'' if a.plain else ' sc0 sc1'}')
e('s_waitcnt vmcnt(0) // release: partial stores complete')
e('s_mov_b64 exec, 1')
e(f'buffer_atomic_add v11, off, s[60:63], s97 offset:0 {"sc0" if a.plain else "sc0 sc1"}')
e('s_waitcnt vmcnt(0)')
e('s_mov_b64 exec, -1')
e('v_readfirstlane_b32 s20, v11')
e('s_and_b32 s20, s20, 0xf')
e(f's_cmp_eq_u32 s20, {SPLITS - 1} // last arrival?')
e('s_cbranch_scc1 label_SP_Last')
e('s_endpgm')
e('label_SP_Last:')
e('v_mov_b32 v11, 0 // reset counter (same scope as the atomic)')
e('s_mov_b64 exec, 1')
e(f'buffer_store_dword v11, off, s[60:63], s97 offset:0{'' if a.plain else ' sc0 sc1'}')
e('s_mov_b64 exec, -1')
e('s_mov_b32 s20, 0x1000'); e('s_mov_b32 s21, 0x2000'); e('s_mov_b32 s22, 0x3000')
if SPLITS == 5:
    e('s_mov_b32 s23, 0x4000')
PREG = [20, 36, 52, 68, 112]
for s, so in enumerate(['0', 's20', 's21', 's22', 's23'][:SPLITS]):
    for i in range(4):
        r = PREG[s] + 4 * i
        e(f'buffer_load_dwordx4 v[{r}:{r + 3}], v94, s[76:79], {so} offen offset:{1024 * i} {a.reload}'.rstrip())
e('s_waitcnt lgkmcnt(0) // scalar scales')
e('v_mov_b32 v6, s44')
e('v_mul_f32 v6, v6, s74')
e('v_mul_f32 v6, v6, s75')
e('s_nop 0')
e('v_readfirstlane_b32 s74, v6')
e('s_mov_b32 s75, 0')
if a.pksum:
    # same split order and rounding as the scalar sum; the leading 0 + p0 only normalizes -0, which the final + 0.0 does too
    for s_ in range(1, SPLITS):
        e(f's_waitcnt vmcnt({4 * (SPLITS - 1 - s_)}) // partial {s_} landed')
        for i in range(8):
            e(f'v_pk_add_f32 v[{20 + 2 * i}:{21 + 2 * i}], v[{20 + 2 * i}:{21 + 2 * i}], v[{PREG[s_] + 2 * i}:{PREG[s_] + 1 + 2 * i}]')
else:
    e('s_waitcnt vmcnt(0) // all 4 partials')
    for i in range(16):
        r = 20 + i
        e(f'v_add_f32 v{r}, 0, v{r}')
        e(f'v_add_f32 v{r}, v{r}, v{r + 16}')
        e(f'v_add_f32 v{r}, v{r}, v{r + 32}')
        e(f'v_add_f32 v{r}, v{r}, v{r + 48}')
for i in range(8):
    e(f'v_pk_mul_f32 v[{20 + 2 * i}:{21 + 2 * i}], s[74:75], v[{20 + 2 * i}:{21 + 2 * i}] op_sel_hi:[0,1,1]')
if a.pksum:
    for i in range(8):
        e(f'v_pk_add_f32 v[{20 + 2 * i}:{21 + 2 * i}], v[{20 + 2 * i}:{21 + 2 * i}], 0 op_sel_hi:[1,0] // + 0.0')
else:
    for i in range(16):
        e(f'v_add_f32 v{20 + i}, 0, v{20 + i}')
e('v_cvt_pk_bf16_f32 v84, v20, v21'); e('v_cvt_pk_bf16_f32 v85, v22, v23')
e('v_cvt_pk_bf16_f32 v86, v24, v25'); e('v_cvt_pk_bf16_f32 v87, v26, v27')
for r in (84, 85, 86, 87):
    e(f'ds_bpermute_b32 v{r}, v93, v{r}')
e('v_cvt_pk_bf16_f32 v88, v28, v29'); e('v_cvt_pk_bf16_f32 v89, v30, v31')
e('v_cvt_pk_bf16_f32 v90, v32, v33'); e('v_cvt_pk_bf16_f32 v91, v34, v35')
for r in (88, 89, 90, 91):
    e(f'ds_bpermute_b32 v{r}, v93, v{r}')
e('s_waitcnt lgkmcnt(0)')
e('v_permlane32_swap_b32 v84, v86'); e('v_permlane32_swap_b32 v85, v87')
e('v_permlane32_swap_b32 v88, v90'); e('v_permlane32_swap_b32 v89, v91')
e('s_nop 0')
D = 'SRDD'
if a.preload14:
    e('s_mov_b64 s[88:89], s[48:49] // SrdD (wg1 = wg2 = 0)'); e('s_mov_b32 s90, 0xfffff000'); e('s_mov_b32 s91, 0x20000')
    e(f'buffer_store_dwordx4 v[84:87], v92, s[88:91], 0 offen offset:0 {a.out_bits}'.rstrip())
    e('s_add_u32 s88, s88, s98'); e('s_addc_u32 s89, s89, 0')
    e(f'buffer_store_dwordx4 v[88:91], v92, s[88:91], 0 offen offset:0 {a.out_bits}'.rstrip())
else:
    e(f'buffer_store_dwordx4 v[84:87], v92, s[12:15], 0 offen offset:0 {a.out_bits}'.rstrip())
    e('s_add_u32 s12, s12, s98'); e('s_addc_u32 s13, s13, 0')
    e(f'buffer_store_dwordx4 v[88:91], v92, s[12:15], 0 offen offset:0 {a.out_bits}'.rstrip())
e('s_endpgm')
if a.loader:
    lpre, lpost = a.loader.split('|')
    lpre = [x for x in lpre.split(',') if x]; lpost = [x for x in lpost.split(',') if x]
    e('label_SP_Loader:')
    lissued = []
    cur = 0
    for x in lpre:
        j = int(x[1:]); assert x[0] == 'W'
        e(f's_add_u32 s80, s80, {(j - cur) * 4096}'); e('s_addc_u32 s81, s81, 0'); cur = j
        slot = LW.index(j)
        for i, (so, off) in enumerate([(0, 0), (0, 1024), ('s19', 0), ('s19', 1024), (0, 2048), (0, 3072), ('s19', 2048), ('s19', 3072)]):
            e(f's_mov_b32 m0, {WL + slot * 8192 + i * 1024 - off}')
            e(f'buffer_load_dwordx4 v1, s[80:83], {so} offen offset:{off} nt lds')
            lissued.append(f'W{j}')
    e('s_load_dword s23, s[0:1], 44')
    e('s_load_dwordx16 s[24:39], s[0:1], 48')
    e('s_load_dwordx16 s[40:55], s[0:1], 112')
    e('s_load_dwordx8 s[64:71], s[0:1], 176')
    e('s_load_dword s73, s[0:1], 224')
    bsetup()
    e('s_waitcnt lgkmcnt(0) // kernargs')
    for cond in LATE:
        e(cond); e('s_cbranch_scc0 label_SP_LoaderExit')
    for cond in LATE1:
        e(cond); e('s_cbranch_scc1 label_SP_LoaderExit')
    e(f's_mul_i32 s20, s18, {NT * 256} // split K offset')
    e('s_add_u32 s84, s24, s20'); e('s_addc_u32 s85, s25, 0'); e(f's_mov_b32 s86, {31 * K + 256}'); e('s_mov_b32 s87, 0x20000')
    cur = 0
    for x in lpost:
        j = int(x[1:]); assert x[0] == 'B'
        e(f's_add_u32 s84, s84, {(j - cur) * 256}'); e('s_addc_u32 s85, s85, 0'); cur = j
        stg = (j % a.ring) * STAGE
        for (vr, so, off, m) in [('v7', 0, 0, 0), ('v8', 0, 0, 1024), ('v7', 0, 128, 3968), ('v8', 0, 128, 4992),
                                 ('v7', 's19', 0, 2048), ('v8', 's19', 0, 3072), ('v7', 's19', 128, 6016), ('v8', 's19', 128, 7040)]:
            e(f's_mov_b32 m0, {BB + stg + m}')
            e(f'buffer_load_dwordx4 {vr}, s[84:87], {so} offen offset:{off} lds')
            lissued.append(f'B{j}')
    for t in sorted(set(LW) | set(LB)):
        last = max(i for i, x in enumerate(lissued) if x in (f'W{t}', f'B{t}'))
        e(f's_waitcnt vmcnt({min(63, len(lissued) - 1 - last)}) // loader: tile {t} in LDS')
        e(f's_barrier // publish tile {t}')
    e('s_endpgm')
    e('label_SP_LoaderExit:')
    e('s_waitcnt vmcnt(0) lgkmcnt(0)')
    e('s_endpgm')
e('label_SP_Idle:')
e('s_endpgm')
e('label_SP_Late:')
e('s_waitcnt vmcnt(0) lgkmcnt(0) // drain early loads before the generic path')
if a.trap_fallback:
    e('s_trap 2')
e('label_SP_Generic:')
if a.preload14:
    e('s_mov_b32 s13, s16 // preload14: workgroup ids come after 14 preloaded dwords')
    e('s_mov_b32 s14, s17'); e('s_mov_b32 s15, s18')
e('s_cmp_eq_u32 s99, 0 // only wave 0 runs the generic one-wave path')
e('s_cbranch_scc1 label_SP_GenericGo')
e('s_endpgm')
e('label_SP_GenericGo:')
e('/* ===== end m32b fast path ===== */')

if a.preload14:
    import re as _re
    gi = L.index('label_SP_Generic:')
    body = '\n'.join(L[:gi])
    body = _re.sub(r'\bs16\b', 'sTMPL', body); body = _re.sub(r'\bs17\b', 'sTMPT', body); body = _re.sub(r'\bs18\b', 'sTMPS', body)
    body = _re.sub(r'\bs13\b', 's16', body)
    body = body.replace('sTMPL', 's96').replace('sTMPT', 's100').replace('sTMPS', 's101')
    L = body.split('\n') + L[gi:]
src = open(a.inp).read()
anchor = 'label_Preload_Offset_Start:\n'
assert src.count(anchor) == 1
src = src.replace(anchor, anchor + '\n'.join(L) + '\n')
# resources: 5 weight buffers need v[208:239]; ring/panels need LDS
if a.wbuf == 5:
    src = re.sub(r'\.amdhsa_accum_offset \d+', '.amdhsa_accum_offset 240', src)
    src = re.sub(r'\.amdhsa_next_free_vgpr \d+', '.amdhsa_next_free_vgpr 256', src)
    src = re.sub(r'\.vgpr_count:\s+\d+', '.vgpr_count:     240', src)
lds = max(55296, WL + 8192 * len(LW)) if a.compact else max(55296, a.ring * STAGE)
if a.loader or a.idle_waves:
    src = re.sub(r'\.max_flat_workgroup_size:\s+\d+', '.max_flat_workgroup_size: 256', src)
src = re.sub(r'\.amdhsa_group_segment_fixed_size \d+', f'.amdhsa_group_segment_fixed_size {lds}', src)
src = re.sub(r'\.group_segment_fixed_size:\s+\d+', f'.group_segment_fixed_size:   {lds}', src)
if a.preload14:
    src = re.sub(r'\.amdhsa_user_sgpr_count \d+', '.amdhsa_user_sgpr_count 16', src)
    src = re.sub(r'\.amdhsa_user_sgpr_kernarg_preload_length \d+', '.amdhsa_user_sgpr_kernarg_preload_length 14', src)
    src = re.sub(r'\.amdhsa_next_free_sgpr \d+', '.amdhsa_next_free_sgpr 102', src)
    src = re.sub(r'\.sgpr_count:\s+\d+', '.sgpr_count:     102', src)
open(a.out, 'w').write(src)
print('issued', len(issued), 'loads; lds', lds)
