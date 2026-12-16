-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- std.block.gemm: a workgroup GEMM main loop over any std.mma matrix atom, split into stages (L4).
--
--   local gemm = jitkc.import("std.block.gemm")
--   local A = jitkc.import("std.mma").atom{ab = T}
--   local G = gemm.new{atom = A, bm = 128, bn = 128, bk = 32, waves_m = 2, waves_n = 2, tid = tid,
--                      a = a, lda = K, b = b, ldb = K, m0 = m0, n0 = n0, pad = 8, stages = 2}   -- top level
--   (lds = "auto" instead of pad: the target's LDS model derives each tile's pad / XOR swizzle, std.lds; fewer bank
--   conflicts, and less LDS can raise occupancy, which measured 0.69-1.80x against pad: kb/playbooks/gemm-wmma.md)
--   G:mainloop(k_begin, ktiles, {depth = 2, sched = "auto"})   -- std.pipeline.kloop over issue / commit / compute
--   G:store{ptr = c, ld = N, dtype = T, hook = "c"}           -- or G.C (a std.frag) for a custom epilogue
--
-- C (bm x bn, f32 accumulators) += A[m0.., k] * B[n0.., k]^T: A is M x K row-major, B is N x K row-major
-- (the "TN" layout every shipped GEMM uses). waves_m x waves_n waves each own a (bm/waves_m) x (bn/waves_n)
-- sub-tile of atoms. Stages (blocks are stage-split, L3 owns the order):
--   G:issue(k)          global loads of the A and B tiles at K offset k -> registers (std.copy)
--   G:commit(buf, regs) registers -> LDS buffer buf, then the LDS barrier (and one before it when stages = 1)
--   G:compute(buf)      every atom of the wave's sub-tile over the bk columns of LDS buffer buf (overlap = true:
--                       one schedule region that reads step s + 1's fragments while step s's MFMAs issue)
-- LDS: the block allocates its two layouts in new() (call it at kernel top level; G:lds_need() gives the
-- bytes for a std.lds arena plan). layout_a / layout_b (optional): a caller's layout for that operand instead of
-- the padded row-major one (any object with offset, frag_base, frag_at, load_frag and total, e.g. a k-major tile
-- whose fragment reads gather), allocated by the block in its place; the copy plan then targets it too. Barrier contract: commit ends with jitkc.barrier("lds"); compute
-- emits none; mainloop's prime commits tile 0 with its barrier.
-- Atom (gfx950 16-bit): an atom made without a shape (std.mma / std.mfma default) runs as its double-K form
-- (32x32x16 / 16x16x32: half the MFMAs for the tile at the same issue cycles each) where bk >= 32 is a multiple of
-- its K and every block-owned pad layout keeps 16-byte rows ((bk + pad) x element bytes a multiple of 16; lds = "auto"
-- and caller layouts always qualify); wide_k = false keeps the atom as given. M.atom(p) is the atom new(p) runs
-- (G.atom after new). A shape given explicitly is never changed.
-- K-major operands (a_kmajor / b_kmajor = true): that operand is stored K x M (K x N) in memory, rows lda (ldb)
-- elements apart, M (N) contiguous. The block keeps it k-major in LDS too (M.kmajor_layout: [K][rows + pad], the
-- copy plan's 16-byte chunks along the rows, no register transpose) and reads each fragment
--   "tr16"   gfx950 16-bit: ds_read_b64_tr_b16, k_per_lane / 4 reads a fragment (one per 4 K elements); the lane
--            map is the one the gfx950 attention V reads verified on hardware (kb/gpu/gfx950.md): lane l reads 8
--            bytes at K row k0 + 4 r + ((l >> 2) & 3), rows (idx - l % 16) + 4 (l & 3) .. + 3; each 16-lane group
--            gets them back transposed, lane l the K run of its own row
--   "gather" every target: one element-wide read per K element (k_per_lane reads a fragment: ds_read_u16 for
--            16-bit)
--   "regs"   MFMA atoms (asked for, never "auto"): no LDS tile; each wave loads its rows straight into registers
--            with the rows permuted (lane idx holds rows tm x idx + i), one load of tm (tn) consecutive rows per K
--            element, and packs the operands with v_perm; the outputs are mapped back (G:out_coord, G:store). For
--            a 16-bit operand on gfx942 (no transposing LDS read). Use register prefetch 1 (mainloop depth 1): at
--            depth 2 the tile's registers were copied each K tile (64 v_mov_b64 a 128x256 loop on gfx942).
-- (kmajor = "auto", the default: tr16 where the target has it and the atom's k_per_lane is a multiple of 4, else
-- gather). The pad comes from the target's LDS model (std.lds.cost over the fragment reads and the copy stores of
-- one K tile, pads 0 .. 64 elements in steps of 8; gfx950 tr16 at 128 or 256 rows: 32, conflict-free).
-- M.kmajor_layout{rows, bk, elem, atom, buffers, read, pad, threads} builds the same layout for a caller's own loader
-- (pass it as layout_a / layout_b; its :store_offset(buf, k, row) is the element offset of K row k, tile row `row`).
-- Accumulators (acc): "vgpr" (default: LLVM's choice, which keeps them in VGPRs and copies them to and from AGPRs
-- past 256 registers) | "agpr" (MFMA atoms: std.mfma acc_file = "agpr", one AGPR tuple per accumulator for the whole
-- loop; schedule hints keep their memory groups) | "auto" ("agpr" on gfx90a / gfx942 when the block's register
-- estimate, accumulators + two K steps of fragments + two tiles of loads + 48, passes 256; else, and on gfx950,
-- "vgpr").
-- Wave tiles past 64x128 need it: 128x128 of 32x32x8 f16 on gfx942 copied 280-336 accumulators a K loop in VGPR
-- form and none in AGPRs. Waits (std.mfma "Hazards"): the MFMAs are bare where both layouts read every fragment as
-- one load's result (unswizzled or one-chunk std.lds tiles, one-read tr16 k-major tiles; a caller's layout says
-- so with direct_frag), else each is preceded by s_nop 1; G:acc_enter() after VALU writes of the accumulators
-- (new's zeros, fold); G:acc_ready() before they are read (store, total and fold call it).
-- Hook contract: store passes every f32 element through jitkc.epilogue(hook, v, {m = row, n = col}).
-- Schedule (mainloop opts.sched): "none" (default: no hints) | "auto" (the target's measured rule, std.target
-- facts().sched_hotloop: never, or tiles with at least that many MMA issue cycles per wave and K tile) |
-- "hotloop" (always). "hotloop" makes the steady-state body one schedule region with
-- the pattern std.sched.hotloop derives from this tile (G:hotloop(): MFMAs and fragment loads per wave, global
-- loads and LDS stores per thread, the atom's issue_cycles), unless the register guard at sched_of says the
-- pattern would not fit the register file; numerically a no-op.
-- Evidence: the test kernels tests/kernels/gemm_blocks (all matrix-core families, split-K by two passes) and
-- tests/kernels/gemm_sched (gemm_sched_mfma, gemm_sched_wmma: the schedule's ISA order and timing).
-- Targets: wmma_gfx11, wmma_gfx12, wmma_gfx1250 (COMPILED), mfma (any std.mma matrix atom); "dot" declines
-- (jitkc.require).
-- Do not use when: K is not a multiple of bk (no K tail masking), or the operands need a transform on
-- the way to LDS (issue, transform, commit by hand).

local M = {}
M.VERSION = 11

local lds_mod, copy, frag, pipeline = jitkc.import("std.lds"), jitkc.import("std.copy"), jitkc.import("std.frag"),
                                      jitkc.import("std.pipeline")
local types = jitkc.import("std.types")

local G = {}
G.__index = G

-- The atom the block runs (header "Atom"): p.atom, or on gfx950 16-bit the double-K form of a default-shaped one.
local function widen(p)
  local A = p.atom
  if p.wide_k == false or not A.auto_shape or A.kind ~= "mfma" or A.mod0 or A.cbsz then return A end
  local mfma = jitkc.import("std.mfma")
  local sh = mfma.wide_shape(A.math, A.shape)
  if not sh then return A end
  local W = mfma.atom{ab = A.math, acc = A.acc, shape = sh}
  if p.bk < 32 or p.bk % W.k ~= 0 then return A end
  local own_a, own_b = not p.layout_a and not p.a_kmajor, not p.layout_b and not p.b_kmajor
  if p.lds ~= "auto" and ((p.bk + (p.pad or 8)) * types.bytes(W.ab)) % 16 ~= 0 and (own_a or own_b) then
    return A   -- a block-owned pad layout whose rows are not 16-byte aligned: 16-byte fragment reads would not be
  end
  W.auto_shape = true
  return W
end

-- Registers a lane needs for this block (the register guard's estimate, below): accumulators, two K steps of
-- fragments, two tiles of copy-plan loads (register prefetch depth 2), 48 for addresses and temporaries.
local function reg_need(p, A)
  local wm, wn = p.waves_m or 1, p.waves_n or 1
  local tm, tn = p.bm // (A.m * wm), p.bn // (A.n * wn)
  local nt = A.wave * wm * wn
  local vec = 16 // types.bytes(A.ab)
  local chunks = (p.bm * p.bk // vec + nt - 1) // nt + (p.bn * p.bk // vec + nt - 1) // nt
  return tm * tn * A.acc_slots + 2 * (tm + tn) * (types.bytes(A.frag_type) // 4) + 2 * chunks * 4 + 48, tm * tn * A.acc_slots
end

-- The atom new(p) runs (header "Atom", "Accumulators"): widened, then in the accumulator register file p.acc asks for.
function M.atom(p)
  local A = widen(p)
  local acc = p.acc or "vgpr"
  if acc == "vgpr" then return A end
  if acc ~= "agpr" and acc ~= "auto" then
    error("std.block.gemm: acc must be \"vgpr\", \"agpr\" or \"auto\", got " .. tostring(acc))
  end
  if A.kind ~= "mfma" or A.lowp or (A.blocks or 1) > 1 or A.mod0 or A.cbsz or A.acc_file == "agpr" then
    if acc == "agpr" and A.kind ~= "mfma" then
      error("std.block.gemm: acc = \"agpr\" needs an MFMA atom (CDNA), got " .. tostring(A.kind))
    end
    return A
  end
  if acc == "auto" then
    -- AGPR accumulators where the arch VGPRs cannot hold the block, on the targets where LLVM's VGPR form then
    -- copies or spills (gfx90a, gfx942: a 256x256 tile on 2x2 waves copied 336 accumulators a K tile, bf16 also
    -- spilled; AGPRs ran 1.01-2.03x, MI325X). gfx950: LLVM keeps that tile clean in VGPR form (no copies,
    -- VERIFIED(compiler)) and AGPRs ran 0.90-1.15x (MI355X): "auto" stays VGPR there.
    local need = reg_need(p, A)
    local name = jitkc.import("std.target").facts().name
    if target.agpr ~= "unified" or name == "gfx950" or need <= 256 then return A end
  end
  local W = jitkc.import("std.mfma").atom{ab = A.math, acc = A.acc, shape = A.shape, acc_file = "agpr"}
  W.auto_shape = A.auto_shape
  return W
end

-- ---- k-major tiles ([K][rows + pad]) --------------------------------------------------------------------------

local KM = {}
KM.__index = KM

-- LDS cycles of one K tile of a k-major tile under the target's model (std.lds.cost): the fragment reads of every
-- wave (reads, each priced at its lane addresses for K step 0, row block 0: the other steps and blocks shift every
-- lane by the same multiple of 32 bytes) and the copy plan's 16-byte stores (chunks of 8 rows at one K, consecutive
-- threads along the rows). stride in elements.
local function km_cycles(q, stride)
  local model = jitkc.import("std.target").lds()
  local W, es = q.atom, types.bytes(q.elem)
  local function entry(cls)
    local e = model[cls]
    if not e then return nil end
    return {phase = e.phase, period = e.period, passes = e.passes or 1, floor = e.floor or 0}
  end
  local total = 0
  -- fragment reads: per fragment and K step, `n` instructions of one lane pattern
  local addrs, cls, dw, n = {}, nil, nil, nil
  for lane = 0, W.wave - 1 do
    local ln = W:lanes_static(lane)
    if q.read == "tr16" then
      addrs[lane + 1] = ((W:k0(ln) + (lane >> 2) % 4) * stride + (ln.idx - lane % 16) + 4 * (lane % 4)) * es
    else
      addrs[lane + 1] = (W:k0(ln) * stride + ln.idx) * es
    end
  end
  if q.read == "tr16" then cls, dw, n = "read_tr16_b64", 2, W.k_per_lane // 4 else cls, dw, n = "read_b16", 1, W.k_per_lane end
  local e = entry(cls) or entry("read_b32")
  local frags = (q.rows // W.m) * (q.bk // W.k)        -- every wave's fragments of this operand, one K tile
  total = total + frags * n * lds_mod.cost(e, addrs, dw, W.wave)
  -- copy stores: 8-row (16-byte) chunks, thread t of round u at chunk t + u * threads
  local vec = 16 // es
  local cpr = q.rows // vec
  local chunks = cpr * q.bk
  local we = entry("write_b128")
  if we then
    for base = 0, chunks - 1, W.wave do
      local wa = {}
      for lane = 0, W.wave - 1 do
        local i = base + lane
        wa[lane + 1] = i < chunks and (((i // cpr) * stride + (i % cpr) * vec) * es) or false
      end
      total = total + lds_mod.cost(we, wa, 4, W.wave)
    end
  end
  return total
end

-- kmajor_layout{rows, bk, elem, atom, buffers = 2, read = "auto" | "tr16" | "gather", pad = nil (derived)}
function M.kmajor_layout(q)
  local W = q.atom
  local tr_ok = jitkc.import("std.target").facts().has_ds_read_tr16 and (q.elem == "f16" or q.elem == "bf16")
                and W.kind == "mfma" and W.k_per_lane % 4 == 0
  local read = q.read or "auto"
  if read == "auto" then read = tr_ok and "tr16" or "gather" end
  if read == "tr16" then
    jitkc.require(tr_ok, "std.block.gemm: tr16 k-major reads need gfx950, a 16-bit MFMA atom and k_per_lane % 4 == 0")
  elseif read ~= "gather" then
    error("std.block.gemm: kmajor read must be \"auto\", \"tr16\" or \"gather\", got " .. tostring(read))
  end
  local L = setmetatable({rows = q.rows, cols = q.bk, bk = q.bk, kmajor = true, read = read, elem = q.elem,
                          atom = W, buffers = q.buffers or 2}, KM)
  local pad, cyc = q.pad, nil
  if not pad then
    local plain
    for cand = 0, 64, 8 do
      local c = km_cycles(L, q.rows + cand)
      if cand == 0 then plain = c end
      if not cyc or c < cyc then pad, cyc = cand, c end
    end
    L.derived = {pad = pad, read = read, cycles = cyc, plain_cycles = plain}
  end
  L.pad = pad
  L.stride = q.rows + pad
  L.size = q.bk * L.stride
  L.total = L.size * L.buffers
  return L
end

function KM:alloc(elem) return jitkc.lds(elem, self.total) end
-- (r, c) = (tile row, K): the block's operand coordinates
function KM:offset(buf, r, c) return buf * self.size + c * self.stride + r end
function KM:store_offset(buf, k, r) return buf * self.size + k * self.stride + r end
-- the copy plan's view: rows = K, columns = tile rows
function KM:copy_view()
  local L = self
  return {offset = function(_, buf, r, c) return L:store_offset(buf, r, c) end}
end
function KM:frag_base(W, ln, row0)
  if self.read == "tr16" then
    local lane = ln.lane
    return row0 + (ln.idx - (lane & 15)) + (lane & 3) * 4 + (W:k0(ln) + ((lane / 4) & 3)) * self.stride
  end
  return row0 + ln.idx + W:k0(ln) * self.stride
end
function KM:frag_at(base, buf, drow, k) return buf * self.size + base + (drow + k * self.stride) end
function KM:reads_per_frag(W) return self.read == "tr16" and W.k_per_lane // 4 or W.k_per_lane end
function KM:load_frag(W, ptr, base, buf, drow, k)
  local at = self:frag_at(base, buf, drow, k)
  local e = {}
  if self.read == "tr16" then
    local tr16 = lds_mod.read_tr16
    if W.k_per_lane == 4 then return tr16(ptr, at) end
    for r = 0, W.k_per_lane // 4 - 1 do
      local v = tr16(ptr, at + 4 * r * self.stride)
      for j = 0, 3 do e[#e + 1] = v:extract(j) end
    end
  else
    if W.k_per_lane == 1 then return W:load(ptr, at) end
    for j = 0, W.k_per_lane - 1 do e[j + 1] = ptr:load(at + j * self.stride, W.ab, types.bytes(W.ab)) end
  end
  return jitkc.vec(table.unpack(e))
end

-- ---- register operands (kmajor = "regs": no LDS tile) ---------------------------------------------------------

-- A K-major operand (stored K x rows, rows contiguous) read from memory straight into the registers of the waves that
-- use it, as hipBLASLt does on gfx942 for its transposed 16-bit operand: no LDS tile, no LDS reads, the MFMA operands
-- packed in registers. The rows of a wave's sub-tile are permuted: lane idx of an atom holds rows per x idx + i for
-- the per = tm (tn) atoms i along that side, so each K element it needs is one load of `per` consecutive rows
-- (16 bytes at per = 8, 16-bit), and the operand of atom i takes element i of the k_per_lane loads of its K run
-- (VALU packing: v_perm). The block's outputs follow the permutation (G:out_coord; G:store applies it). Each wave
-- loads its own rows, so the waves along the other side load the same rows (from L2). Requires an MFMA atom, per a
-- power of two up to 16, the operand's leading dimension and origin multiples of per (aligned per-element loads).
local RO = {}
RO.__index = RO

local function reg_operand(q)
  local W = q.atom
  jitkc.require(W.kind == "mfma", "std.block.gemm: kmajor = \"regs\" needs an MFMA atom")
  local per = q.per
  assert(per >= 1 and per <= 16 and per & (per - 1) == 0, "std.block.gemm: kmajor = \"regs\" needs tm (tn) a power of two <= 16")
  return setmetatable({regs = true, kmajor = true, atom = W, bk = q.bk, ptr = q.ptr, ld = q.ld, origin = q.origin,
                       per = per, total = 0, direct_frag = false}, RO)
end
function RO:reads_per_frag() return 0 end
function RO:frag_base(W, ln, row0)
  self.ln, self.row0 = ln, row0
  return 0
end
-- Global loads of one K tile at K offset k: for each K step s and element e of the lane's run, `per` rows from row
-- row0 + per x idx (one load, or two of 8 at per = 16).
function RO:issue(k)
  local W, ln = self.atom, self.ln
  local es = types.bytes(W.ab)
  local chunk = math.min(self.per, 8)
  local vt = chunk == 1 and W.ab or ("vec<" .. W.ab .. "," .. chunk .. ">")
  local col = self.origin + self.row0 + ln.idx * self.per
  local regs = {}
  for s = 0, self.bk // W.k - 1 do
    for e = 0, W.k_per_lane - 1 do
      local kr = k + (s * W.k + e) + ln.grp * W.k_per_lane
      for c = 0, self.per - 1, chunk do
        regs[#regs + 1] = self.ptr:load(kr * self.ld + col + c, vt, chunk * es)
      end
    end
  end
  return regs
end
-- Keeps the tile's registers for the compute that follows (variables: they cross the loop's back edge).
function RO:commit(_, regs)
  if not self.vars then
    self.vars = {}
    for n, v in ipairs(regs) do self.vars[n] = jitkc.var(v:type(), v) end
    return
  end
  for n, v in ipairs(regs) do self.vars[n]:set(v) end
end
-- The operand of atom drow / m (n) at K column kk: element i of each load of its K run, packed.
function RO:load_frag(W, _, _, _, drow, kk)
  local i = drow // W.n
  local chunk = math.min(self.per, 8)
  local nch = self.per // chunk
  local s = kk // W.k
  local e = {}
  for x = 0, W.k_per_lane - 1 do
    local v = self.vars[(s * W.k_per_lane + x) * nch + i // chunk + 1]:get()
    e[#e + 1] = chunk == 1 and v or v:extract(i % chunk)
  end
  if #e == 1 then return e[1] end
  return jitkc.vec(table.unpack(e))
end

-- ---- gfx11 replicated halves built in registers (replicate = "xchg") ------------------------------------------

-- gfx11 WMMA takes every A / B fragment (16 K elements of one row) in both half-waves: lanes l and l + 16 hold the
-- same data, so each lane reads the whole 32-byte run from LDS (two 16-byte reads, twice the bytes gfx12 reads for
-- the same tile). half_xchg(L) reads half instead: half-wave h reads elements 8 h .. 8 h + 7 of its row (one 16-byte
-- read) and takes the other half from lane l ^ 16 (v_permlanex16, one a dword), each lane then placing the two
-- halves in K order (v_cndmask on the half): half the LDS bytes for 4 permlanex16 and 8 cndmask a fragment
-- (replicate = "xchg"). korder false (replicate = "xchg_k"): no cndmask, each lane keeps its own half first, so the
-- upper half-wave holds K 8..15, 0..7 for A and B alike; the products are unchanged because the instruction pairs
-- every A element with the B element of the same half-wave (VERIFIED(test): tests/test_gemm_sched.cpp on gfx1151 and
-- gfx1101). Timed, both forms are a loss or neutral against "lds" on gfx11 (VALU shares the vector ALU with WMMA;
-- kb/playbooks/gemm-wmma.md), so "lds" is the default. For an unswizzled std.lds tile (pad); other layouts are
-- returned as they are.
local function half_xchg(L, W, korder)
  if L.swizzle or L.regs or L.kmajor or not L.stride then return L end
  local shuffle = jitkc.import("std.shuffle")
  local X = setmetatable({xchg = true}, {__index = L})
  function X:frag_base(Wt, ln, row0)
    self.ln = ln
    return L.frag_base(self, Wt, ln, row0)
  end
  function X:load_frag(Wt, ptr, base, buf, drow, k)
    local ln = self.ln
    local at = self:frag_at(base, buf, drow, k)
    local half = Wt.k_per_lane // 2
    local own = ptr:load(at + ln.half * half, "vec<" .. Wt.ab .. "," .. half .. ">", math.min(16, half * types.bytes(Wt.ab)))
    local ow = own:bitcast("vec<i32," .. (half * types.bytes(Wt.ab) // 4) .. ">")
    local nd = half * types.bytes(Wt.ab) // 4
    local lo, hi = {}, {}
    for d = 0, nd - 1 do
      local o = ow:extract(d)
      local x = shuffle.xor16(o)
      if korder then
        lo[d + 1] = jitkc.select(ln.lo, o, x)
        hi[d + 1] = jitkc.select(ln.lo, x, o)
      else
        lo[d + 1], hi[d + 1] = o, x
      end
    end
    local all = {}
    for d = 1, nd do all[#all + 1] = lo[d] end
    for d = 1, nd do all[#all + 1] = hi[d] end
    return jitkc.vec(table.unpack(all)):bitcast(Wt.frag_type)
  end
  return X
end

-- Whether layout L reads each fragment of atom A as one load's result (no VALU between the load and the MFMA:
-- std.mfma's bare MFMA): an unswizzled std.lds layout, a swizzled one whose fragment fits one chunk, a k-major tile
-- read with one ds_read_b64_tr_b16; a caller's layout only when it says so (L.direct_frag).
local function direct_frag(L, A)
  if L.direct_frag ~= nil then
    if type(L.direct_frag) == "function" then return L:direct_frag(A) end
    return L.direct_frag
  end
  if L.kmajor then return L.read == "tr16" and A.k_per_lane == 4 end
  if L.reads_per_frag then return false end
  if L.swizzle then return A.k_per_lane <= (L.vec or 0) end
  return L.pad ~= nil and L.stride ~= nil
end

-- The two tile layouts: pad (default 8), or lds = "auto": std.lds derives each from the target's LDS model for the
-- accesses this block makes (the atom's fragment reads and the copy plan's 16-byte stores).
local function layouts(p, nt)
  local A, ST = M.atom(p), p.stages or 2
  if p.lds ~= "auto" then
    return lds_mod.layout{rows = p.bm, cols = p.bk, pad = p.pad or 8, buffers = ST},
           lds_mod.layout{rows = p.bn, cols = p.bk, pad = p.pad or 8, buffers = ST}
  end
  local vec = 16 // types.bytes(A.ab)
  local function one(rows)
    return lds_mod.layout{rows = rows, cols = p.bk, elem = A.ab, buffers = ST, swizzle = "auto",
                          accesses = {lds_mod.frag_access(A), lds_mod.copy_access{rows = rows, cols = p.bk, vec = vec,
                                                                                   threads = nt}}}
  end
  return one(p.bm), one(p.bn)
end

function M.lds_need(p)
  local esz = types.bytes(p.atom.ab)
  local per
  if p.a_kmajor or p.b_kmajor then
    local A, ST = M.atom(p), p.stages or 2
    local function one(rows, km_)
      if km_ and p.kmajor == "regs" then return 0 end
      if km_ then
        return M.kmajor_layout{rows = rows, bk = p.bk, elem = A.ab, atom = A, buffers = ST, read = p.kmajor}.total
      end
      if p.lds == "auto" then
        local LA, LB = layouts(p, A.wave * (p.waves_m or 1) * (p.waves_n or 1))
        return (rows == p.bm and LA or LB).total
      end
      return rows * (p.bk + (p.pad or 8)) * ST
    end
    per = one(p.bm, p.a_kmajor) + one(p.bn, p.b_kmajor)
  elseif p.lds == "auto" then
    local LA, LB = layouts(p, p.atom.wave * (p.waves_m or 1) * (p.waves_n or 1))
    per = LA.total + LB.total
  else
    per = (p.bm + p.bn) * (p.bk + (p.pad or 8)) * (p.stages or 2)
  end
  return {elem = p.atom.ab, count = per, bytes = per * esz, phase = p.phase or "main"}
end

function M.new(p)
  local A = M.atom(p)
  jitkc.require(A.kind == "mfma" or A.kind == "wmma_gfx11" or A.kind == "wmma_gfx12" or A.kind == "wmma_gfx1250",
              "std.block.gemm: needs a matrix atom (mfma / wmma), got " .. tostring(A.kind))
  if A.lowp then error("std.block.gemm: low-precision atoms (" .. A.ab .. ") have no element type for the LDS tiles") end
  jitkc.require((A.blocks or 1) == 1, "std.block.gemm: the atom is " .. tostring(A.blocks) .. " independent blocks (4x4x4)")
  local WMn, WNn = p.waves_m or 1, p.waves_n or 1
  local BM, BN, BK = p.bm, p.bn, p.bk
  if BM % (A.m * WMn) ~= 0 or BN % (A.n * WNn) ~= 0 or BK % A.k ~= 0 then
    error("std.block.gemm: bm / bn must be multiples of atom m / n times the waves, bk of atom k")
  end
  local ST = p.stages or 2
  local NT = A.wave * WMn * WNn
  local VEC = 16 // types.bytes(A.ab)
  local g = setmetatable({atom = A, bm = BM, bn = BN, bk = BK, stages = ST, nt = NT, tm = BM // (A.m * WMn),
                          tn = BN // (A.n * WNn), m0 = p.m0, n0 = p.n0, overlap = p.overlap}, G)
  local LA, LB = layouts(p, NT)
  local function km(rows, read)
    return M.kmajor_layout{rows = rows, bk = BK, elem = A.ab, atom = A, buffers = ST, read = read}
  end
  -- "regs": the operand goes from memory to registers, no LDS tile (register operand, below)
  local function ro(src, ld, origin, count)
    return reg_operand{atom = A, bk = BK, ptr = src, ld = ld, origin = origin, per = count}
  end
  if p.a_kmajor and not p.layout_a then LA = p.kmajor == "regs" and ro(p.a, p.lda, p.m0, BM // (A.m * WMn)) or km(BM, p.kmajor) end
  if p.b_kmajor and not p.layout_b then LB = p.kmajor == "regs" and ro(p.b, p.ldb, p.n0, BN // (A.n * WNn)) or km(BN, p.kmajor) end
  g.LA = p.layout_a or LA
  g.LB = p.layout_b or LB
  if p.a_kmajor or p.b_kmajor then
    jitkc.note("std.block.gemm.kmajor", {a = p.a_kmajor and g.LA.derived or nil, b = p.b_kmajor and g.LB.derived or nil})
  end
  if p.replicate == "xchg" or p.replicate == "xchg_k" then
    -- gfx11 WMMA: each half-wave reads half the fragment, the halves swapped across rows (half_xchg)
    jitkc.require(A.ab_replicated == true, "std.block.gemm: replicate = \"" .. p.replicate
                  .. "\" is for gfx11 WMMA atoms (replicated halves)")
    local korder = p.replicate == "xchg"
    g.LA, g.LB = half_xchg(g.LA, A, korder), half_xchg(g.LB, A, korder)
  elseif p.replicate ~= nil and p.replicate ~= "lds" then
    error("std.block.gemm: replicate must be \"lds\", \"xchg\" or \"xchg_k\", got " .. tostring(p.replicate))
  end
  if p.lds == "auto" then
    jitkc.note("std.block.gemm.lds", {a = g.LA.derived, b = g.LB.derived})
  end
  local function alloc(L)
    if L.regs then return nil end
    return L.alloc and L:alloc(A.ab) or jitkc.lds(A.ab, L.total)
  end
  g.As, g.Bs = alloc(g.LA), alloc(g.LB)
  local tid = p.tid
  -- a k-major operand's plan copies BK rows of K x bm (bn) elements: chunks along the tile rows
  local function plan(km_, rows, src, ld, S, L)
    if L.regs then return L end   -- its own issue / commit
    if km_ then
      return copy.plan{rows = BK, cols = rows, vec = VEC, threads = NT, tid = tid, src = src, ld = ld, lds = S,
                       layout = L:copy_view()}
    end
    return copy.plan{rows = rows, cols = BK, vec = VEC, threads = NT, tid = tid, src = src, ld = ld, lds = S, layout = L}
  end
  g.akm, g.bkm = p.a_kmajor or nil, p.b_kmajor or nil
  g.cpA = plan(g.akm, BM, p.a, p.lda, g.As, g.LA)
  g.cpB = plan(g.bkm, BN, p.b, p.ldb, g.Bs, g.LB)
  local wave, lane = tid / A.wave, tid % A.wave
  local wm, wn = wave / WNn, wave % WNn
  g.ln = A:lanes(A.kind == "mfma" and lane or tid)
  g.fa = g.LA:frag_base(A, g.ln, wm * (g.tm * A.m))
  g.fb = g.LB:frag_base(A, g.ln, wn * (g.tn * A.n))
  g.wrow, g.wcol = wm * (g.tm * A.m), wn * (g.tn * A.n)
  g.C = frag.zero(A, "c", {tm = g.tm, tn = g.tn, ln = g.ln})
  if A.asm_text then
    -- AGPR accumulators (std.mfma hazards): 2 waits after their zero writes; the MFMAs are bare where both
    -- operands are each one load's result (direct_frag), else each is preceded by its 2 waits
    g:acc_enter()
    if direct_frag(g.LA, A) and direct_frag(g.LB, A) then g.mma_opts = {direct = true} end
  end
  return g
end

function G:issue(k)
  local a = self.akm and self.cpA:issue(k, self.m0) or self.cpA:issue(self.m0, k)
  local b = self.bkm and self.cpB:issue(k, self.n0) or self.cpB:issue(self.n0, k)
  return {a, b}
end

function G:commit(buf, regs)
  if self.stages == 1 then jitkc.barrier("lds") end
  self.cpA:commit(buf, regs[1])
  self.cpB:commit(buf, regs[2])
  jitkc.barrier("lds")
end

-- One k-step's fragments (tm A, tn B operands) from LDS buffer buf at K column kk.
function G:fragments(buf, kk)
  local A = self.atom
  local af, bf = {}, {}
  for i = 0, self.tm - 1 do af[i] = A:operand(self.LA:load_frag(A, self.As, self.fa, buf, i * A.m, kk)) end
  for j = 0, self.tn - 1 do bf[j] = A:operand(self.LB:load_frag(A, self.Bs, self.fb, buf, j * A.n, kk)) end
  return af, bf
end

-- LDS read instructions of one k-step's fragments: a layout that gathers a fragment says how many reads it takes
-- (reads_per_frag), else one.
function G:step_reads()
  local function per(L) return L.reads_per_frag and L:reads_per_frag(self.atom) or 1 end
  return self.tm * per(self.LA) + self.tn * per(self.LB)
end

function G:compute(buf)
  local A = self.atom
  if self.overlap then return self:compute_overlapped(buf) end
  for kk = 0, self.bk - 1, A.k do
    local af, bf = {}, {}
    for i = 0, self.tm - 1 do af[i] = A:operand(self.LA:load_frag(A, self.As, self.fa, buf, i * A.m, kk)) end
    for j = 0, self.tn - 1 do bf[j] = A:operand(self.LB:load_frag(A, self.Bs, self.fb, buf, j * A.n, kk)) end
    frag.mma(self.C, af, bf, self.mma_opts)
  end
end

-- A schedule pattern without its MFMA groups, adjacent groups of one class joined (nil when nothing is left): the
-- pattern of a block with AGPR accumulators, whose inline-assembly MFMAs sched_group_barrier does not classify.
local function mem_only(pattern)
  local out = {}
  for _, g in ipairs(pattern) do
    if g[1] ~= "mfma" then
      local last = out[#out]
      if last and last[1] == g[1] and #g == 2 and #last == 2 then last[2] = last[2] + g[2]
      else out[#out + 1] = {table.unpack(g)} end
    end
  end
  if #out == 0 then return nil end
  return out
end

-- A fenced schedule region with `pattern`; with AGPR accumulators its memory groups only (mem_only).
local function region(self, pattern, fn)
  if self.atom.asm_text then
    pattern = mem_only(pattern)
    if not pattern then return fn() end
  end
  return jitkc.schedule(pattern, fn, {fence = true})
end

-- overlap (new{overlap = true}): one schedule region over the tile's k-steps in which the fragments of step s + 1
-- are read while the MFMAs of step s issue (two fragment sets live). An MFMA keeps the matrix pipe busy for tens of
-- cycles and a wave issues in order, so reads placed after a block of MFMAs start that much later; with them
-- spread between step s's MFMAs, LDS latency hides under MFMAs already queued. The pattern is derived from the
-- tile: step 0's reads, then per step tm x tn MFMAs each followed by its share of the next step's reads.
function G:compute_overlapped(buf)
  local A = self.atom
  local steps = self.bk // A.k
  local nm = self.tm * self.tn
  local reads = self:step_reads()
  local per = (reads + nm - 1) // nm
  local pattern = {{"ds_read", reads}}
  for s = 0, steps - 1 do
    for _ = 1, nm do
      pattern[#pattern + 1] = {"mfma", 1}
      if s < steps - 1 then pattern[#pattern + 1] = {"ds_read", per} end
    end
  end
  local carry = self.cv ~= nil
  if carry then table.remove(pattern, 1) end   -- step 0's fragments were read by the fused step before
  region(self, pattern, function()
    local af, bf
    if carry then af, bf = self:carried() else af, bf = self:fragments(buf, 0) end
    for s = 0, steps - 1 do
      local naf, nbf
      if s < steps - 1 then naf, nbf = self:fragments(buf, (s + 1) * A.k) end
      frag.mma(self.C, af, bf, self.mma_opts)
      af, bf = naf, nbf
    end
  end)
end

-- Carried fragments: step 0 of the next tile, read inside the fused step, kept in variables so they cross the
-- device loop's back edge (prime_fragments fills them before the loop; compute_fused reads and refills them, compute reads them).
function G:prime_fragments(buf)
  local af, bf = self:fragments(buf, 0)
  self.cv = {a = {}, b = {}}
  for i = 0, self.tm - 1 do self.cv.a[i] = jitkc.var(af[i]:type(), af[i]) end
  for j = 0, self.tn - 1 do self.cv.b[j] = jitkc.var(bf[j]:type(), bf[j]) end
end
function G:carried()
  local af, bf = {}, {}
  for i = 0, self.tm - 1 do af[i] = self.cv.a[i]:get() end
  for j = 0, self.tn - 1 do bf[j] = self.cv.b[j]:get() end
  return af, bf
end
function G:carry_set(af, bf)
  for i = 0, self.tm - 1 do self.cv.a[i]:set(af[i]) end
  for j = 0, self.tn - 1 do self.cv.b[j]:set(bf[j]) end
end

-- compute_fused(buf, nbuf, item): tile t's k-steps from LDS buffer buf with the caller's commit of tile t + 1 into
-- buffer nbuf inside one schedule region, and the tile's single barrier inside it too. item.emit() builds the LDS
-- writes (straight-line code), item.writes counts them; they are spread one group per MFMA slot over steps 0 ..
-- steps - 2 (after that slot's fragment reads). Before the last step's MFMAs: the barrier (the writes complete, the
-- other waves done reading nbuf two tiles ago); during them: tile t + 1's step-0 fragments from nbuf, carried to the
-- next compute. So per tile the matrix pipe waits only for the barrier's skew: no read latency at the tile start, no
-- separate write phase, one barrier instead of two. nbuf is never read in tile t, so the writes do not race it.
function G:compute_fused(buf, nbuf, item)
  assert(self.cv, "std.block.gemm: compute_fused needs prime_fragments before the loop")
  local A = self.atom
  local steps = self.bk // A.k
  local nm = self.tm * self.tn
  local reads = self:step_reads()
  local per = (reads + nm - 1) // nm
  local wslots = math.max(1, (steps - 1) * nm)
  local wper = (item.writes + wslots - 1) // wslots
  local pattern = {}
  local left = item.writes
  for s = 0, steps - 1 do
    for _ = 1, nm do
      pattern[#pattern + 1] = {"mfma", 1}
      pattern[#pattern + 1] = {"ds_read", per}
      if s < steps - 1 and left > 0 then
        local w = math.min(wper, left)
        pattern[#pattern + 1] = {"ds_write", w}
        left = left - w
      end
    end
  end
  local naf, nbf = region(self, pattern, function()
    local af, bf = self:carried()
    item.emit()
    if steps == 1 then jitkc.barrier("lds") end
    local xaf, xbf
    for s = 0, steps - 1 do
      local paf, pbf
      if s < steps - 1 then
        paf, pbf = self:fragments(buf, (s + 1) * A.k)
        if s == steps - 2 then jitkc.barrier("lds") end
      else
        xaf, xbf = self:fragments(nbuf, 0)
      end
      frag.mma(self.C, af, bf, self.mma_opts)
      af, bf = paf, pbf
    end
    return xaf, xbf
  end)
  self:carry_set(naf, nbf)
end

-- Chunked sums (split-independent results): chunked() gives the block a second accumulator set T (zero); fold()
-- adds the current chunk's accumulators into T in place (T = T + C, one add an element) and zeroes C; total() folds
-- the last chunk and returns T as a std.frag (in place of G.C for the store). With every chunk summed from zero and
-- the chunk sums added in chunk order, ((0 + P0) + P1) + ..., a tile computed in pieces at chunk boundaries and
-- reduced in that order gives the same bits as the tile computed whole. Without chunked(), G.C as before.
-- Accumulators just written by VALU (zero, fold) made safe for a bare MFMA (std.mfma acc_in).
function G:acc_enter()
  local A = self.atom
  if not A.asm_text then return end
  local vals = {}
  for i = 0, self.tm - 1 do
    for j = 0, self.tn - 1 do vals[#vals + 1] = self.C.vars[i][j]:get() end
  end
  local out = A:acc_in(vals)
  local n = 0
  for i = 0, self.tm - 1 do
    for j = 0, self.tn - 1 do n = n + 1; self.C.vars[i][j]:set(out[n]) end
  end
end

-- The accumulators made readable outside the MFMA chain (AGPR accumulators: the atom's waits, std.mfma acc_out);
-- every read of G.C in this block goes through it, and a caller that reads G.C itself calls it first.
function G:acc_ready()
  local A = self.atom
  if not A.acc_out or not A.asm_text then return self.C end
  local vals = {}
  for i = 0, self.tm - 1 do
    for j = 0, self.tn - 1 do vals[#vals + 1] = self.C.vars[i][j]:get() end
  end
  local out = A:acc_out(vals)
  local n = 0
  for i = 0, self.tm - 1 do
    for j = 0, self.tn - 1 do n = n + 1; self.C.vars[i][j]:set(out[n]) end
  end
  return self.C
end

function G:chunked()
  local A = self.atom
  self.T = frag.zero(A, "c", {tm = self.tm, tn = self.tn, ln = self.ln})
  return self
end
function G:fold()
  local A = self.atom
  self:acc_ready()
  for i = 0, self.tm - 1 do
    for j = 0, self.tn - 1 do
      self.T.vars[i][j]:set(self.T.vars[i][j]:get() + self.C.vars[i][j]:get())
      self.C.vars[i][j]:set(A:zero_acc())
    end
  end
  self:acc_enter()
end
function G:total()
  self:acc_ready()
  if not self.T then return self.C end
  local A = self.atom
  for i = 0, self.tm - 1 do
    for j = 0, self.tn - 1 do self.T.vars[i][j]:set(self.T.vars[i][j]:get() + self.C.vars[i][j]:get()) end
  end
  return self.T
end

-- One K tile's schedule (std.sched.hotloop) from this block's geometry: per wave tm x tn atoms over bk / k K
-- steps, one fragment load per atom row / column and K step, the copy plans' chunks per thread; depth (the
-- main loop's register prefetch) >= 2 means each LDS store writes registers loaded one step earlier.
function G:hotloop(depth)
  local A = self.atom
  local ksteps = self.bk // A.k
  local fbytes = types.bytes(A.frag_type)
  -- a layout that reads a fragment in several instructions (k-major tiles: reads_per_frag) counts those
  local function reads(n, L)
    if L.reads_per_frag then return n * ksteps * L:reads_per_frag(A) end
    return n * ksteps * ((fbytes + 15) // 16)
  end
  local function rbytes(L)
    if L.reads_per_frag then return math.max(2, fbytes // L:reads_per_frag(A)) end
    return math.min(16, fbytes)
  end
  return jitkc.import("std.sched").hotloop{
    mma = self.tm * self.tn * ksteps, ksteps = ksteps, mma_cycles = A.issue_cycles, carried = (depth or 1) >= 2,
    ds_read = {reads(self.tm, self.LA), reads(self.tn, self.LB)}, read_bytes = {rbytes(self.LA), rbytes(self.LB)},
    vmem = {#self.cpA.entries, #self.cpB.entries}, ds_write = {#self.cpA.entries, #self.cpB.entries},
  }
end

-- The schedule mode of opts.sched: nil when the main loop gets no hints.
local function sched_of(self, opts)
  local mode = (opts and opts.sched) or "none"
  if mode == "none" then return nil end
  if mode == "auto" then
    -- the target's measured rule: never (false), or from this many MMA issue cycles per wave and K tile
    local min = jitkc.import("std.target").facts().sched_hotloop
    if min == false then return nil end
    local A = self.atom
    if (A.issue_cycles or 0) * self.tm * self.tn * (self.bk // A.k) < min then return nil end
  elseif mode ~= "hotloop" then
    error("std.block.gemm: sched must be \"none\", \"auto\" or \"hotloop\", got " .. tostring(mode))
  end
  local depth = (opts and opts.depth) or 1
  if self.LA.regs or self.LB.regs then
    -- a register operand (kmajor = "regs") has no LDS stores or fragment reads for the pattern to place
    jitkc.note("std.sched.hotloop", {form = "off", reason = "register operand"})
    return nil
  end
  -- A copy plan whose last round is partial guards its idle chunks with a device if (std.copy valid): the step is not
  -- straight-line code, which a schedule region must be (a 288-row tile on 256 threads: 4.5 rounds)
  for _, cp in ipairs({self.cpA, self.cpB}) do
    for _, e in ipairs(cp.entries) do
      if e.valid then
        jitkc.note("std.sched.hotloop", {form = "off", reason = "guarded copy rounds"})
        return nil
      end
    end
  end
  -- Register guard: the pattern keeps two K steps of fragments and the global loads in flight live at once. When
  -- accumulators + 2 steps of fragments + the load registers (x2 when carried) + 48 for addresses and temporaries
  -- reach the lane's register file (256 VGPRs wave32, 512 VGPRs + AGPRs CDNA), the loop gets no hints. Measured:
  -- gfx1151 128 x 64 x 64 (estimate 304) spilled 90 VGPRs with the pattern and ran 2.0-2.5x slower than none;
  -- gfx1201 128 x 64 x 64 (estimate 256) spilled 7 (VERIFIED(compiler)).
  local A = self.atom
  local fbytes = types.bytes(A.frag_type)
  local chunks = #self.cpA.entries + #self.cpB.entries
  local need = self.tm * self.tn * A.acc_slots + 2 * (self.tm + self.tn) * (fbytes // 4)
               + (depth >= 2 and 2 or 1) * chunks * 4 + 48
  if need >= (A.wave == 64 and 512 or 256) then
    jitkc.note("std.sched.hotloop", {form = "off", registers = need})
    return nil
  end
  local H = self:hotloop(depth)
  if A.asm_text then
    -- AGPR accumulators: the MFMAs are inline assembly, which sched_group_barrier does not classify; the pattern
    -- keeps its memory groups (where the reads, loads and stores go), the MFMAs stay in program order between them
    H.pattern = mem_only(H.pattern)
    if not H.pattern then return nil end
  end
  jitkc.note("std.sched.hotloop", {form = H.form, registers = need, pattern = H.pattern, agpr = A.asm_text and true or nil})
  return H
end

-- ktiles (device) tiles of bk starting at element k_begin; opts.depth = register prefetch (std.pipeline.kloop;
-- ktiles must be a multiple of depth and >= depth: put it in the descriptor's applicability); opts.sched (header).
function G:mainloop(k_begin, ktiles, opts)
  local ST = self.stages
  pipeline.kloop{
    tiles = ktiles, depth = (opts and opts.depth) or 1, schedule = sched_of(self, opts),
    load = function(t) return self:issue(k_begin + t * self.bk) end,
    compute = function(t) self:compute(ST == 1 and 0 or t % ST) end,
    commit = function(t, regs) self:commit(ST == 1 and 0 or t % ST, regs) end,
  }
end

-- Element-wise epilogue: rows m0 + wave row + tile row, columns likewise; f32 through the hook, then dtype.
function G:store(p)
  self:acc_ready()
  if self.LB.regs and not self.LA.regs and not p.hook and not p.valid and not p.coords then
    -- B in registers: a lane holds the tn consecutive columns tn x idx .. + tn - 1 of each accumulator row (one per
    -- atom j): one tn-element store a row, not tn element stores tn columns apart (the element stores of a wave hit
    -- tn times the cache lines; a conv tile with them ran 2.7x its pick, not measured apart). The output's base and row
    -- pitch are multiples of tn elements (the store claims tn x element bytes of alignment, at most 16).
    local A, ln, tn = self.atom, self.ln, self.tn
    local col = self.n0 + self.wcol + ln.idx * tn
    local vt = tn == 1 and p.dtype or ("vec<" .. p.dtype .. "," .. tn .. ">")
    local align = math.min(16, tn * types.bytes(p.dtype))
    for i = 0, self.tm - 1 do
      for sl = 0, A.acc_slots - 1 do
        local row = self.m0 + self.wrow + A:c_row(ln, sl) + i * A.m
        local e = {}
        for j = 0, tn - 1 do
          local v = self.C.vars[i][j]:get()
          e[j + 1] = (A.acc_slots == 1 and v or v:extract(sl)):cast(p.dtype)
        end
        p.ptr:store(row * p.ld + col, tn == 1 and e[1] or jitkc.vec(table.unpack(e)), align)
      end
    end
    return
  end
  local map
  if self.LA.regs or self.LB.regs then map = function(i, j, r, c) return self:out_coord(i, j, r, c) end end
  frag.store(self.C, {ptr = p.ptr, ld = p.ld, row0 = self.m0 + self.wrow, col0 = self.n0 + self.wcol, dtype = p.dtype,
                      hook = p.hook, coords = p.coords, valid = p.valid, map = map})
end

-- An accumulator element's place in the wave's tile: atom (i, j), its tile coordinates (r, c) as std.frag.each gives
-- them (r = i x m + row in the atom, c = j x n + column in the atom). A register operand (kmajor = "regs") permutes
-- its side: lane idx holds rows (columns) per x idx + i (j), so the element of atom i at atom row rho is row
-- tm x rho + i (and likewise for columns). Others: (r, c) as they are.
function G:out_coord(i, j, r, c)
  local A = self.atom
  if self.LA.regs then r = self.tm * (r - i * A.m) + i end
  if self.LB.regs then c = self.tn * (c - j * A.n) + j end
  return r, c
end

return M
