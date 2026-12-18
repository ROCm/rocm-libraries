-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- std.lds: shared-memory (LDS) tile layouts and cooperative global -> LDS copies.
--
--   local lds = jitkc.import("std.lds")
--   local LA = lds.layout{rows = BM, cols = BK, pad = 8, buffers = 2}   -- padded, double-buffered
--   local As = LA:alloc("f16" [, extra [, name]])                       -- one static array (named: stable symbol)
--   local cp = lds.copy_plan{rows = BM, cols = BK, vec = 8, threads = NT, tid = tid}
--   local regs = cp:load_global(a, m0, K, k0, "vec<f16,8>")            -- rows m0.., columns k0..
--   cp:store(As, LA, buf, regs)                                         -- into buffer `buf`
--   local fa = LA:frag_base(W, ln, wave_row0)                            -- per-lane, once
--   local frag = W:load(As, LA:frag_at(fa, buf, 16 * i, kk))            -- a std.wmma fragment
--
-- Layouts (element offsets; `buf` selects one of `buffers` copies):
--   pad:     offset(buf, r, c) = buf * size + r * (cols + pad) + c. Padding a row-major [rows][K]
--            16-bit tile by 8 elements (16 B) removes the WMMA-fragment read conflicts on gfx11
--            (kb/gpu/gfx1151.md, VERIFIED).
--   swizzle: {swizzle = "xor", vec = v}: rows of `cols` elements (no pad), the v-element chunk index
--            XORed with (row mod chunks-per-row): offset = buf*size + r*cols + ((c/v) ^ (r % (cols/v)))*v + c%v.
--            Accesses must not cross a chunk (c % v + width <= v). Conflict-free column walks
--            without the padding's LDS cost.
--
--   rows_per_key = q (with swizzle = "xor"): the key is (r / q) % chunks, so it changes every q rows
--            (q rows of 16-bit cols elements = 128 B per key step on a 32-bank LDS: an implicit-GEMM
--            tile of 16-byte rows). Default q = 1.
--   swizzle = "auto": the target's LDS bank-conflict model (std.target lds(), the rows kb/tools/jitkc_lds.py
--            gates) picks the layout for the accesses the kernel makes; nothing else to choose:
--              local acc = {lds.frag_access(W), lds.copy_access{rows = BM, cols = BK, vec = 8, threads = NT}}
--              local LA = lds.layout{rows = BM, cols = BK, elem = "f16", buffers = 2, swizzle = "auto", accesses = acc}
--            LA.derived = {pad, swizzle, vec, rows_per_key, cycles, plain_cycles, label, align}: the choice, its predicted
--            LDS cycles (one instruction per access, or one per pair the compiler forms: layout_prices; summed) against the plain layout's, and the weakest evidence
--            label of the model entries used (VERIFIED / SOURCED / UNVERIFIED); align 8 when the layout's rows are
--            8-byte aligned and 16-byte accesses split into ds_read2_b64 / ds_write2_b64 (CDNA, RDNA; load_frag and copy_plan
--            stores then declare 8 bytes: L.max_align), else nil. lds.derive(p) returns the same
--            without building a layout; lds.layout_cost(fields, elem, accesses), lds.layout_prices (per access, with the
--            ds_read2_b64 / ds_write2_b64 pairs) and lds.cost(entry, addrs, dwords, wave) price a layout or one instruction. Accesses: {op = "read" | "write", run = elements a lane moves
--            in one instruction, wave, lanes = {[lane + 1] = {row, col} | false}}; frag_access(W) builds the std.mma
--            fragment reads (rows = the atom's M/N index, columns = K), copy_access the copy_plan stores.
--
-- Arena (kernel-owned LDS for several blocks):
--   local A = lds.arena{barrier = "lds", name = "smem"}   -- name (optional): the array's LDS symbol
--   local Ka = A:region("k", "f16", BN * D, "loop")       -- name, element type, count, phase
--   local Ra = A:region("red", "f32", NW, "epilogue")     -- another phase: overlays the first
--   A:alloc()                                             -- ONE jitkc.lds array; regions get .ptr (typed)
--   ... Ka.ptr ...;  A:enter("epilogue")                  -- barrier when the new phase reuses bytes
--   A:reserve(name, need) takes a block's lds_need() table {elem, count, phase}.
-- Regions of one phase are packed (16-byte aligned) in declaration order; each phase starts at byte 0, so
-- the array is the largest phase. Overlap is decided at compile time: enter() emits the barrier only when
-- the phase being left had regions (they may still be read by other waves) and the phase entered reuses
-- bytes. LDS symbols follow allocation order (or a name), never the program position.
--
-- gfx950 transposing read: lds.read_tr16(ptr, idx) -> vec<T,4> (ds_read_b64_tr_b16; T f16 / bf16 from
-- ptr's type); jitkc.require elsewhere.
--
-- Shifted window: lds.read_shifted(ptr, dword_base, nd, shift, align) -> vec<i32,nd>: nd dwords starting
-- `shift` bytes into a dword (a 16-bit window at an odd element): one aligned load, then v_alignbyte.
-- Copy plans: the tile is cut into `vec`-element chunks, chunk i = tid + n * threads goes to row
-- i / (cols/vec), column (i % (cols/vec)) * vec. When the chunk count is not a multiple of
-- `threads`, the last round carries `valid` (i1) and the caller must guard it (see :store, which
-- redirects idle stores to `dummy` when given).
-- Targets: all (plain offsets and loads); frag_base / frag_at / load_frag take any std.mma atom; swizzle = "auto"
-- on every target with an LDS model row (std.target), labelled by its evidence.
-- VERIFIED(hw) gfx1151 (std self-test; tests/kernels/gemm_blocks and gemm_sched through std.block.gemm).
-- Do not use when: the tile is written by buffer -> LDS DMA (lane-contiguous destinations: swizzle the
-- source address instead, kb/gpu/gfx950.md).

local M = {}
M.VERSION = 8

local Layout = {}
Layout.__index = Layout

function M.layout(p)
  if p.swizzle == "auto" then
    local d = M.derive(p)
    p = {rows = p.rows, cols = p.cols, pad = d.pad, buffers = p.buffers, swizzle = d.swizzle, vec = d.vec,
         rows_per_key = d.rows_per_key, derived = d}
  end
  local L = setmetatable({rows = p.rows, cols = p.cols, pad = p.pad or 0, buffers = p.buffers or 1,
                          swizzle = p.swizzle, vec = p.vec, rpk = p.rows_per_key, derived = p.derived,
                          max_align = p.derived and p.derived.align}, Layout)
  if L.swizzle then
    assert(L.swizzle == "xor" and L.vec and L.pad == 0, "std.lds: swizzle = \"xor\" needs vec and no pad")
    assert(L.cols % L.vec == 0, "std.lds: cols must be a multiple of vec")
  end
  L.stride = L.cols + L.pad            -- elements between rows
  L.size = L.rows * L.stride           -- elements per buffer
  L.total = L.size * L.buffers         -- elements to allocate
  return L
end

-- Allocates the layout (all buffers) as one static LDS array of `elem` (anywhere: the array is static).
-- name: an explicit LDS symbol name (jitkc.lds{name}), independent of the allocation order.
function Layout:alloc(elem, extra, name)
  if name then return jitkc.lds(elem, self.total + (extra or 0), {name = name}) end
  return jitkc.lds(elem, self.total + (extra or 0))
end

-- Element offset of (r, c) in buffer `buf`. Any argument may be a jkl number or a device value.
function Layout:offset(buf, r, c)
  if self.swizzle then
    local chunks = self.cols // self.vec
    local cv = c // self.vec                       -- emitted before the key (the binary depends on op order)
    local ch = cv ~ (self.rpk and ((r / self.rpk) % chunks) or (r % chunks))
    return buf * self.size + r * self.cols + ch * self.vec + c % self.vec
  end
  return buf * self.size + r * self.stride + c
end

-- WMMA fragment reads (std.wmma atom W, lanes ln). Split in two so the per-lane part is computed
-- once and every fragment of a K step is that base plus a compile-time constant (which the
-- backend folds into the ds_load offset):
--   local fa = LA:frag_base(W, ln, wave_row0)          -- once, outside the loops
--   W:load(As, LA:frag_at(fa, buf, 16 * i, kk))        -- 16-row block i, K column kk (jkl ints)
function Layout:frag_base(W, ln, row0)
  if self.swizzle then
    local row = row0 + ln.idx
    local key = self.rpk and ((row / self.rpk) % (self.cols // self.vec)) or (row % (self.cols // self.vec))
    return {row = row, k = W:k0(ln), key = key, rowoff = row * self.cols}
  end
  if W.k_lane_invariant then return (row0 + ln.idx) * self.stride end
  return (row0 + ln.idx) * self.stride + W:k0(ln)
end
function Layout:frag_at(base, buf, drow, k)
  if self.swizzle then return self:offset(buf, base.row + drow, k + base.k) end
  return buf * self.size + base + (drow * self.stride + k)
end

-- Loads the std.wmma fragment (16-row block at drow, K column k) from layout memory `ptr`, for
-- either layout. A swizzled fragment run spans k_per_lane / vec chunks at XOR-permuted places:
-- one `vec`-element load per chunk, joined. drow must be a multiple of the swizzle period
-- (cols / vec * rows_per_key rows) so the lane's key is unchanged: true for the 16-row blocks when that is <= 16.
function Layout:load_frag(W, ptr, base, buf, drow, k)
  if not self.swizzle then return W:load(ptr, self:frag_at(base, buf, drow, k), self.max_align) end
  local chunks = self.cols // self.vec
  assert(drow % (chunks * (self.rpk or 1)) == 0, "std.lds: load_frag drow must keep the swizzle key")
  if W.k_per_lane < self.vec then
    -- the run lies inside one chunk (derive keeps every run in a chunk): one load at its permuted place
    local kk = k + base.k
    local kc, kr
    if type(kk) == "number" then kc, kr = kk // self.vec, kk % self.vec else kc, kr = kk / self.vec, kk % self.vec end
    return W:load(ptr, buf * self.size + base.rowoff + drow * self.cols + (kc ~ base.key) * self.vec + kr)
  end
  local pieces = W.k_per_lane // self.vec
  local vt = "vec<" .. W.ab .. "," .. self.vec .. ">"
  local e, v = {}, nil
  for p = 0, pieces - 1 do
    local kc = (type(base.k) == "number" and (k + base.k) // self.vec or (base.k + k) / self.vec) + p
    local off = buf * self.size + base.rowoff + drow * self.cols + (kc ~ base.key) * self.vec
    v = ptr:load(off, vt, 16)
    for l = 0, self.vec - 1 do e[#e + 1] = v:extract(l) end
  end
  if pieces == 1 then return v end
  return jitkc.vec(table.unpack(e))
end

-- ---- derived layouts: the target's LDS bank-conflict model --------------------------------

local WIDTH_NAME = {[4] = "b32", [8] = "b64", [12] = "b96", [16] = "b128"}
local ELEM_BYTES = {i8 = 1, i16 = 2, f16 = 2, bf16 = 2, i32 = 4, f32 = 4, xf32 = 4}

local function parity(x)
  local p = 0
  while x > 0 do p = p ~ (x & 1); x = x >> 1 end
  return p
end

-- Cycles of one LDS instruction under the model entry m (std.target lds()[class]): addrs[lane + 1] is the lane's
-- byte address (false: inactive), dw its dwords, wave the lanes. The algorithm of kb/tools/jitkc_lds.py cost():
-- per pass and phase, the largest number of distinct dwords on one bank, summed, at least the entry's floor.
function M.cost(m, addrs, dw, wave)
  local nbank = m.period // 4
  local per = dw // m.passes
  local total = 0
  for p = 0, m.passes - 1 do
    local groups, order = {}, {}
    for lane = 0, wave - 1 do
      local a = addrs[lane + 1]
      if a then
        local key = 0
        for i, mask in ipairs(m.phase) do key = key | (parity(lane & mask) << (i - 1)) end
        local g = groups[key + 1]
        if not g then g = {}; groups[key + 1] = g; order[#order + 1] = key + 1 end
        for i = p * per, (p + 1) * per - 1 do
          local d = a // 4 + i
          local b = d % nbank + 1
          local seen = g[b]
          if not seen then seen = {n = 0, d = {}}; g[b] = seen end
          if not seen.d[d + 1] then seen.d[d + 1] = true; seen.n = seen.n + 1 end
        end
      end
    end
    for _, k in ipairs(order) do
      local mx, g = 0, groups[k]
      for b = 1, nbank do if g[b] and g[b].n > mx then mx = g[b].n end end
      total = total + mx
    end
  end
  return math.max(total, m.floor or 0)
end

-- Element offset of (r, c) (jkl integers) in a layout given by its fields {cols, pad, vec, rows_per_key}: the
-- formula of Layout:offset, buffer 0.
local function static_offset(f, r, c)
  if f.vec then
    local key = (r // (f.rows_per_key or 1)) % (f.cols // f.vec)
    return r * f.cols + ((c // f.vec) ~ key) * f.vec + c % f.vec
  end
  return r * (f.cols + (f.pad or 0)) + c
end

-- The price of each access of `accesses` (see below) on a layout given by its fields: a list, one entry per access,
-- {cls, cycles, addrs (byte address per lane, false when inactive), pair (index of the partner access), pair_cycles},
-- or nil when an access does not fit the layout (a run crossing a swizzle chunk, or an address the run's instruction
-- cannot take). A 16-byte access on a layout whose rows are 8-byte aligned (layout_align) is the compiler's split into
-- one ds_read2_b64 / ds_write2_b64 where the model has that class: {cls = "read2_b64" | "write2_b64", addrs (the low
-- half), split = {addrs (the high half, 8 bytes on), cycles = {low pass, high pass}}, cycles (the pair, at least its
-- floor)}; elsewhere such an access does not fit. Pairs: where the target's model has read2_b64 / write2_b64 (CDNA, RDNA),
-- two 8-byte accesses of the same op whose per-lane addresses differ by one constant become one ds_read2_b64 /
-- ds_write2_b64 (the constant a multiple of 8 up to 255 x 8 bytes) or ds_read2st64_b64 (a multiple of 512, up to
-- 255 x 512), as LLVM joins them: each access is one pass of the pair's rule (cycles), the pair costs the sum at least
-- the pair's floor (pair_cycles, on both). Pair and split classes come from measured model entries only (an entry
-- marked pending, not probed yet, is not used: the accesses are priced singly, or do not fit).
-- An access is paired with the first later unpaired access that can join it.
local function pass_cost(e, addrs, wave)
  return M.cost({phase = e.phase, period = e.period, passes = 1, floor = 0}, addrs, 2, wave)
end

-- The alignment in bytes (16 at most) every row start of a layout given by its fields has: the row pitch's, and the
-- XOR chunk's.
function M.layout_align(f, es)
  local function low(x) local a = 16; while a > 1 and x % a ~= 0 do a = a // 2 end; return a end
  local a = low((f.vec and f.cols or (f.cols + (f.pad or 0))) * es)
  if f.vec then a = math.min(a, low(f.vec * es)) end
  return a
end

function M.layout_prices(f, elem, accesses)
  local model = jitkc.import("std.target").lds()
  local es = ELEM_BYTES[elem] or error("std.lds: element type " .. tostring(elem))
  local la = M.layout_align(f, es)
  local out = {}
  for _, acc in ipairs(accesses) do
    local nb = acc.run * es
    local name = WIDTH_NAME[nb] or error("std.lds: an access of " .. nb .. " bytes a lane (4, 8, 12 or 16)")
    local align = nb == 12 and 16 or nb
    -- 16 bytes on a layout whose rows are 8-byte aligned: the compiler splits the access into the two 8-byte
    -- halves of one ds_read2_b64 / ds_write2_b64 (where the model has that class)
    local sp = model[acc.op .. "2_b64"]
    local split = nb == 16 and la == 8 and sp ~= nil and not sp.pending
    local addrs, narrow = {}, false
    for lane = 0, acc.wave - 1 do
      local rc = acc.lanes[lane + 1]
      if rc then
        if f.vec and rc[2] % f.vec + acc.run > f.vec then return nil end
        local a = static_offset(f, rc[1], rc[2]) * es
        if split then
          if a % 8 ~= 0 then return nil end
        elseif a % align ~= 0 then
          if nb ~= 8 or a % 4 ~= 0 then return nil end
          narrow = true                                   -- 8 bytes at 4-byte alignment: ds_read2_b32 / ds_write2_b32
        end
        addrs[lane + 1] = a
      else
        addrs[lane + 1] = false
      end
    end
    if split then
      local cls = acc.op .. "2_b64"
      local e = model[cls]
      local hi = {}
      for lane = 1, acc.wave do hi[lane] = addrs[lane] and addrs[lane] + 8 end
      local c0, c1 = pass_cost(e, addrs, acc.wave), pass_cost(e, hi, acc.wave)
      out[#out + 1] = {cls = cls, op = acc.op, wave = acc.wave, addrs = addrs, split = {addrs = hi, cycles = {c0, c1}},
                       cycles = math.max(c0 + c1, e.floor or 0)}
    else
      local cls = narrow and (acc.op .. "2_b32") or (acc.op .. "_" .. name)
      local m = model[cls] or error("std.lds: the target's LDS model has no " .. cls)
      out[#out + 1] = {cls = cls, op = acc.op, wave = acc.wave, addrs = addrs, cycles = M.cost(m, addrs, (nb + 3) // 4, acc.wave)}
    end
  end
  -- pairs of 8-byte accesses (see above)
  for i, x in ipairs(out) do
    if not x.pair and (x.cls == "read_b64" or x.cls == "write_b64") then
      for j = i + 1, #out do
        local y = out[j]
        if not y.pair and y.cls == x.cls and y.wave == x.wave then
          local d, same = nil, true
          for lane = 1, x.wave do
            local u, v = x.addrs[lane], y.addrs[lane]
            if (u == false) ~= (v == false) then same = false; break end
            if u then
              if d == nil then d = v - u elseif v - u ~= d then same = false; break end
            end
          end
          local ad = d and (d < 0 and -d or d)
          local pc
          if same and ad and ad > 0 then
            if ad % 8 == 0 and ad // 8 <= 255 then pc = x.op .. "2_b64"
            elseif ad % 512 == 0 and ad // 512 <= 255 then pc = x.op .. "2st64_b64" end
          end
          local e = pc and model[pc]
          if e and not e.pending then
            x.cls, y.cls, x.pair, y.pair = pc, pc, j, i
            x.cycles, y.cycles = pass_cost(e, x.addrs, x.wave), pass_cost(e, y.addrs, y.wave)
            local t = math.max(x.cycles + y.cycles, e.floor or 0)
            x.pair_cycles, y.pair_cycles = t, t
            break
          end
        end
      end
    end
  end
  return out
end

-- Predicted cycles of `accesses` on a layout given by its fields (layout_prices, a pair counted once), or nil when
-- an access does not fit it.
function M.layout_cost(f, elem, accesses)
  local p = M.layout_prices(f, elem, accesses)
  if not p then return nil end
  local total = 0
  for i, x in ipairs(p) do
    if not x.pair then total = total + x.cycles
    elseif x.pair > i then total = total + x.pair_cycles end
  end
  return total
end

-- Access descriptions for derive(): {op = "read" | "write", run = elements a lane moves in one instruction,
-- wave = lanes, lanes = {[lane + 1] = {row, col} or false}, frag = true for std.mma fragment reads}.
-- frag_access(W [, ksteps]): the A/B fragment reads of std.mma atom W from a row-major [rows][K] tile (row = the
-- lane's M/N index, K from W:k0), one access per instruction (runs longer than 16 bytes are cut into 16-byte loads),
-- for `ksteps` consecutive atom K steps (default 2 when a lane's run is 8 bytes, the reads LLVM pairs into
-- ds_read2_b64 on CDNA; else 1). The tile needs ksteps x W.k columns.
function M.frag_access(W, ksteps)
  assert(W.lanes_static, "std.lds.frag_access: the atom has no static lane map (lanes_static)")
  local es = ELEM_BYTES[W.ab] or error("std.lds.frag_access: element type " .. tostring(W.ab))
  local step = math.min(W.k_per_lane, 16 // es)
  -- 8-byte runs: two K steps by default, so the pairs the compiler forms (ds_read2_b64) are priced as such
  ksteps = ksteps or ((W.k_per_lane * es == 8) and 2 or 1)
  local out = {}
  for s = 0, ksteps - 1 do
    for k = 0, W.k_per_lane - 1, step do
      local lanes = {}
      for lane = 0, W.wave - 1 do
        local ln = W:lanes_static(lane)
        lanes[lane + 1] = {ln.idx, W:k0(ln) + k + s * W.k}
      end
      out[#out + 1] = {op = "read", run = math.min(step, W.k_per_lane - k), wave = W.wave, lanes = lanes, frag = true}
    end
  end
  return out
end

-- copy_access{rows, cols, vec, threads}: the stores of copy_plan with the same arguments (chunk i = tid + n * threads
-- to row i / (cols / vec), column (i % (cols / vec)) * vec), one access per wave and round.
function M.copy_access(p)
  local wave = target.wave_size
  local cpr = p.cols // p.vec
  local total = p.rows * cpr
  local out = {}
  for n = 0, (total + p.threads - 1) // p.threads - 1 do
    for w = 0, p.threads // wave - 1 do
      local lanes, any = {}, false
      for lane = 0, wave - 1 do
        local i = w * wave + lane + n * p.threads
        if i < total then lanes[lane + 1] = {i // cpr, (i % cpr) * p.vec}; any = true else lanes[lane + 1] = false end
      end
      if any then out[#out + 1] = {op = "write", run = p.vec, wave = wave, lanes = lanes} end
    end
  end
  return out
end

-- derive{rows, cols, elem, accesses}: the layout the target's LDS model predicts cheapest for `accesses` (a list of
-- access descriptions, or of lists of them). Candidates: the plain layout; XOR swizzles in chunks of the widest
-- run's bytes and narrower (chunks per row a power of two, every run inside one chunk) with rows_per_key 1, 2, 4,
-- ... below `rows` (fragment reads: one key period <= 16 rows, load_frag's rule); pads in steps of the widest run up
-- to 256 bytes; with 16-byte accesses, last, the pads of an odd multiple of 8 bytes (up to 248), on which the compiler
-- splits each 16-byte access into a ds_read2_b64 / ds_write2_b64 (priced as that pair where the model has it: on
-- CDNA a write2_b64 costs the ds_write_b128 floor and 8-byte fragment reads at a pitch of 8 x odd bytes are
-- conflict-free). The cheapest wins;
-- on a tie, the plain layout, then XOR before pad (pad before XOR on a target with 128 KB of LDS or more:
-- kb/gpu/cdna-common.md "LDS layout"), then the order above. Returns {pad, swizzle, vec, rows_per_key, cycles,
-- plain_cycles, label, align} (label: the weakest evidence label of the model entries it used; align: 8 when the
-- layout splits 16-byte accesses, the alignment Layout:load_frag and copy_plan stores then declare, else nil).
function M.derive(p)
  assert(p.rows and p.cols and p.elem and p.accesses, "std.lds.derive: needs rows, cols, elem and accesses")
  local acc = {}
  for _, a in ipairs(p.accesses) do
    if a.op then acc[#acc + 1] = a else for _, b in ipairs(a) do acc[#acc + 1] = b end end
  end
  assert(#acc > 0, "std.lds.derive: no accesses")
  local es = ELEM_BYTES[p.elem] or error("std.lds.derive: element type " .. tostring(p.elem))
  local widest, frag = 0, false
  for _, a in ipairs(acc) do
    widest = math.max(widest, a.run * es)
    frag = frag or a.frag
  end
  local step = (widest == 12 and 16 or widest) // es
  local xors, pads = {}, {}
  local cb = step * es
  while cb >= 4 do
    local v = cb // es
    local chunks = p.cols // v
    if v >= 1 and p.cols % v == 0 and chunks >= 2 and chunks & (chunks - 1) == 0 then
      local q = 1
      while q < p.rows and (not frag or chunks * q <= 16) do
        xors[#xors + 1] = {cols = p.cols, vec = v, rows_per_key = q > 1 and q or nil, swizzle = "xor"}
        q = q * 2
      end
    end
    cb = cb // 2
  end
  for pad = step, 256 // es, step do pads[#pads + 1] = {cols = p.cols, pad = pad} end
  local order = {{cols = p.cols, pad = 0}}
  local first, second = xors, pads
  if target.lds_bytes >= 131072 then first, second = pads, xors end
  for _, c in ipairs(first) do order[#order + 1] = c end
  for _, c in ipairs(second) do order[#order + 1] = c end
  -- 16-byte accesses on rows 8 bytes apart become the two halves of a ds_read2_b64 / ds_write2_b64 (where the model
  -- has those classes measured): pads in the 8-byte steps the pads above skip (an odd multiple of 8 bytes), last, so they
  -- win only when strictly cheaper
  if widest == 16 and 8 % es == 0 then
    for padb = 8, 256, 16 do order[#order + 1] = {cols = p.cols, pad = padb // es} end
  end
  local best, plain
  for i, c in ipairs(order) do
    local cy = M.layout_cost(c, p.elem, acc)
    if i == 1 then plain = cy end
    if cy and (not best or cy < best.cycles) then best = {f = c, cycles = cy} end
  end
  assert(best, "std.lds.derive: no candidate layout fits the accesses")
  local model = jitkc.import("std.target").lds()
  local label, rank = nil, 3
  local RANK = {UNVERIFIED = 0, SOURCED = 1, VERIFIED = 2}
  for _, x in ipairs(M.layout_prices(best.f, p.elem, acc)) do
    local m = model[x.cls]
    local l = m.label
    local head = l
    for i = 1, #l do if l:sub(i, i) == "(" then head = l:sub(1, i - 1); break end end
    if RANK[head] < rank then rank, label = RANK[head], l end
  end
  local f = best.f
  -- a layout that splits 16-byte accesses: their alignment (the copy stores and fragment loads declare it)
  local la = M.layout_align(f, es)
  return {pad = f.pad or 0, swizzle = f.swizzle, vec = f.vec, rows_per_key = f.rows_per_key,
          cycles = best.cycles, plain_cycles = plain, label = label,
          align = (widest == 16 and la < 16) and la or nil}
end

-- ---- gfx950 transposing read --------------------------------------------------------------

function M.read_tr16(ptr, idx)
  jitkc.require(jitkc.import("std.target").facts().has_ds_read_tr16, "std.lds: read_tr16 (ds_read_b64_tr_b16) is gfx950-only")
  local t = ptr:type()
  local e
  for i = 5, #t do if t:sub(i, i) == "," then e = t:sub(5, i - 1); break end end
  if e ~= "f16" and e ~= "bf16" then error("std.lds.read_tr16: needs a ptr<f16|bf16,lds>, got " .. t) end
  return jitkc.intrinsic("llvm.amdgcn.ds.read.tr16.b64.v4" .. e, "vec<" .. e .. ",4>", ptr:at(idx))
end

-- ---- shifted window ------------------------------------------------------------------------

-- read_shifted(ptr, dword_base, nd, shift, align): the nd dwords that start `shift` bytes (0-3: a jkl
-- number or a device i32) past dword `dword_base` of the LDS array `ptr` (element type of 1, 2 or 4 bytes;
-- dword_base counts 4-byte words from ptr). Returns vec<i32,nd> (i32 when nd is 1). One load of nd + 1
-- dwords at `align` bytes (default 4), then one v_alignbyte per dword; shift 0 as a jkl number loads nd
-- dwords and needs no alignbyte. The load instruction follows `align`: pass what the layout guarantees for
-- dword_base (kb/gpu/cdna-common.md, LDS layout).
local SHIFT_BYTES = {i8 = 1, i16 = 2, f16 = 2, bf16 = 2, i32 = 4, f32 = 4}

function M.read_shifted(ptr, dword_base, nd, shift, align)
  local t = ptr:type()
  local e
  for i = 5, #t do if t:sub(i, i) == "," then e = t:sub(5, i - 1); break end end
  local per = 4 // (SHIFT_BYTES[e] or error("std.lds.read_shifted: needs an LDS array of 1-, 2- or 4-byte elements, got " .. t))
  local function load(n)
    local m = n * per
    local v = ptr:load(dword_base * per, m == 1 and e or ("vec<" .. e .. "," .. m .. ">"), align or 4)
    local want = n == 1 and "i32" or ("vec<i32," .. n .. ">")
    if v:type() ~= want then v = v:bitcast(want) end
    return v
  end
  if shift == 0 then return load(nd) end
  local w = load(nd + 1)
  local sh = type(shift) == "number" and jitkc.const("i32", shift) or shift
  local function at(i) return jitkc.intrinsic("llvm.amdgcn.alignbyte", "i32", w:extract(i + 1), w:extract(i), sh) end
  if nd == 1 then return at(0) end
  local r = jitkc.splat(jitkc.const("i32", 0), nd)
  for i = 0, nd - 1 do r = r:insert(i, at(i)) end
  return r
end

-- ---- arena -----------------------------------------------------------------------------------

local BYTES = {i8 = 1, i16 = 2, f16 = 2, bf16 = 2, i32 = 4, f32 = 4, i64 = 8, f64 = 8}
local Arena = {}
Arena.__index = Arena

function M.arena(p)
  return setmetatable({regions = {}, phases = {}, order = {}, barrier = (p and p.barrier) or "lds", current = nil,
                       allocated = false, name = p and p.name}, Arena)
end

function Arena:region(name, elem, count, phase)
  if self.allocated then error("std.lds.arena: region '" .. name .. "' declared after alloc()") end
  if self.regions[name] then error("std.lds.arena: region '" .. name .. "' declared twice") end
  local eb = BYTES[elem] or error("std.lds.arena: element type " .. tostring(elem))
  phase = phase or "main"
  if not self.phases[phase] then self.phases[phase] = 0; self.order[#self.order + 1] = phase end
  local off = (self.phases[phase] + 15) // 16 * 16
  local r = {name = name, elem = elem, count = count, phase = phase, offset = off, bytes = count * eb}
  self.phases[phase] = off + r.bytes
  self.regions[name] = r
  return r
end

function Arena:reserve(name, need) return self:region(name, need.elem, need.count, need.phase) end

function Arena:bytes()
  local m = 0
  for _, ph in ipairs(self.order) do m = math.max(m, self.phases[ph]) end
  return (m + 15) // 16 * 16
end

-- Allocates the single LDS array (kernel top level) and gives every region its typed pointer.
function Arena:alloc()
  if self.allocated then error("std.lds.arena: alloc() called twice") end
  self.allocated = true
  local total = self:bytes()
  if total == 0 then return end
  self.base = self.name and jitkc.lds("i8", total, {name = self.name}) or jitkc.lds("i8", total)
  -- regions in phase order, then declaration order (deterministic)
  for _, ph in ipairs(self.order) do
    for _, r in ipairs(self:list(ph)) do
      r.ptr = self.base:at(r.offset):bitcast("ptr<" .. r.elem .. ",lds>")
    end
  end
  self.current = self.order[1]
end

function Arena:list(phase)
  local out = {}
  for _, ph in ipairs(self.order) do
    if ph == phase then
      -- declaration order: offsets ascend within a phase
      local rs = {}
      for _, nm in ipairs(self:names()) do
        local r = self.regions[nm]
        if r.phase == phase then rs[#rs + 1] = r end
      end
      table.sort(rs, function(a, b) return a.offset < b.offset end)
      return rs
    end
  end
  return out
end

function Arena:names()
  local ns = {}
  for k in pairs(self.regions) do ns[#ns + 1] = k end   -- sorted below
  table.sort(ns)
  return ns
end

function Arena:region_ptr(name)
  local r = self.regions[name] or error("std.lds.arena: no region '" .. tostring(name) .. "'")
  if not r.ptr then error("std.lds.arena: region '" .. name .. "' used before alloc()") end
  return r.ptr
end

-- Switches to `phase`: a barrier (opts.barrier or the arena's) when the phase left had regions and the
-- phase entered overlaps them in bytes (always, when both are non-empty: phases start at byte 0).
function Arena:enter(phase, opts)
  if not self.phases[phase] then error("std.lds.arena: unknown phase '" .. tostring(phase) .. "'") end
  local from = self.current
  if from ~= phase and from and self.phases[from] > 0 and self.phases[phase] > 0 then
    local b = (opts and opts.barrier) or self.barrier
    if b == "all" then jitkc.barrier() else jitkc.barrier(b) end
  end
  self.current = phase
end

local Plan = {}
Plan.__index = Plan

-- lds.copy_plan{rows, cols, vec, threads, tid}: this thread's chunks of a rows x cols tile.
-- Entries {r, c, valid}: r and c are device values (c in elements), valid is nil when every
-- thread has the chunk.
function M.copy_plan(p)
  local cpr = p.cols // p.vec
  local total = p.rows * cpr
  local rounds = (total + p.threads - 1) // p.threads
  local plan = setmetatable({vec = p.vec, entries = {}}, Plan)
  for i = 0, rounds - 1 do
    local c = p.tid + i * p.threads
    local valid = (i + 1) * p.threads > total and c:lt(total) or nil
    plan.entries[#plan.entries + 1] = {r = c / cpr, c = (c % cpr) * p.vec, valid = valid}
  end
  return plan
end

-- Global loads of the plan's chunks from a row-major matrix: element (row0 + r) * ld + col0 + c.
-- `vt` the vector type ("vec<f16,8>"), `align` bytes (default 16). Returns a jkl list.
-- An idle chunk of the last round (valid false) reads the tile's first chunk (row0, col0) instead of its own
-- place: the plan's rows past the tile are not the caller's memory (a 64 x 16 tile of 128 chunks on 256 threads
-- would read rows row0 + 64 .. row0 + 127, past the end of a 128-row matrix). Its value is never stored.
function Plan:load_global(ptr, row0, ld, col0, vt, align)
  local regs = {}
  for i, e in ipairs(self.entries) do
    local r, c = e.r, e.c
    if e.valid then
      local zero = jitkc.const("i32", 0)
      r, c = jitkc.select(e.valid, r, zero), jitkc.select(e.valid, c, zero)
    end
    regs[i] = ptr:load((row0 + r) * ld + col0 + c, vt, align or 16)
  end
  return regs
end

-- The same chunks through a std.buffer resource `res` over the matrix: the per-lane byte offset
-- ((row0 + r) * ld + c) * esize is loop-invariant when row0 and ld are, and col0 (a K-loop
-- position, wave-uniform) goes to the scalar offset: no per-iteration address VALU, one VGPR per
-- chunk. `esize` element bytes (default 2). Precompute the lane offsets once with
-- Plan:buffer_offsets(row0, ld, esize) outside the loop and pass them as `offs`.
function Plan:buffer_offsets(row0, ld, esize)
  local offs = {}
  for i, e in ipairs(self.entries) do offs[i] = ((row0 + e.r) * ld + e.c) * (esize or 2) end
  return offs
end
function Plan:load_buffer(res, offs, col0, vt, esize)
  local regs = {}
  for i = 1, #self.entries do regs[i] = res:load(offs[i], vt, col0 * (esize or 2)) end
  return regs
end

-- Stores the plan's chunks (regs from load_global) into layout L, buffer `buf`. Rounds with a
-- `valid` predicate store to `dummy` (a private LDS offset) when idle, if given, else are guarded
-- with jitkc.if_.
function Plan:store(ptr, L, buf, regs, align, dummy)
  align = align or 16
  if L.max_align and L.max_align < align then align = L.max_align end   -- a derived layout's row alignment
  for i, e in ipairs(self.entries) do
    local dst = L:offset(buf, e.r, e.c)
    if e.valid and dummy then
      ptr:store(jitkc.select(e.valid, dst, dummy), regs[i], align)
    elseif e.valid then
      jitkc.if_(e.valid, function() ptr:store(dst, regs[i], align) end)
    else
      ptr:store(dst, regs[i], align)
    end
  end
end

return M
