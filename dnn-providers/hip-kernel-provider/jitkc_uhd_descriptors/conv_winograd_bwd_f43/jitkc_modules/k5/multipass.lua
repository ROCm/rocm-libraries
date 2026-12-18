-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- k5.multipass: the multipass Winograd F(m,3) (port of the hip kernel provider's ConvWinogradCore.h passes:
-- k5FilterTransform, k5InputTransform, k5Gemm, k5OutputTransform). P = A^2 Winograd positions, T = tiles of the
-- launch (its `ni` images), cgi = ci / G, cgo = co / G:
--   filter  wt -> U[G][P][cgo][cgi] (operand type = the I/O dtype, rounded once after the f32 transform)
--   input   src -> V[G][P][cgi][T]  (operand type)
--   main    M[G][P][cgo][T] (f32) = U[g][p] (cgo x cgi) * V[g][p] (cgi x T), batch G * P, f32 accumulate
--   output  M -> dst (A^T M A, outputs whose window is all padding exactly 0, fused epilogue at hook "y")
--
--   jitkc.import("k5.multipass").run(E)   -- E: the descriptor's params by name, plus E.knob, E.epilogue
--
-- Differences from the original: the transforms read and write the graph's activations and filter through their
-- strides (s_*, d_*, f_*), so no variant of this form stages; the layout knob keeps the original's thread mapping
-- (nchw: 64 tiles x 4 channels, tile-fast; nhwc: 16 x 16, channel-fast through an LDS transpose). The filter pass
-- runs one (o, i) pair a thread with i fastest (the original stages 16 x 16 filter blocks through LDS). Offsets into
-- the tensors and the workspace are 64-bit; the GEMM indexes within one batch matrix in 32 bits (applicability:
-- cgo cgi, cgi T and cgo T below 2^31).

local W = jitkc.import("k5.wino")
local shuffle = jitkc.import("std.shuffle")

local M = {}

local I32, I64, F32 = "i32", "i64", "f32"

local function to_f32(v, dt)
  return dt == "f32" and v or v:cast(F32)
end

local function from_f32(v, dt)
  return dt == "f32" and v or v:cast(dt)
end

-- Tile t of the launch -> (column, row, image).
local function tile_of(E, t)
  local twc = t % E.tw
  local r = t / E.tw
  return twc, r % E.th, r / E.th
end

local function filter_stage(E)
  local knob = E.knob
  local m, dir, DT = knob.m, knob.direction, knob.dtype
  local T = W.tile(m)
  local P = T.P
  local cgi, cgo = E.ci / E.G, E.co / E.G
  local total = cgo * cgi * E.G
  local B = jitkc.block_size(0)
  local first = jitkc.block_id(0) * B + jitkc.thread_id(0)
  local step = jitkc.num_groups(0) * B
  jitkc.for_(first, total, step, function(idx)
    local i = idx % cgi
    local rest = idx / cgi
    local o = rest % cgo
    local g = rest / cgo
    local f = W.gather_filter(E, m, dir, g, o, i)
    local u = W.filter_tile(m, f)
    local ps = cgo:cast(I64) * cgi:cast(I64)
    local base = g:cast(I64) * P * ps + o:cast(I64) * cgi:cast(I64) + i:cast(I64)
    for p = 0, P - 1 do
      E.u[base + ps * p] = from_f32(u[p], DT)
    end
  end)
end

local function input_stage(E)
  local knob = E.knob
  local m, dir, DT = knob.m, knob.direction, knob.dtype
  local mode = W.mode(m, dir)
  local T = W.tile(m)
  local A, P, MM = T.A, T.P, T.M
  local nchw = knob.layout == "nchw"
  local TB = nchw and 64 or 16
  local CB = 256 // TB
  jitkc.require(jitkc.block_size(0) == 256, "conv_winograd input: 256 lanes")
  local cgi = E.ci / E.G
  local g = jitkc.block_id(2)
  local t0 = jitkc.block_id(0) * TB
  local c0 = jitkc.block_id(1) * CB
  local tid = jitkc.thread_id(0)
  local tl = nchw and (tid % TB) or (tid / CB)
  local cl = nchw and (tid / TB) or (tid % CB)
  local t = t0 + tl
  local c = c0 + cl
  local valid = jitkc.and_(t:lt(E.tiles), c:lt(cgi))
  local twc, thc, img = tile_of(E, jitkc.select(valid, t, jitkc.const(I32, 0)))
  local cc = g * cgi + jitkc.select(valid, c, jitkc.const(I32, 0))
  local zero = jitkc.const(F32, 0.0)
  local d = {}
  for i = 0, A - 1 do
    for j = 0, A - 1 do
      local off, ok = W.in_offset(E, mode, img, cc, thc * MM + i, twc * MM + j)
      ok = jitkc.and_(ok, valid)
      local v = to_f32(E.src[jitkc.select(ok, off, jitkc.const(I64, 0))], DT)
      d[i * A + j] = jitkc.select(ok, v, zero)
    end
  end
  local v = W.input_tile(m, d)
  local ps = cgi:cast(I64) * E.tiles:cast(I64)
  local gbase = g:cast(I64) * P * ps
  if nchw then
    jitkc.if_(valid, function()
      local at = gbase + c:cast(I64) * E.tiles:cast(I64) + t:cast(I64)
      for p = 0, P - 1 do
        E.v[at + ps * p] = from_f32(v[p], DT)
      end
    end)
  else
    local PITCH = TB + 1
    local s = jitkc.lds(F32, P * CB * PITCH, {name = "vstage"})
    for p = 0, P - 1 do
      s[(p * CB + cl) * PITCH + tl] = v[p]
    end
    jitkc.barrier("lds")
    local tl2, cl2 = tid % TB, tid / TB
    local t2, c2 = t0 + tl2, c0 + cl2
    jitkc.if_(jitkc.and_(t2:lt(E.tiles), c2:lt(cgi)), function()
      local at = gbase + c2:cast(I64) * E.tiles:cast(I64) + t2:cast(I64)
      for p = 0, P - 1 do
        E.v[at + ps * p] = from_f32(s[(p * CB + cl2) * PITCH + tl2], DT)
      end
    end)
  end
end

-- One output: forward-form virtual channel kk (over all groups) at virtual (oh, ow) of image img, written in place
-- (modes 0, 1) or phase-scattered into dx (mode 2); outputs whose window is all padding are exactly 0. The fused
-- epilogue (forward) runs on that value before the single rounding. PyTorch's NaN / Inf: callers run their stores
-- under M.guard, which rewrites the non-finite ones afterwards.
local function store_out(E, mode, img, kk, oh, ow, val)
  local DT = E.knob.dtype
  local zero = jitkc.const(F32, 0.0)
  if mode == 2 then
    local phase = kk & 3
    local ch = kk >> 2
    local h = oh * 2 + (phase >> 1) - E.xph
    local w = ow * 2 + (phase & 1) - E.xpw
    local inside = jitkc.and_(jitkc.and_(h:ge(0), h:lt(E.xh)), jitkc.and_(w:ge(0), w:lt(E.xw)))
    jitkc.if_(inside, function()
      local live = W.live_bwd2(E, h, w)
      local off = img:cast(I64) * E.d_n + ch:cast(I64) * E.d_c + h:cast(I64) * E.d_h + w:cast(I64) * E.d_w
      if E.sticky then E.sticky:set(jitkc.fma(val, zero, E.sticky:get())) end
      E.dst[off] = from_f32(jitkc.select(live, val, zero), DT)
    end)
    return
  end
  if E.sticky then E.sticky:set(jitkc.fma(val, zero, E.sticky:get())) end
  local live = W.live(E, mode, oh, ow)
  local out = jitkc.select(live, val, zero)
  if E.knob.direction == "fwd" then
    out = E.epilogue(out, (E.n0 + img):cast(I64), kk:cast(I64), oh:cast(I64), ow:cast(I64))
  end
  local off = img:cast(I64) * E.d_n + kk:cast(I64) * E.d_c + oh:cast(I64) * E.d_h + ow:cast(I64) * E.d_w
  E.dst[off] = from_f32(out, DT)
end
M.store_out = store_out

-- PyTorch's value of one output (k5.wino exact), written where store_out writes it (rare path).
local function store_exact(E, mode, img, kk, oh, ow)
  local DT = E.knob.dtype
  if mode == 2 then
    local phase = kk & 3
    local ch = kk >> 2
    local h = oh * 2 + (phase >> 1) - E.xph
    local w = ow * 2 + (phase & 1) - E.xpw
    local inside = jitkc.and_(jitkc.and_(h:ge(0), h:lt(E.xh)), jitkc.and_(w:ge(0), w:lt(E.xw)))
    jitkc.if_(inside, function()
      local off = img:cast(I64) * E.d_n + ch:cast(I64) * E.d_c + h:cast(I64) * E.d_h + w:cast(I64) * E.d_w
      E.dst[off] = from_f32(W.exact(E, mode, img, ch, h, w), DT)
    end)
    return
  end
  local out = W.exact(E, mode, img, kk, oh, ow)
  if E.knob.direction == "fwd" then
    out = E.epilogue(out, (E.n0 + img):cast(I64), kk:cast(I64), oh:cast(I64), ow:cast(I64))
  end
  E.dst[img:cast(I64) * E.d_n + kk:cast(I64) * E.d_c + oh:cast(I64) * E.d_h + ow:cast(I64) * E.d_w] = from_f32(out, DT)
end

-- PyTorch's NaN / Inf for a persistent kernel. Its stores (store_out, out_write, guard) inside M.sticky_stores fold
-- every value into a probe local to that item's epilogue (probe + v x 0, one FMA an output, no branch); a NaN probe
-- in any lane sets the wave's flag (a ballot an item, into one SGPR carried through the loop). After the persistent
-- loop, a wave whose flag is set runs walk(visit) on its lanes: walk re-walks the lane's outputs (the loop's own
-- mapping, rolled) calling visit(img, kk, oh, ow), which reads the output back and rewrites a non-finite one with
-- the direct sum (store_exact). No VGPR of it is live across the main loop: a probe and the thread id carried
-- through the loop took fused f32 from 128 to 131 VGPRs (4 -> 3 waves a SIMD, 10 % on gfx950 68837451), and in-loop
-- fix-up passes cost 12 % (68837090). M.sticky_begin(E) before the loop, M.sticky_stores(E, fn) around each item's
-- stores, M.sticky_end(E, mode, walk) after the loop.
-- The thread id after a persistent loop without keeping it live through the loop: the wave index (an SGPR, read
-- before the loop) times the wave size plus the lane (mbcnt). M.sticky_begin records the wave; M.thread_after(E)
-- rebuilds the id (the fix-up's walks use it).
function M.thread_after(E)
  local ws = target.wave_size
  local lo = jitkc.intrinsic("llvm.amdgcn.mbcnt.lo", I32, jitkc.const(I32, -1), jitkc.const(I32, 0))
  local lane = ws == 64 and jitkc.intrinsic("llvm.amdgcn.mbcnt.hi", I32, jitkc.const(I32, -1), lo) or lo
  return E.wave0 * ws + lane
end
function M.sticky_begin(E)
  E.wave0 = jitkc.uniform(jitkc.thread_id(0) / target.wave_size)
  E.nfflag = jitkc.var(I32, jitkc.const(I32, 0))
end
function M.sticky_stores(E, fn)
  if not E.nfflag then return fn() end
  E.sticky = jitkc.var(F32, jitkc.const(F32, 0.0))
  fn()
  local probe = E.sticky:get()
  E.sticky = nil
  local any = shuffle.ballot(jitkc.fcmp("uno", probe, probe)):ne(0)
  local hit = jitkc.select(any, jitkc.const(I32, 1), jitkc.const(I32, 0))
  E.nfflag:set(jitkc.uniform(E.nfflag:get() | hit))
end
function M.sticky_end(E, mode, walk)
  local DT = E.knob.dtype
  local flag = E.nfflag:get()
  E.nfflag = nil
  jitkc.if_(flag:ne(0), function()
    jitkc.fence("acq_rel", "workgroup")             -- the lane's stores before its reads of them
    walk(function(img, kk, oh, ow)
      local inside, off
      if mode == 2 then
        local phase = kk & 3
        local h = oh * 2 + (phase >> 1) - E.xph
        local w = ow * 2 + (phase & 1) - E.xpw
        inside = jitkc.and_(jitkc.and_(h:ge(0), h:lt(E.xh)), jitkc.and_(w:ge(0), w:lt(E.xw)))
        off = img:cast(I64) * E.d_n + (kk >> 2):cast(I64) * E.d_c + h:cast(I64) * E.d_h + w:cast(I64) * E.d_w
      else
        inside = jitkc.and_(oh:lt(E.ho), ow:lt(E.wo))
        off = img:cast(I64) * E.d_n + kk:cast(I64) * E.d_c + oh:cast(I64) * E.d_h + ow:cast(I64) * E.d_w
      end
      jitkc.if_(inside, function()
        local v = to_f32(E.dst[off], DT)
        jitkc.if_(W.nonfinite(v), function() store_exact(E, mode, img, kk, oh, ow) end)
      end)
    end)
  end)
end

-- PyTorch's NaN / Inf for the element-wise writers. outs[i] = {v = the f32 output, key = {name = jkl integer},
-- at = function(k) -> {img, kk, oh, ow, ok}} (k: the key's indices as device i32; ok: the output is in range);
-- stores() emits the site's normal stores (store_out). The outputs fold into a probe (probe + v x 0: NaN once any is
-- an infinity or NaN; one FMA an output, no branch); only a NaN probe marks the non-finite outputs (before the
-- stores, so no value stays live past them), and one rolled pass after the stores rewrites each marked output with
-- the direct sum (store_exact; the lane's later store to the element lands after its first). The marked output's
-- indices are a select chain of constants, so no coordinates are hoisted out of the pass. Same cost model as
-- out_write's probe.
function M.guard(E, mode, outs, stores)
  if E.sticky then return stores() end          -- store_out folds into the sticky probe; the fix-up runs later
  local zero = jitkc.const(F32, 0.0)
  local probe = zero
  for _, o in ipairs(outs) do probe = jitkc.fma(o.v, zero, probe) end
  local CHUNK = 31
  local masks = {}
  for c = 0, #outs - 1, CHUNK do
    masks[#masks + 1] = {first = c, n = math.min(CHUNK, #outs - c), var = jitkc.var(I32, jitkc.const(I32, 0))}
  end
  jitkc.if_(jitkc.fcmp("uno", probe, probe), function()
    for _, m in ipairs(masks) do
      local bits = jitkc.const(I32, 0)
      for j = 0, m.n - 1 do
        bits = bits | jitkc.select(W.nonfinite(outs[m.first + j + 1].v), jitkc.const(I32, 1 << j), jitkc.const(I32, 0))
      end
      m.var:set(bits)
    end
  end)
  stores()
  for _, m in ipairs(masks) do
    local bits = m.var:get()
    jitkc.if_(bits:ne(0), function()
      jitkc.for_(0, m.n, 1, function(j)
        jitkc.if_(((bits >> j) & 1):ne(0), function()
          local k = {}
          for name, v0 in pairs(outs[m.first + 1].key) do
            local val = jitkc.const(I32, v0)
            for q = 1, m.n - 1 do
              val = jitkc.select(j:eq(q), jitkc.const(I32, outs[m.first + q + 1].key[name]), val)
            end
            k[name] = val
          end
          local f = outs[m.first + 1].at(k)
          jitkc.if_(f.ok, function() store_exact(E, mode, f.img, f.kk, f.oh, f.ow) end)
        end)
      end)
    end)
  end
end

-- An output tile written in place (modes 0 and 1), for kernels that write a tile's NZ x NZ outputs (oh0 + r,
-- ow0 + s) of image img from one lane: the tile's 64-bit element offset (image, row, column; no channel) and an i32
-- mask, both formed once per tile. Mask bit r NZ + s: the output is inside and live (some input under its window);
-- bit NZ^2 + r: row r inside; bit NZ^2 + NZ + s: column s inside. A tile's row 0 and column 0 are always inside
-- (th = ceil(ho / NZ), tw = ceil(wo / NZ)). Each output then costs a 64-bit add of a uniform offset and a mask test
-- (out_write), not store_out's 4-term strided product and window test.
local function out_tile(E, mode, NZ, img, oh0, ow0)
  local base = img:cast(I64) * E.d_n + oh0:cast(I64) * E.d_h + ow0:cast(I64) * E.d_w
  local zero = jitkc.const(I32, 0)
  local function bit(c, b) return jitkc.select(c, jitkc.const(I32, 1 << b), zero) end
  local mask = zero
  for r = 0, NZ - 1 do
    local oh = oh0 + r
    local rowIn = oh:lt(E.ho)
    if r > 0 then mask = mask | bit(rowIn, NZ * NZ + r) end
    for s = 0, NZ - 1 do
      local ow = ow0 + s
      local colIn = ow:lt(E.wo)
      if r == 0 and s > 0 then mask = mask | bit(colIn, NZ * NZ + NZ + s) end
      mask = mask | bit(jitkc.and_(jitkc.and_(rowIn, colIn), W.live(E, mode, oh, ow)), r * NZ + s)
    end
  end
  return {base = base, mask = mask, img = img, oh0 = oh0, ow0 = ow0, NZ = NZ, mode = mode}
end
M.out_tile = out_tile

local function has(T, b)
  return (T.mask & (1 << b)):ne(0)
end

-- Writes y[r][s] (f32), the tile T's outputs of forward-form channel kk (over all groups), to dst element
-- ptr + coff + r d_h + s d_w, where ptr carries T.base and the lane's channel; coff (i64) is wave-uniform where the
-- caller can make it so (then every store is the lane's base plus a scalar offset). Outputs whose window is all
-- padding are exactly 0; the fused epilogue (forward) runs before the single rounding. pair (i1, wave-uniform, or
-- nil; out_pair): an NZ = 2 row is one dword store. A non-finite output is then rewritten with PyTorch's direct sum
-- (k5.wino exact): probe + y x 0 over the tile is NaN once any output is an infinity or NaN (one FMA an output, no
-- branch); only then a rolled pass over the tile recomputes and rewrites its non-finite outputs (one copy of the
-- direct sum a call site; the lane's later store to the same element lands after its first).
local function out_write(E, T, ptr, coff, kk, y, pair)
  local NZ, DT = T.NZ, E.knob.dtype
  local zero = jitkc.const(F32, 0.0)
  local fwd = E.knob.direction == "fwd"
  local function epi(v, oh, ow)
    if fwd then
      v = E.epilogue(v, (E.n0 + T.img):cast(I64), kk:cast(I64), oh:cast(I64), ow:cast(I64))
    end
    return from_f32(v, DT)
  end
  local probe = E.sticky and E.sticky:get() or zero
  for r = 0, NZ - 1 do
    for s = 0, NZ - 1 do probe = jitkc.fma(y[r][s], zero, probe) end
  end
  if E.sticky then E.sticky:set(probe) end
  local function val(r, s)
    return epi(jitkc.select(has(T, r * NZ + s), y[r][s], zero), T.oh0 + r, T.ow0 + s)
  end
  for r = 0, NZ - 1 do
    local function row()
      local ro = r == 0 and coff or coff + E.d_h * r
      local v = {}
      for s = 0, NZ - 1 do v[s] = val(r, s) end
      local function each()
        ptr[ro] = v[0]
        for s = 1, NZ - 1 do
          jitkc.if_(has(T, NZ * NZ + NZ + s), function() ptr[ro + E.d_w * s] = v[s] end)
        end
      end
      if pair ~= nil then
        jitkc.if_(pair, function()
          ptr:at(ro):bitcast("ptr<i32,global>"):store(0, jitkc.vec(v[0], v[1]):bitcast(I32), 4)
        end, each)
      else
        each()
      end
    end
    if r == 0 then row() else jitkc.if_(has(T, NZ * NZ + r), row) end
  end
  if E.sticky then return end                       -- the kernel's fix-up after its loop takes them
  jitkc.if_(jitkc.fcmp("uno", probe, probe), function()
    jitkc.for_(0, NZ * NZ, 1, function(q)
      local r, s = q / NZ, q % NZ
      local v = y[0][0]
      for i = 1, NZ * NZ - 1 do v = jitkc.select(q:eq(i), y[i // NZ][i % NZ], v) end
      local oh, ow = T.oh0 + r, T.ow0 + s
      jitkc.if_(jitkc.and_(W.nonfinite(v), jitkc.and_(oh:lt(E.ho), ow:lt(E.wo))), function()
        ptr[coff + r:cast(I64) * E.d_h + s:cast(I64) * E.d_w] = epi(W.exact(E, T.mode, T.img, kk, oh, ow), oh, ow)
      end)
    end)
  end)
end
M.out_write = out_write

-- Whether out_write may store an NZ = 2 row's two 16-bit outputs as one dword: W-contiguous rows of even width,
-- every stride even and dst 4-byte aligned, so each tile's row starts on a dword (the original's paired store on
-- packed NCHW). Wave-uniform; nil for f32.
function M.out_pair(E)
  if E.knob.dtype == "f32" then return nil end
  local even = ((E.d_n | E.d_c | E.d_h) & 1):eq(0)
  local aligned = (E.dst:bitcast(I64) & 3):eq(0)
  return jitkc.and_(jitkc.and_(E.d_w:eq(1), (E.wo & 1):eq(0)), jitkc.and_(even, aligned))
end

local function output_stage(E)
  local knob = E.knob
  local m, dir = knob.m, knob.direction
  local mode = W.mode(m, dir)
  local T = W.tile(m)
  local P, MM = T.P, T.M
  local nchw = knob.layout == "nchw"
  local TB = nchw and 64 or 16
  local KB = 256 // TB
  jitkc.require(jitkc.block_size(0) == 256, "conv_winograd output: 256 lanes")
  local cgo = E.co / E.G
  local g = jitkc.block_id(2)
  local t0 = jitkc.block_id(0) * TB
  local k0 = jitkc.block_id(1) * KB
  local tid = jitkc.thread_id(0)
  local tl, kl = tid % TB, tid / TB
  local t, k = t0 + tl, k0 + kl
  local valid = jitkc.and_(t:lt(E.tiles), k:lt(cgo))
  local ps = cgo:cast(I64) * E.tiles:cast(I64)
  local gbase = g:cast(I64) * P * ps
  local at = gbase + jitkc.select(valid, k, jitkc.const(I32, 0)):cast(I64) * E.tiles:cast(I64)
             + jitkc.select(valid, t, jitkc.const(I32, 0)):cast(I64)
  local mm = {}
  for p = 0, P - 1 do
    mm[p] = E.mw[at + ps * p]
  end
  local y = W.output_tile(m, mm)
  local function write(tt, kc, vals)
    local twc, thc, img = tile_of(E, tt)
    local kk = g * cgo + kc
    local outs = {}
    local function at(k)
      local oh, ow = thc * MM + k.i, twc * MM + k.j
      return {img = img, kk = kk, oh = oh, ow = ow, ok = jitkc.and_(oh:lt(E.ho), ow:lt(E.wo))}
    end
    for i = 0, MM - 1 do
      for j = 0, MM - 1 do outs[#outs + 1] = {v = vals[i * MM + j], key = {i = i, j = j}, at = at} end
    end
    M.guard(E, mode, outs, function()
      for i = 0, MM - 1 do
        for j = 0, MM - 1 do
          local oh, ow = thc * MM + i, twc * MM + j
          jitkc.if_(jitkc.and_(oh:lt(E.ho), ow:lt(E.wo)), function()
            store_out(E, mode, img, kk, oh, ow, vals[i * MM + j])
          end)
        end
      end
    end)
  end
  if nchw then
    jitkc.if_(valid, function() write(t, k, y) end)
  else
    local PITCH = KB + 1
    local s = jitkc.lds(F32, MM * MM * TB * PITCH, {name = "ystage"})
    for q = 0, MM * MM - 1 do
      s[(q * TB + tl) * PITCH + kl] = y[q]
    end
    jitkc.barrier("lds")
    local kl2, tl2 = tid % KB, tid / KB
    local t2, k2 = t0 + tl2, k0 + kl2
    jitkc.if_(jitkc.and_(t2:lt(E.tiles), k2:lt(cgo)), function()
      local vals = {}
      for q = 0, MM * MM - 1 do
        vals[q] = s[(q * TB + tl2) * PITCH + kl2]
      end
      write(t2, k2, vals)
    end)
  end
end

-- Batched GEMM C[b] (m x n, f32) = A[b] (m x k) * B[b] (k x n), all row-major, f32 accumulate: an LDS-tiled FMA
-- kernel, 256 threads as 16 x 16, each owning (BM / 16) x (BN / 16) outputs in runs of 4; the next K block is
-- loaded into registers while the current one is multiplied. Grid (ceil(T / BN), ceil(cgo / BM), G P).
local function gemm_stage(E)
  local knob = E.knob
  local DT = knob.dtype
  local P = W.tile(knob.m).P
  local BM, BN, BK = knob.gemm_bm, knob.gemm_bn, knob.gemm_bk
  local THREADS, TX, TY = 256, 16, 16
  jitkc.require(jitkc.block_size(0) == THREADS, "conv_winograd gemm: 256 lanes")
  local TM, TN = BM // TY, BN // TX
  jitkc.require(TM % 4 == 0 and TN % 4 == 0, "conv_winograd gemm: 4-runs")
  jitkc.require((BM * BK) % THREADS == 0 and (BK * BN) % THREADS == 0, "conv_winograd gemm: tile loads")
  local LDA, LDB = BM + 4, BN + 4
  local As = jitkc.lds(F32, BK * LDA, {name = "ga"})
  local Bs = jitkc.lds(F32, BK * LDB, {name = "gb"})
  local cgi, cgo = E.ci / E.G, E.co / E.G
  local mrows, ncols, kdim = cgo, E.tiles, cgi
  local bz = jitkc.block_id(2):cast(I64)
  local Ab = E.u:at(bz * (cgo:cast(I64) * cgi:cast(I64)))
  local Bb = E.v:at(bz * (cgi:cast(I64) * E.tiles:cast(I64)))
  local Cb = E.mw:at(bz * (cgo:cast(I64) * E.tiles:cast(I64)))
  local m0 = jitkc.block_id(1) * BM
  local n0 = jitkc.block_id(0) * BN
  local tid = jitkc.thread_id(0)
  local tx, ty = tid % TX, tid / TX
  local LA, LB = BM * BK // THREADS, BK * BN // THREADS
  local zero = jitkc.const(F32, 0.0)

  local function load(k0)
    local ra, rb = {}, {}
    for q = 0, LA - 1 do
      local e = tid + q * THREADS
      local row, col = e / BK, e % BK
      local gm, gk = m0 + row, k0 + col
      local ok = jitkc.and_(gm:lt(mrows), gk:lt(kdim))
      local v = to_f32(Ab[jitkc.select(ok, gm * kdim + gk, jitkc.const(I32, 0))], DT)
      ra[q] = jitkc.select(ok, v, zero)
    end
    for q = 0, LB - 1 do
      local e = tid + q * THREADS
      local row, col = e / BN, e % BN
      local gk, gn = k0 + row, n0 + col
      local ok = jitkc.and_(gk:lt(kdim), gn:lt(ncols))
      local v = to_f32(Bb[jitkc.select(ok, gk * ncols + gn, jitkc.const(I32, 0))], DT)
      rb[q] = jitkc.select(ok, v, zero)
    end
    return ra, rb
  end

  local init = {}
  for q = 1, TM * TN do init[q] = zero end
  local ra0, rb0 = load(jitkc.const(I32, 0))
  for q = 0, LA - 1 do init[#init + 1] = ra0[q] end
  for q = 0, LB - 1 do init[#init + 1] = rb0[q] end

  local fin = {jitkc.for_(0, kdim, BK, init, function(k0, ...)
    local cur = {...}
    local acc = {}
    for q = 1, TM * TN do acc[q] = cur[q] end
    jitkc.barrier("lds")
    for q = 0, LA - 1 do
      local e = tid + q * THREADS
      As[(e % BK) * LDA + e / BK] = cur[TM * TN + 1 + q]
    end
    for q = 0, LB - 1 do
      local e = tid + q * THREADS
      Bs[(e / BN) * LDB + e % BN] = cur[TM * TN + LA + 1 + q]
    end
    jitkc.barrier("lds")
    -- The next K block (past the end every load is masked to 0).
    local ra, rb = load(k0 + BK)
    for kk = 0, BK - 1 do
      local av, bv = {}, {}
      for q = 0, TM // 4 - 1 do
        local x = As:load(kk * LDA + (ty + q * TY) * 4, "vec<f32,4>", 16)
        for e = 0, 3 do av[q * 4 + e] = x:extract(e) end
      end
      for q = 0, TN // 4 - 1 do
        local x = Bs:load(kk * LDB + (tx + q * TX) * 4, "vec<f32,4>", 16)
        for e = 0, 3 do bv[q * 4 + e] = x:extract(e) end
      end
      for i = 0, TM - 1 do
        for j = 0, TN - 1 do
          acc[i * TN + j + 1] = jitkc.fma(av[i], bv[j], acc[i * TN + j + 1])
        end
      end
    end
    local nxt = {}
    for q = 1, TM * TN do nxt[q] = acc[q] end
    for q = 0, LA - 1 do nxt[#nxt + 1] = ra[q] end
    for q = 0, LB - 1 do nxt[#nxt + 1] = rb[q] end
    return table.unpack(nxt)
  end)}

  -- One row pointer per 4-run, its four columns as constant element offsets (immediate offset: fields). A
  -- constant column term inside the sign-extended i32 index would instead make LLVM split it out and rebuild the
  -- whole index in 64 bits inside every guarded store under nsw (kb pitfalls row 39).
  for i = 0, TM - 1 do
    local gm = m0 + ((i // 4) * TY + ty) * 4 + i % 4
    for jq = 0, TN // 4 - 1 do
      local gn0 = n0 + (jq * TX + tx) * 4
      local row = Cb:at(gm * ncols + gn0)
      for e = 0, 3 do
        jitkc.if_(jitkc.and_(gm:lt(mrows), (gn0 + e):lt(ncols)), function()
          row[e] = fin[i * TN + jq * 4 + e + 1]
        end)
      end
    end
  end
end

-- The same batched GEMM on gfx1250's exact-fp32 WMMA (16x16x4; knob catom "wmma125", the original's atom 5): the
-- U / V tiles staged k-major as above, 256 threads as 8 wave32 waves of WM x WN, each owning (BM / WM) x (BN / WN)
-- outputs in 16 x 16 atoms; a lane's fragment is the two k of its half-wave (A:k0, the hardware map on fp32), its
-- accumulator slot s row A:c_row(ln, s), column ln.idx. Same grid, loads, masking and f32 output as the FMA tile.
local function gemm_stage_wmma(E)
  local knob = E.knob
  local DT = knob.dtype
  local BM, BN, BK = knob.gemm_bm, knob.gemm_bn, knob.gemm_bk
  local A = jitkc.import("std.mma").atom{ab = "f32", acc = F32}
  jitkc.require(A.kind == "wmma_gfx1250" and A.k == 4, "conv_winograd gemm: catom wmma125 is gfx1250's 16x16x4 f32")
  local THREADS = 256
  jitkc.require(jitkc.block_size(0) == THREADS, "conv_winograd gemm: 256 lanes")
  local WAVES = THREADS // A.wave
  local WM = BM // 32
  local WN = WAVES // WM
  jitkc.require(WM >= 1 and WM * WN == WAVES and BN % (WN * 16) == 0 and BK % A.k == 0, "conv_winograd gemm: wmma tile")
  local FM, FN = (BM // WM) // 16, (BN // WN) // 16
  jitkc.require((BM * BK) % THREADS == 0 and (BK * BN) % THREADS == 0, "conv_winograd gemm: tile loads")
  local LDA, LDB = BM + 4, BN + 4
  local As = jitkc.lds(F32, BK * LDA, {name = "ga"})
  local Bs = jitkc.lds(F32, BK * LDB, {name = "gb"})
  local cgi, cgo = E.ci / E.G, E.co / E.G
  local mrows, ncols, kdim = cgo, E.tiles, cgi
  local bz = jitkc.block_id(2):cast(I64)
  local Ab = E.u:at(bz * (cgo:cast(I64) * cgi:cast(I64)))
  local Bb = E.v:at(bz * (cgi:cast(I64) * E.tiles:cast(I64)))
  local Cb = E.mw:at(bz * (cgo:cast(I64) * E.tiles:cast(I64)))
  local m0 = jitkc.block_id(1) * BM
  local n0 = jitkc.block_id(0) * BN
  local tid = jitkc.thread_id(0)
  local lane = tid % A.wave
  local wave = jitkc.uniform(tid / A.wave)
  local wm, wn = wave % WM, wave / WM
  local ln = A:lanes(lane)
  local kb = A:k0(ln)
  local LA, LB = BM * BK // THREADS, BK * BN // THREADS
  local zero = jitkc.const(F32, 0.0)

  local function load(k0)
    local ra, rb = {}, {}
    for q = 0, LA - 1 do
      local e = tid + q * THREADS
      local row, col = e / BK, e % BK
      local gm, gk = m0 + row, k0 + col
      local ok = jitkc.and_(gm:lt(mrows), gk:lt(kdim))
      ra[q] = jitkc.select(ok, to_f32(Ab[jitkc.select(ok, gm * kdim + gk, jitkc.const(I32, 0))], DT), zero)
    end
    for q = 0, LB - 1 do
      local e = tid + q * THREADS
      local row, col = e / BN, e % BN
      local gk, gn = k0 + row, n0 + col
      local ok = jitkc.and_(gk:lt(kdim), gn:lt(ncols))
      rb[q] = jitkc.select(ok, to_f32(Bb[jitkc.select(ok, gk * ncols + gn, jitkc.const(I32, 0))], DT), zero)
    end
    return ra, rb
  end

  local NACC = FM * FN
  local init = {}
  for q = 1, NACC do init[q] = A:zero_acc() end
  local ra0, rb0 = load(jitkc.const(I32, 0))
  for q = 0, LA - 1 do init[#init + 1] = ra0[q] end
  for q = 0, LB - 1 do init[#init + 1] = rb0[q] end
  local aRow, bCol = {}, {}
  for i = 0, FM - 1 do aRow[i] = wm * (BM // WM) + i * 16 + ln.idx end
  for j = 0, FN - 1 do bCol[j] = wn * (BN // WN) + j * 16 + ln.idx end

  local fin = {jitkc.for_(0, kdim, BK, init, function(k0, ...)
    local cur = {...}
    local acc = {}
    for q = 1, NACC do acc[q] = cur[q] end
    jitkc.barrier("lds")
    for q = 0, LA - 1 do
      local e = tid + q * THREADS
      As[(e % BK) * LDA + e / BK] = cur[NACC + 1 + q]
    end
    for q = 0, LB - 1 do
      local e = tid + q * THREADS
      Bs[(e / BN) * LDB + e % BN] = cur[NACC + LA + 1 + q]
    end
    jitkc.barrier("lds")
    local ra, rb = load(k0 + BK)
    for kk = 0, BK - 1, A.k do
      local af, bf = {}, {}
      for i = 0, FM - 1 do
        local x = {}
        for e = 0, A.k_per_lane - 1 do x[e + 1] = As[(kk + kb + e) * LDA + aRow[i]] end
        af[i] = jitkc.vec(table.unpack(x))
      end
      for j = 0, FN - 1 do
        local x = {}
        for e = 0, A.k_per_lane - 1 do x[e + 1] = Bs[(kk + kb + e) * LDB + bCol[j]] end
        bf[j] = jitkc.vec(table.unpack(x))
      end
      for i = 0, FM - 1 do
        for j = 0, FN - 1 do acc[i * FN + j + 1] = A:mma(af[i], bf[j], acc[i * FN + j + 1]) end
      end
    end
    local nxt = {}
    for q = 1, NACC do nxt[q] = acc[q] end
    for q = 0, LA - 1 do nxt[#nxt + 1] = ra[q] end
    for q = 0, LB - 1 do nxt[#nxt + 1] = rb[q] end
    return table.unpack(nxt)
  end)}

  for i = 0, FM - 1 do
    for j = 0, FN - 1 do
      local d = fin[i * FN + j + 1]
      local gn = n0 + bCol[j]
      for sl = 0, A.acc_slots - 1 do
        local gm = m0 + wm * (BM // WM) + i * 16 + A:c_row(ln, sl)
        jitkc.if_(jitkc.and_(gm:lt(mrows), gn:lt(ncols)), function()
          Cb[gm * ncols + gn] = d:extract(sl)
        end)
      end
    end
  end
end

function M.run(E)
  local stage = E.knob.stage
  if stage == "filter" then
    filter_stage(E)
  elseif stage == "input" then
    input_stage(E)
  elseif stage == "main" then
    if E.knob.catom == "wmma125" then gemm_stage_wmma(E) else gemm_stage(E) end
  elseif stage == "output" then
    output_stage(E)
  else
    jitkc.require(false, "conv_winograd multipass: no stage " .. tostring(stage))
  end
end

return M
