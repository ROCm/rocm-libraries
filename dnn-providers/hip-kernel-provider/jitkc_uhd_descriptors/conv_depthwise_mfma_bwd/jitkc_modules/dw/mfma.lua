-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- dw.mfma: the matrix-core depthwise convolution cores (conv_depthwise_mfma_fwd / _bwd). Port of the hip kernel
-- provider's CONV_DEPTHWISE_MFMA kernel (ConvDepthwiseMfma.cpp): 2-D, unit dilation, stride 1 or (forward) 2,
-- f16 / bf16 with f32 accumulation, on CDNA matrix cores (std.mfma).
--
--   local dwm = jitkc.import("dw.mfma")
--   dwm.build(P, knob, "fwd")       -- P: the kernel's params by name; knob: the descriptor's knobs
--
-- Every config runs a forward convolution of A into D (dw.common "run geometry"; backward data at unit stride
-- is the forward form of dy with the padding mirrored and the filter reflected).
--
-- Channels-last (layout NHWC): a wave owns 8 channels and 32 output columns and streams down the output rows
-- of its chunk, holding one 16 x 16 f32 accumulator per live output row as a ring. One MFMA multiplies
--   A (16 x KA) = the taps of one filter row as a one-hot diagonal: row m = (q = m / 8, channel m % 8),
--                 k = 8 p + channel: A[m][8p + c] = (c == m % 8) w[c][r][P pass + p - S q]
--   B (KA x 16) = input: column j, k = 8 p + c holds channel c at input column S 2j + p + P pass
-- so D[m][j] is output column 2j + q of channel m % 8 (P = KA / 8 input positions a pass; a filter row takes
-- ceil((kw + S) / P) passes). The block's waves own adjacent 8-channel granules: every input row is staged
-- once through a double-buffered LDS row (16-byte loads, `depth` rows in flight in registers, an XOR swizzle
-- of the granules), finished output rows leave through a double-buffered LDS row as 16-byte stores. One LDS
-- barrier a row. `fold` images share the 32 columns. On gfx942 the 16x16x32 atom is the 2:4-sparse smfmac:
-- the diagonal holds one nonzero per 4 channels, so it compresses exactly.
-- Channels-first (layout NCHW): channel pairs along K, the filter row a Toeplitz B operand:
--   A (16 x KA) = input: row j, k = P2 c + p holds channel c at input column S 8j + p + P2 pass (P2 = KA / 2)
--   B (KA x 16) = taps: column n = 8 c' + q, B[P2 c + p][8c' + q] = (c == c') w[c'][P2 pass + p - S q]
-- one MFMA gives 2 channels x 128 columns; a wave owns one pair and loads its rows straight into its
-- fragments (unaligned 8- or 16-byte buffer loads, masked where they leave the row); no LDS. A wave whose
-- loads may straddle either end of its buffer (padding at the first planes' top rows, the last planes'
-- bottom rows) loads element by element under a wave-uniform branch.
-- The streaming loop runs the whole blocks of U steps (every ring parity static), then the last steps as a
-- nested tail (TODO(break): the original leaves the loop after the last step).
-- Numerics: f32 MFMA accumulation over the taps of each filter row; rounded once at the store.
-- Non-finite values follow PyTorch (CPU f64 F.conv2d and grad.conv2d_input): forward multiplies every tap
-- with the zero-padded input (an inf tap over padding gives 0 x inf = NaN); backward data sums only the dy
-- that exist (no product for a tap over dy's padding). The matrix products also multiply zero taps
-- with real inputs (other channels of a granule or pair, columns outside a tap's window) and taps with the
-- zeros the buffers return for padding. Those extra products can only turn an output non-finite, and a
-- non-finite input or tap that takes part in a real product makes that output non-finite too, so the f32
-- accumulators of the stored outputs are the check: when any of a block's (channels-last) or wave's
-- (channels-first) is inf or NaN, it recomputes its outputs exactly with the VALU (one fma a tap over the
-- positions inside the tensor). A finite block costs the check of its accumulators, nothing else.
-- knob.fastnf = 1 drops the check (the HIP original's behaviour: inf / NaN leak across channels and columns).
-- Targets: gfx908 (f16, 16x16x16), gfx90a, gfx942 (16x16x16; 16x16x32 as smfmac, channels-last), gfx950.

local dw = jitkc.import("dw.common")
local mfma = jitkc.import("std.mfma")

local M = {}
M.VERSION = 1

local function gcd(a, b)
  while b ~= 0 do a, b = b, a % b end
  return a
end
local function lcm(a, b) return a // gcd(a, b) * b end

local function i32(v) return jitkc.const("i32", v) end

-- A row's byte offset (uniform), opaque to the optimizer: the streaming steps add it to lane offsets, and LLVM
-- otherwise splits it into the loop's base plus each unrolled step's constant and keeps one lane offset a step
-- and a lane value live in VGPRs (channels-first 3x3, 4 waves, gfx942: 24 invariant VGPRs, 90 against the
-- original's 72, occupancy 5 against 7). jitkc.uniform first: an "s" operand LLVM cannot prove uniform (the fused
-- epilogue's coordinates made it so) is a fatal backend error, not a diagnostic.
local function row_offset(row, bytes) return jitkc.opaque(jitkc.uniform(row), "s") * bytes end

-- The recompute's inputs (EXACT), kept in LDS while the streaming loop runs: held in SGPRs across the loop they
-- pushed the kernels to the 106-SGPR limit and into SGPR spills in the hot loop (channels-first 7x7 bf16: 68).
-- list: {{name, value}} with i32, i1 or global-pointer values. stash(...) stores them at lds[base ..] under
-- `writer` (an i1: the one lane that writes) and returns unstash(), which loads them back as uniform values
-- (a table by name) where the recompute runs.
local function stash(list, writer, slotsName, copies, base)
  local n = 0
  for _, e in ipairs(list) do n = n + ((e[2]:type():sub(1, 4) == "ptr<") and 2 or 1) end
  local lds = jitkc.lds("i32", n * copies, {name = slotsName})
  jitkc.if_(writer, function()
    local i = 0
    for _, e in ipairs(list) do
      local v, ty = e[2], e[2]:type()
      if ty:sub(1, 4) == "ptr<" then
        local a = v:bitcast("i64")
        lds:store(base * n + i, a:trunc("i32"))
        lds:store(base * n + i + 1, jitkc.ushr(a, jitkc.const("i64", 32)):trunc("i32"))
        i = i + 2
      else
        lds:store(base * n + i, ty == "i1" and jitkc.select(v, i32(1), i32(0)) or v)
        i = i + 1
      end
    end
  end)
  return function()
    local out, i = {}, 0
    for _, e in ipairs(list) do
      local ty = e[2]:type()
      if ty:sub(1, 4) == "ptr<" then
        local lo = jitkc.uniform(lds:load(base * n + i, "i32")):ucast("i64")
        local hi = jitkc.uniform(lds:load(base * n + i + 1, "i32")):ucast("i64")
        out[e[1]] = ((hi << 32) | lo):bitcast(ty)
        i = i + 2
      else
        local v = jitkc.uniform(lds:load(base * n + i, "i32"))
        out[e[1]] = ty == "i1" and v:ne(0) or v
        i = i + 1
      end
    end
    return out
  end
end

-- Non-finite probe of an f32 accumulator vector (i1 a lane): x * 0 is 0 for a finite x and NaN for inf or
-- NaN, so the sum of the four products is NaN exactly when one value is non-finite (a packed multiply,
-- three adds and one unordered compare; no fast-math flag lets LLVM fold x * 0). Every lane takes part,
-- whether or not its outputs are stored: the accumulators outside the image hold zeros (buffer reads past
-- the records, masks) or real input rows, so a probe that fires there only asks for a recompute that
-- non-finite data nearby may need anyway.
local function nf_probe(a)
  local t = a * 0.0
  local s = (t:extract(0) + t:extract(1)) + (t:extract(2) + t:extract(3))
  return jitkc.fcmp("uno", s, s)
end

-- The wave's probe as a scalar (i64, nonzero when a lane fired), OR-ed into the streaming loop's carried flag:
-- the flag lives in SGPRs (s_or), with no branch between the unrolled steps. (A per-row branch storing an LDS
-- flag split each step's scheduling region: 6-16 % slower on gfx942; a flag carried in a VGPR took 60 more
-- VGPRs on 7x7 channels-last at 4 waves.)
local function wave_flag(e)
  return jitkc.intrinsic("llvm.amdgcn.ballot.i64", "i64", e)
end

-- Which completed rows a block probes (EXACT). A non-finite value in input row r takes part in the products of
-- the chunk's output rows [r - KH + 1, r] that exist (stride 1): KH consecutive rows, or a run that starts at
-- the chunk's first row or ends at its last. So probing the rows o = 0 mod KH, the chunk's last row and the
-- first row finds every one: rows o = 0 mod KH come at static steps (the loop's U steps are a multiple of KH),
-- and the last row completes in the tail or at a trip's last step, which are probed too. Stride 2 probes every
-- row. (Every row: 7 more VALU a row; the check then cost 2.6-2.9 % geomean on gfx942.)
local function probes(S, KH, U, BIAS, t, tail)
  return S ~= 1 or tail or t == U - 1 or (t - (KH - 1) + BIAS) % KH == 0
end

-- The exact recompute of one output, f32, a VALU fma a tap in (ky, kx) order: forward over every tap (the
-- zero padding multiplied), backward data over the taps whose dy exists. xoff(ih, iw) is the input's byte offset in xr; wbase the channel's first tap (element). Device
-- loops with opaque bounds (no unroll): the recompute keeps a handful of registers, so the kernel's
-- register count stays the streaming body's.
local function exact_output(dir, E, g, KH, KW, S, xr, wr, wbase, oy, ox, xoff)
  local kh = jitkc.opaque(i32(KH), "s")
  local kw = jitkc.opaque(i32(KW), "s")
  return jitkc.for_(0, kh, 1, {jitkc.const("f32", 0.0)}, function(r, acc0)
    local ih = oy * S - g.ph + r
    local rin = dw.inside(ih, g.Hi)
    local rr = jitkc.select(g.flip, (kh - 1) - r, r)
    return jitkc.for_(0, kw, 1, {acc0}, function(s, acc)
      local iw = ox * S - g.pw + s
      local ok = jitkc.and_(rin, dw.inside(iw, g.Wi))
      local ss = jitkc.select(g.flip, (kw - 1) - s, s)
      local xv = E.widen(xr:load(jitkc.select(ok, xoff(ih, iw), i32(dw.OOB)), E.T))
      local wv = E.widen(wr:load((wbase + rr * kw + ss) * E.EB, E.T))
      if dir == "fwd" then return jitkc.fma(wv, xv, acc) end
      return jitkc.select(ok, jitkc.fma(wv, xv, acc), acc)
    end)
  end)
end
local function zacc() return jitkc.splat(jitkc.const("f32", 0.0), 4) end

-- The atom of knob.atom for element type T: 16 is v_mfma_f32_16x16x16 (f16, bf16_1k); 32 is the dense
-- 16x16x32 on gfx950 and the 2:4-sparse smfmac on gfx942. Returns the atom and whether it is sparse.
local function atom_of(KA, T)
  if KA == 16 then return mfma.atom{ab = T, shape = "16x16x16"}, false end
  if target.name == "gfx950" then return mfma.atom{ab = T, shape = "16x16x32"}, false end
  return mfma.sparse_atom{ab = T}, true
end

-- The epilogue hook (forward only) on an f32 accumulator element, at (n, k, 0, p, q) in i64.
-- The chain runs with FMA contraction (a multiply then an add fuse), as the HIP original's epilogue does: HIPRTC
-- compiles it with -ffp-contract=fast-honor-pragmas (LANE-RULES, FMA contraction parity).
local function hook(dir, v, n, k, p, q, valid)
  if dir ~= "fwd" then return v end
  local L = function(c) return c:cast("i64") end
  return (jitkc.fast_math("contract", function()
    return jitkc.epilogue("y", v, {n = L(n), k = L(k), z = jitkc.const("i64", 0), p = L(p), q = L(q)}, valid)
  end))
end

-- The block's position: (inner index, column tile, row chunk, image group) from the flat block id.
local function split_block(inner, wTiles, chunks)
  local b = jitkc.block_id(0)
  local i0 = jitkc.urem(b, inner)
  b = jitkc.udiv(b, inner)
  local tx = jitkc.urem(b, wTiles)
  b = jitkc.udiv(b, wTiles)
  local chk = jitkc.urem(b, chunks)
  local gi = jitkc.udiv(b, chunks)
  return i0, tx, chk, gi
end

-- Streams steps 0 .. steps - 1 over the carried state (a flat list of device values): the whole blocks of U
-- statically unrolled steps in a loop with no branch between steps, then the last steps % U steps, each
-- nested in the previous one's branch (the original leaves its loop after the last step: once a step is
-- past the end, so is every later one). step(t, s, state) returns the next state. TODO(break): a loop
-- exit would need no tail copy. A skip that merges back into the loop (a guard per step) left the
-- waitcnt pass a vmcnt(0) before every staged row (gfx942: the loads in flight drained every step).
-- flag_of(state) (optional): the value of the state returned after the last step (the scalar flag).
local function stream(U, steps, state, step, flag_of)
  local full = steps / U
  local st = {jitkc.for_(0, full, 1, state, function(bi, ...)
    local cur = {...}
    local sb = bi * U
    for t = 0, U - 1 do cur = step(t, sb + t, cur, false) end
    return table.unpack(cur)
  end)}
  local sb = full * U
  local function tail(t, cur)
    if t == U - 1 then return flag_of and flag_of(cur) or nil end
    local s = sb + t
    if flag_of then
      return jitkc.if_(s:lt(steps), function() return tail(t + 1, step(t, s, cur, true)) end,
                       function() return flag_of(cur) end)
    end
    jitkc.if_(s:lt(steps), function() tail(t + 1, step(t, s, cur, true)) end)
  end
  return tail(0, st)
end

-- ---- channels-last: the channel-diagonal core ----

local function nhwc(dir, g, E, K)
  local T, EB = E.T, E.EB
  local KA = K.atom
  local MM, SPARSE = atom_of(KA, T)
  local KPL = KA // 4                      -- elements a lane
  local PP = KA // 8                       -- input positions a pass
  local KH, KW, S = K.k, K.k, K.stride
  local WB, DEP, F, ROWS = K.waves, K.depth, K.fold, K.rows
  local KWP = (KW + S + PP - 1) // PP      -- passes a filter row
  local SW = 32 // F                       -- output columns an image segment
  local LWS = S * SW + PP * KWP            -- staged input columns a segment
  local LW = F * LWS
  local NT = 64 * WB
  local NL = (LW * WB + NT - 1) // NT      -- staged granules a thread a row
  local KM = WB < 8 and WB - 1 or 7        -- LDS swizzle key mask
  local RING = (KH + S - 1) // S
  local U = lcm(lcm(S * RING, DEP), 2 * S)
  local BIAS = 2 * S * RING * KH
  local ISZ, OSZ = LW * WB * 8, 32 * WB * 8
  local inL = jitkc.lds(T, 2 * ISZ, {name = "dwm_in"})
  local outL = jitkc.lds(T, 2 * OSZ, {name = "dwm_out"})
  local VT8 = "vec<" .. T .. ",8>"
  local FT = MM.frag_type
  local zT = jitkc.const(T, 0)

  local tid = jitkc.thread_id(0)
  local lane = tid & 63
  local wave = jitkc.uniform(tid >> 6)
  local cbs = jitkc.udiv(g.C, 8 * WB)
  local wTiles = jitkc.udiv(g.Wo + (SW - 1), SW)
  local chunks = jitkc.udiv(g.Ho + (ROWS - 1), ROWS)
  local cb, tx, chk, gi = split_block(cbs, wTiles, chunks)
  local cB = cb * (WB * 8)
  local c0 = cB + wave * 8
  local x0 = tx * SW
  local oy0 = chk * ROWS
  local oy1 = jitkc.min(g.Ho, oy0 + ROWS)
  local j = lane & 15
  local q = j >> 3
  local kc = j & 7
  local gg = lane >> 4
  local pos = (gg * KPL) >> 3
  local chOff = (gg * KPL) & 7

  -- Taps: one one-hot diagonal fragment a filter row and pass (sparse: 4 compressed values and an index).
  local wr = dw.rsrc(g.w, dw.bytes(E, {g.C, KH * KW}))
  local wbase = (c0 + kc) * (KH * KW)
  local EXACT = (K.fastnf or 0) == 0
  local A = {}
  local Ai
  if SPARSE then
    -- The lane's 8 channels are two groups of 4 with the tap in group kc / 4 at t = kc % 4; each group
    -- compresses to 2 values at ascending positions: (t, t + 1) with the tap first, or (2, 3) with it second
    -- for t = 3; the other group holds zeros at (0, 1).
    local tg = kc & 3
    local is3 = tg:eq(3)
    local lo = jitkc.select(is3, i32(2), tg)
    local tapPair = lo | ((lo + 1) << 2)
    local zeroPair = 4
    local first = kc:lt(4)
    Ai = jitkc.select(first, tapPair | (zeroPair << 4), (tapPair << 4) | zeroPair)
    A.slot = jitkc.select(first, i32(0), i32(2)) + jitkc.select(is3, i32(1), i32(0))
  end
  for r = 0, KH - 1 do
    A[r] = {}
    for ph = 0, KWP - 1 do
      local s = pos + (PP * ph) - q * S
      local ok = jitkc.and_(dw.inside(s, KW), jitkc.and_(kc:ge(chOff), kc:lt(chOff + KPL)))
      local rr = jitkc.select(g.flip, i32(KH - 1 - r), i32(r))
      local ss = jitkc.select(g.flip, (KW - 1) - s, s)
      local v = wr:load(dw.off(E, wbase + rr * KW + ss, ok), T)
      local e = {}
      if SPARSE then
        for i = 0, 3 do e[i + 1] = jitkc.select(A.slot:eq(i), v, zT) end
        A[r][ph] = jitkc.vec(table.unpack(e))
      else
        for i = 0, KPL - 1 do e[i + 1] = jitkc.select((chOff + i):eq(kc), v, zT) end
        A[r][ph] = MM:operand(jitkc.vec(table.unpack(e)))
      end
    end
  end

  -- One buffer resource over the block's images (their bytes stay below 2^31: applicability).
  local imgE = g.Hi * g.Wi * g.C
  local oimgE = g.Ho * g.Wo * g.C
  local nimg = jitkc.min(i32(F), g.N - gi * F)
  local xr = jitkc.buffer(g.A:at((gi * F):cast("i64") * imgE:cast("i64")), nimg * imgE * EB)
  local yr = jitkc.buffer(g.D:at((gi * F):cast("i64") * oimgE:cast("i64")), nimg * oimgE * EB)

  -- Staging plan: granule e = tid + i NT is (LDS column pxa = e / WB, granule gc = e % WB).
  local st = {}
  for i = 0, NL - 1 do
    local e = tid + i * NT
    local pxa = jitkc.udiv(e, WB)
    local gc = jitkc.urem(e, WB)
    local f = jitkc.udiv(pxa, LWS)
    local ix = (x0 * S - g.pw) + jitkc.urem(pxa, LWS)
    local on = ((i + 1) * NT <= LW * WB) and true or pxa:lt(LW)
    local valid = dw.inside(ix, g.Wi)
    if on ~= true then valid = jitkc.and_(on, valid) end
    st[i] = {on = on, valid = valid, off = ((f * imgE + ix * g.C + cB + gc * 8) * EB),
             lds = (pxa * WB + (gc ~ ((pxa >> S) & KM))) * 8}
  end
  local rowB = g.Wi * g.C * EB
  local function gload(iy)
    local ok = dw.inside(iy, g.Hi)
    local d = {}
    for i = 0, NL - 1 do
      d[i] = xr:load(jitkc.select(jitkc.and_(ok, st[i].valid), st[i].off + row_offset(iy, rowB), i32(dw.OOB)), VT8)
    end
    return d
  end
  local function lwrite(buf, d)
    for i = 0, NL - 1 do
      if st[i].on == true then
        inL:store(buf * ISZ + st[i].lds, d[i])
      else
        jitkc.if_(st[i].on, function() inL:store(buf * ISZ + st[i].lds, d[i]) end)
      end
    end
  end
  -- The lane's B fragment slots, a pass each.
  local bSlot = {}
  do
    local f = (j * 2) / SW
    for ph = 0, KWP - 1 do
      local pxa = f * LWS + (j * 2 - f * SW) * S + pos + PP * ph
      bSlot[ph] = (pxa * WB + (wave ~ ((pxa >> S) & KM))) * 8 + chOff
    end
  end
  -- The accumulator lane holds channels 4 (gg % 2) .. + 3 of output column 2j + gg / 2.
  local opx = j * 2 + (gg >> 1)
  local oSlot = (opx * WB + (wave ~ ((opx >> 1) & KM))) * 8 + (gg & 1) * 4
  local ofo = opx / SW
  local oq = x0 + opx % SW
  local on_ = jitkc.and_(oq:lt(g.Wo), ofo:lt(nimg))
  -- Output plan: granule e = tid is (column px = e / WB, granule gc = e % WB); half the threads store.
  local oe = tid
  local px = jitkc.udiv(oe, WB)
  local ogc = jitkc.urem(oe, WB)
  local of = jitkc.udiv(px, SW)
  local ox = x0 + jitkc.urem(px, SW)
  local oOn = px:lt(32)
  local oValid = jitkc.and_(oOn, ox:lt(g.Wo))
  local oOff = (of * oimgE + ox * g.C + cB + ogc * 8) * EB
  local oRd = (px * WB + (ogc ~ ((px >> 1) & KM))) * 8
  local oRowB = g.Wo * g.C * EB
  local function ostore(buf, oy)
    local ok = jitkc.and_(oy:ge(oy0), oy:lt(oy1))
    jitkc.if_(oOn, function()
      local v = outL:load(buf * OSZ + oRd, VT8)
      yr:store(jitkc.select(jitkc.and_(ok, oValid), oOff + row_offset(oy, oRowB), i32(dw.OOB)), v)
    end)
  end

  local steps = (oy1 - oy0 - 1) * S + KH
  local iyBase = oy0 * S - g.ph
  -- The block's non-finite flag (EXACT): one LDS word, cleared before the first barrier.
  local flagL = EXACT and jitkc.lds("i32", 1, {name = "dwm_nf"}) or nil
  if EXACT then jitkc.if_(tid:eq(0), function() flagL:store(0, i32(0)) end) end
  local zero64 = jitkc.const("i64", 0)
  local unstash = EXACT and stash({{"x0", x0}, {"oy0", oy0}, {"oy1", oy1}, {"cB", cB}, {"gF", gi * F},
                                   {"nimg", nimg}, {"Hi", g.Hi}, {"Wi", g.Wi}, {"Ho", g.Ho}, {"Wo", g.Wo},
                                   {"C", g.C}, {"ph", g.ph}, {"pw", g.pw}, {"flip", g.flip}, {"A", g.A},
                                   {"D", g.D}, {"w", g.w}}, tid:eq(0), "dwm_stash", 1, 0) or nil
  -- The first row to LDS, the next DEP in flight.
  lwrite(0, gload(iyBase))
  local stg = {}
  for i = 1, DEP do stg[i % DEP] = gload(iyBase + i) end
  jitkc.barrier("lds")
  -- Carried state: acc[0 .. RING - 1], then stg[d][i].
  local state = {}
  for r = 0, RING - 1 do state[#state + 1] = zacc() end
  for d = 0, DEP - 1 do
    for i = 0, NL - 1 do state[#state + 1] = stg[d][i] end
  end
  if EXACT then state[#state + 1] = zero64 end
  local function unpack_state(sv)
    local acc, sg, n = {}, {}, 1
    for r = 0, RING - 1 do acc[r] = sv[n]; n = n + 1 end
    for d = 0, DEP - 1 do
      sg[d] = {}
      for i = 0, NL - 1 do sg[d][i] = sv[n]; n = n + 1 end
    end
    return acc, sg, sv[n]
  end
  local function pack_state(acc, sg, flag)
    local sv = {}
    for r = 0, RING - 1 do sv[#sv + 1] = acc[r] end
    for d = 0, DEP - 1 do
      for i = 0, NL - 1 do sv[#sv + 1] = sg[d][i] end
    end
    if EXACT then sv[#sv + 1] = flag end
    return sv
  end
  local function step(t, s, sv, tail)
    local acc, sg, flag = unpack_state(sv)
    local bf = {}
    for ph = 0, KWP - 1 do bf[ph] = MM:operand(inL:load((t & 1) * ISZ + bSlot[ph], FT)) end
    for r = 0, KH - 1 do
      if (t - r + BIAS) % S == 0 then
        local slot = ((t - r + BIAS) // S) % RING
        for ph = 0, KWP - 1 do
          if SPARSE then
            acc[slot] = MM:mma(A[r][ph], bf[ph], acc[slot], Ai)
          else
            acc[slot] = MM:mma(A[r][ph], bf[ph], acc[slot])
          end
        end
      end
    end
    -- A completed output row goes to the LDS row of its parity.
    if (t - (KH - 1) + BIAS) % S == 0 then
      local done = ((t - (KH - 1) + BIAS) // S) % RING
      local parity = ((t - (KH - 1) + BIAS) // S) & 1
      local o = (s - (KH - 1)) / S
      local valid = jitkc.and_(o:ge(0), on_)
      if EXACT and probes(S, KH, U, BIAS, t, tail) then flag = flag | wave_flag(nf_probe(acc[done])) end
      local outs = {}
      for v = 0, 3 do
        local a = hook(dir, acc[done]:extract(v), gi * F + ofo, c0 + (gg & 1) * 4 + v, oy0 + o, oq, valid)
        outs[v + 1] = E.narrow(a)
      end
      outL:store(parity * OSZ + oSlot, jitkc.vec(table.unpack(outs)))
      acc[done] = zacc()
    end
    lwrite((t + 1) & 1, sg[(t + 1) % DEP])
    sg[(t + 1) % DEP] = gload(iyBase + s + (1 + DEP))
    -- The row the previous step completed (masked before the first).
    if (t - KH + BIAS) % S == 0 then
      ostore(((t - KH + BIAS) // S) & 1, oy0 + (s - KH) / S)
    end
    jitkc.barrier("lds")
    return pack_state(acc, sg, flag)
  end
  local final = stream(U, steps, state, step, EXACT and function(sv) return sv[#sv] end or nil)
  ostore((oy1 - oy0 - 1) & 1, oy1 - 1)
  if not EXACT then return end
  -- A non-finite output in the block: every output of the block again, exactly. The waves' flags meet in one
  -- LDS word (one LDS barrier); the barrier inside the recompute's branch (block-uniform: every wave reads the
  -- same word) orders the streamed stores before its own.
  jitkc.if_(final:ne(0), function() flagL:store(0, i32(1)) end)
  jitkc.barrier("lds")
  local any = jitkc.uniform(flagL:load(0, "i32"))
  jitkc.if_(any:ne(0), function()
    jitkc.barrier("all")
    local u = unstash()
    local ge = {Hi = u.Hi, Wi = u.Wi, ph = u.ph, pw = u.pw, flip = u.flip}
    local iE, oE = u.Hi * u.Wi * u.C, u.Ho * u.Wo * u.C
    local xr2 = jitkc.buffer(u.A:at(u.gF:cast("i64") * iE:cast("i64")), u.nimg * iE * EB)
    local yr2 = jitkc.buffer(u.D:at(u.gF:cast("i64") * oE:cast("i64")), u.nimg * oE * EB)
    local wr2 = dw.rsrc(u.w, dw.bytes(E, {u.C, KH * KW}))
    local CB = 8 * WB
    local nrows = u.oy1 - u.oy0
    jitkc.for_(tid, u.nimg * nrows * (SW * CB), NT, function(idx)
      local c = jitkc.urem(idx, CB)
      local rest = jitkc.udiv(idx, CB)
      local col = jitkc.urem(rest, SW)
      rest = jitkc.udiv(rest, SW)
      local row = jitkc.urem(rest, nrows)
      local f = jitkc.udiv(rest, nrows)
      local ox = u.x0 + col
      local oy = u.oy0 + row
      jitkc.if_(ox:lt(u.Wo), function()
        local k = u.cB + c
        local v = exact_output(dir, E, ge, KH, KW, S, xr2, wr2, k * (KH * KW), oy, ox,
                               function(ih, iw) return ((f * u.Hi + ih) * u.Wi + iw) * u.C * EB + k * EB end)
        v = hook(dir, v, u.gF + f, k, oy, ox, jitkc.const("i1", 1))
        yr2:store((((f * u.Ho + oy) * u.Wo + ox) * u.C + k) * EB, E.narrow(v):bitcast("i16"))
      end)
    end)
  end)
end

-- ---- channels-first: the channel-pair core ----

local function nchw(dir, g, E, K)
  local T, EB = E.T, E.EB
  local KA = K.atom
  local MM = atom_of(KA, T)
  local KPL = KA // 4
  local P2 = KA // 2                        -- positions a channel a pass
  local KH, KW, S = K.k, K.k, K.stride
  local WB, DEP, F, ROWS = K.waves, K.depth, K.fold, K.rows
  local KWP = (KW + 7 * S + P2 - 1) // P2
  local JB = 16 // F                        -- column blocks an image segment
  local SW = 8 * JB                         -- output columns a segment
  local RING = (KH + S - 1) // S
  local U = lcm(S * RING, DEP)
  local BIAS = 2 * S * RING * KH
  local NW = KPL // 2                       -- 32-bit words a fragment
  local WT = "vec<i32," .. NW .. ">"
  local zT = jitkc.const(T, 0)

  local tid = jitkc.thread_id(0)
  local lane = tid & 63
  local wave = jitkc.uniform(tid >> 6)
  local pairBlocks = jitkc.udiv(jitkc.udiv(g.C + 1, 2) + (WB - 1), WB)
  local wTiles = jitkc.udiv(g.Wo + (SW - 1), SW)
  local chunks = jitkc.udiv(g.Ho + (ROWS - 1), ROWS)
  local pb, tx, chk, gi = split_block(pairBlocks, wTiles, chunks)
  local pair = jitkc.uniform(pb * WB + wave)
  local c0 = pair * 2
  local x0 = tx * SW
  local oy0 = chk * ROWS
  local oy1 = jitkc.min(g.Ho, oy0 + ROWS)
  local j = lane & 15
  local kb = lane >> 4
  local f = j / JB
  local jl = j % JB

  -- Taps: lane (n = 8 c' + q, kb) holds B[KPL kb .. + KPL - 1][n].
  local EXACT = (K.fastnf or 0) == 0
  local wr = dw.rsrc(g.w, dw.bytes(E, {g.C, KH * KW}))
  local Bt = {}
  do
    -- The pair's two filters go through LDS: the wave loads them once (two channels' taps, a load or two a lane;
    -- past C the resource reads zeros) and each lane reads its KH x KWP x KPL Toeplitz elements from there, a
    -- zero slot for the elements outside the filter. Loaded straight from memory, the lanes issued KH x KWP x
    -- KPL element loads each (56 for 7x7), most of them for zeros, and the wave stalled on their issue (gfx950
    -- PC sampling: 24-35% of the kernel's samples on those loads, the HIP original 6-8% on its exec-masked
    -- ones; matched 0.92-0.93).
    local NT = KH * KW
    local REG = 2 * NT + 1
    local fl = jitkc.lds(T, WB * REG, {name = "dwm_taps"})
    local fbase = wave * REG
    for e0 = 0, 2 * NT - 1, 64 do
      local e = lane + e0
      local put = function() fl[fbase + e] = wr:load(dw.off(E, c0 * NT + e), T) end
      if e0 + 64 <= 2 * NT then put() else jitkc.if_(e:lt(2 * NT), put) end
    end
    jitkc.if_(lane:eq(0), function() fl[fbase + 2 * NT] = zT end)
    jitkc.fence("acq_rel", "wave")
    local cq = j >> 3
    local q = j & 7
    local chOk = (c0 + cq):lt(g.C)
    for r = 0, KH - 1 do
      Bt[r] = {}
      local rr = jitkc.select(g.flip, i32(KH - 1 - r), i32(r))
      for ph = 0, KWP - 1 do
        local e = {}
        for el = 0, KPL - 1 do
          local k = kb * KPL + el
          local c = k / P2
          local p = k % P2
          local s = p + (P2 * ph) - q * S
          local ok = jitkc.and_(jitkc.and_(c:eq(cq), dw.inside(s, KW)), chOk)
          local ss = jitkc.select(g.flip, (KW - 1) - s, s)
          e[el + 1] = fl[fbase + jitkc.select(ok, cq * NT + rr * KW + ss, i32(2 * NT))]
        end
        Bt[r][ph] = MM:operand(jitkc.vec(table.unpack(e)))
      end
    end
  end

  -- Input: lane (j, kb) loads channel c0 + cIn, columns S (x0 + 8 jl) - pw + p0 + P2 pass.
  local planeI = g.Hi * g.Wi
  local planeO = g.Ho * g.Wo
  local imgI = planeI * g.C
  local imgO = planeO * g.C
  local nimg = jitkc.min(i32(F), g.N - gi * F)
  local xr = jitkc.buffer(g.A:at((gi * F):cast("i64") * imgI:cast("i64")), nimg * imgI * EB)
  local yr = jitkc.buffer(g.D:at((gi * F):cast("i64") * imgO:cast("i64")), nimg * imgO * EB)
  local cIn = (kb * KPL) / P2
  local p0 = (kb * KPL) % P2
  local chanIn = jitkc.and_((c0 + cIn):lt(g.C), f:lt(nimg))
  local colBase = (x0 + jl * 8) * S - g.pw + p0
  local rowStart = f * imgI + (c0 + cIn) * planeI
  local inOff, inMask = {}, {}
  for ph = 0, KWP - 1 do
    local col = colBase + P2 * ph
    inOff[ph] = (rowStart + col) * EB
    -- Elements outside the row read a neighbour's data (or nothing): masked to zero.
    local m = {}
    for e = 0, NW - 1 do
      local lo = jitkc.and_(chanIn, dw.inside(col + 2 * e, g.Wi))
      local hi = jitkc.and_(chanIn, dw.inside(col + (2 * e + 1), g.Wi))
      m[e + 1] = jitkc.select(lo, i32(0xffff), i32(0)) | jitkc.select(hi, i32(-65536), i32(0))
    end
    inMask[ph] = NW > 1 and jitkc.vec(table.unpack(m)) or m[1]
  end
  local rowB = g.Wi * EB
  -- A load that straddles either end of the buffer reads zeros, valid elements included: rows whose loads
  -- may reach before the buffer's first element or past its last load element by element. The bounds are
  -- the wave's lowest and highest element (image, channel of the pair, column, pass): wave-uniform.
  local colLow = x0 * S - g.pw
  local colHigh = (x0 + 8 * (JB - 1)) * S - g.pw + P2 * (KWP - 1) + P2
  local pairLow = c0 * planeI + colLow
  local pairHigh = (nimg - 1) * imgI + (c0 + 1) * planeI + colHigh
  local bufferElements = nimg * imgI
  -- The same bounds as two row thresholds, computed once (two SGPRs, no multiply a step): the low bound holds
  -- for iy <= lowIy, the high one for iy > highIy (floor divisions).
  local function floordiv(a, b) return jitkc.select(a:lt(0), (a - (b - 1)) / b, a / b) end
  local lowIy = jitkc.uniform(floordiv(-pairLow - 1, g.Wi))
  local highIy = jitkc.uniform(floordiv(bufferElements - pairHigh, g.Wi))
  local function gload(iy)
    local ok = dw.inside(iy, g.Hi)
    local edge = jitkc.and_(ok, jitkc.or_(iy:le(lowIy), iy:gt(highIy)))
    return {jitkc.if_(edge, function()
      local rowE = iy * g.Wi
      -- The lane's bases through an opaque copy: everything derived from them is computed here, on the rare
      -- edge rows, instead of hoisted out of the streaming loop and kept live in VGPRs.
      local cb = jitkc.opaque(colBase)
      local rs = jitkc.opaque(rowStart)
      local cin = jitkc.opaque(chanIn:ucast("i32")):ne(0)
      local out = {}
      for ph = 0, KWP - 1 do
        local col = cb + P2 * ph
        local start = rs + rowE + col
        local e = {}
        for el = 0, KPL - 1 do
          local inside = jitkc.and_(cin, dw.inside(col + el, g.Wi))
          local h = xr:load(jitkc.select(inside, (start + el) * EB, i32(dw.OOB)), "i16")
          e[el + 1] = h
        end
        out[ph + 1] = jitkc.vec(table.unpack(e)):bitcast(WT)
      end
      return table.unpack(out)
    end, function()
      local out = {}
      local ro = row_offset(iy, rowB)   -- once a row: each opaque copy is its own instruction
      for ph = 0, KWP - 1 do
        out[ph + 1] = xr:load(jitkc.select(ok, inOff[ph] + ro, i32(dw.OOB)), WT)
      end
      return table.unpack(out)
    end)}
  end

  -- Output: lane (n = 8 c' + q, rb) holds rows 4 rb .. + 3 (column blocks jj) of column n.
  local cOut = j >> 3
  local oq = j & 7
  local kOut = c0 + cOut
  -- The lane's output offsets, OOB where the output does not exist (one VGPR each; a separate validity
  -- mask a value took two SGPRs each, and the channels-first kernel is SGPR-bound).
  local outOff, outN, outQ = {}, {}, {}
  for v = 0, 3 do
    local jj = kb * 4 + v
    local fo = jj / JB
    local ox = x0 + (jj % JB) * 8 + oq
    local exists = jitkc.and_(jitkc.and_(kOut:lt(g.C), fo:lt(nimg)), ox:lt(g.Wo))
    outOff[v] = jitkc.select(exists, (fo * imgO + kOut * planeO + ox) * EB, i32(dw.OOB))
    outN[v] = gi * F + fo
    outQ[v] = ox
  end
  local oRowB = g.Wo * EB
  -- Stores a completed row; returns its non-finite probe (EXACT).
  local function ostore(acc, o, probe)
    local oy = oy0 + o
    local ok = jitkc.and_(o:ge(0), oy:lt(oy1))
    local nfo = (EXACT and probe) and nf_probe(acc) or nil
    local ro = row_offset(oy, oRowB)   -- once a row: each opaque copy is its own instruction
    for v = 0, 3 do
      local store = jitkc.and_(ok, outOff[v]:ne(dw.OOB))
      local val = hook(dir, acc:extract(v), outN[v], kOut, oy, outQ[v], store)
      local h = E.narrow(val):bitcast("i16")
      yr:store(jitkc.select(store, outOff[v] + ro, i32(dw.OOB)), h)
    end
    return nfo
  end

  local steps = (oy1 - oy0 - 1) * S + KH
  local iyBase = oy0 * S - g.ph
  local state = {}
  for r = 0, RING - 1 do state[#state + 1] = zacc() end
  for d = 0, DEP - 1 do
    for _, v in ipairs(gload(iyBase + d)) do state[#state + 1] = v end
  end
  -- The wave's non-finite flag (EXACT): a scalar carried through the loop; the recompute's inputs in LDS.
  if EXACT then state[#state + 1] = jitkc.const("i64", 0) end
  local unstash = EXACT and stash({{"x0", x0}, {"oy0", oy0}, {"oy1", oy1}, {"c0", c0}, {"gF", gi * F},
                                   {"nimg", nimg}, {"Hi", g.Hi}, {"Wi", g.Wi}, {"Ho", g.Ho}, {"Wo", g.Wo},
                                   {"C", g.C}, {"ph", g.ph}, {"pw", g.pw}, {"flip", g.flip}, {"A", g.A},
                                   {"D", g.D}, {"w", g.w}}, lane:eq(0), "dwm_stash", WB, wave) or nil
  local function step(t, s, sv, tail)
    local acc, ring, n = {}, {}, 1
    for r = 0, RING - 1 do acc[r] = sv[n]; n = n + 1 end
    for d = 0, DEP - 1 do
      ring[d] = {}
      for ph = 0, KWP - 1 do ring[d][ph] = sv[n]; n = n + 1 end
    end
    local flag = sv[n]
    local row = {}
    for ph = 0, KWP - 1 do row[ph] = ring[t % DEP][ph] & inMask[ph] end
    for r = 0, KH - 1 do
      if (t - r + BIAS) % S == 0 then
        local slot = ((t - r + BIAS) // S) % RING
        for ph = 0, KWP - 1 do
          acc[slot] = MM:mma(MM:operand(row[ph]), Bt[r][ph], acc[slot])
        end
      end
    end
    local nxt = gload(iyBase + s + DEP)
    for ph = 0, KWP - 1 do ring[t % DEP][ph] = nxt[ph + 1] end
    if (t - (KH - 1) + BIAS) % S == 0 then
      local done = ((t - (KH - 1) + BIAS) // S) % RING
      local probe = probes(S, KH, U, BIAS, t, tail)
      local nfo = ostore(acc[done], (s - (KH - 1)) / S, probe)
      if EXACT and probe then flag = flag | wave_flag(nfo) end
      acc[done] = zacc()
      -- The row's stores stay ahead of the next step's MFMAs (a scheduling fence), as the HIP original's do:
      -- interleaved with them (LLVM's choice) the 7x7 channels-first kernels waited 1.5-2.5x as long on
      -- instruction dependencies (gfx942 profile, matched configs at 0.95x).
      jitkc.intrinsic("llvm.amdgcn.sched.barrier", "void", 0)
    end
    local out = {}
    for r = 0, RING - 1 do out[#out + 1] = acc[r] end
    for d = 0, DEP - 1 do
      for ph = 0, KWP - 1 do out[#out + 1] = ring[d][ph] end
    end
    if EXACT then out[#out + 1] = flag end
    return out
  end
  local final = stream(U, steps, state, step, EXACT and function(sv) return sv[#sv] end or nil)
  if not EXACT then return end
  -- A non-finite output of the wave: every output of the wave again, exactly. A wave-scope fence orders the
  -- streamed stores of its lanes before the recompute's.
  jitkc.if_(final:ne(0), function()
    jitkc.fence("acq_rel", "wave")
    local u = unstash()
    local ge = {Hi = u.Hi, Wi = u.Wi, ph = u.ph, pw = u.pw, flip = u.flip}
    local pI, pO = u.Hi * u.Wi, u.Ho * u.Wo
    local iI, iO = pI * u.C, pO * u.C
    local xr2 = jitkc.buffer(u.A:at(u.gF:cast("i64") * iI:cast("i64")), u.nimg * iI * EB)
    local yr2 = jitkc.buffer(u.D:at(u.gF:cast("i64") * iO:cast("i64")), u.nimg * iO * EB)
    local wr2 = dw.rsrc(u.w, dw.bytes(E, {u.C, KH * KW}))
    local nrows = u.oy1 - u.oy0
    jitkc.for_(lane, nrows * 256, 64, function(idx)
      local q = jitkc.urem(idx, 128)
      local c = jitkc.urem(jitkc.udiv(idx, 128), 2)
      local row = jitkc.udiv(idx, 256)
      local fo = jitkc.udiv(q, SW)
      local ox = u.x0 + jitkc.urem(q, SW)
      local oy = u.oy0 + row
      local k = u.c0 + c
      jitkc.if_(jitkc.and_(jitkc.and_(k:lt(u.C), fo:lt(u.nimg)), ox:lt(u.Wo)), function()
        local plane = fo * iI + k * pI
        local v = exact_output(dir, E, ge, KH, KW, S, xr2, wr2, k * (KH * KW), oy, ox,
                               function(ih, iw) return (plane + ih * u.Wi + iw) * EB end)
        v = hook(dir, v, u.gF + fo, k, oy, ox, jitkc.const("i1", 1))
        yr2:store((fo * iO + k * pO + oy * u.Wo + ox) * EB, E.narrow(v):bitcast("i16"))
      end)
    end)
  end)
end

-- P: the kernel's params by name; K: the descriptor's knobs; dir: "fwd" or "bwd" (unit stride, the forward form).
function M.build(P, K, dir)
  local E = dw.elem(K.dtype)
  local g = dw.geometry(P, dir, "forward")
  g.w = P.w
  if K.layout == "NHWC" then nhwc(dir, g, E, K) else nchw(dir, g, E, K) end
end

return M
