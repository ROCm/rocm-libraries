-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- std.buffer: AMDGPU raw buffer resources: bounds-checked loads (out of range -> 0) and stores
-- (out of range -> dropped).
--
--   local buffer = jitkc.import("std.buffer")
--   local r = buffer.resource(x:at(base), nbytes)       -- [base, base + nbytes), nbytes i32
--   local v = r:load(byte_off, "vec<i32,4>")            -- 16 bytes; zeros past the end
--   r:store(byte_off, v)                                -- dropped past the end
--   r:load(buffer.masked(byte_off, ok))                 -- ok false -> reads 0 (offset forced out of range)
--
-- The resource's flags word (DWORD3) comes from the target table (target.buffer_rsrc_word3:
-- 0x00027000 on gfx9, 0x31014000 on gfx10.3, gfx11 and gfx12 (CK uses 0x31004000 on gfx11 / gfx12: bit 24 differs,
-- see src/desc/descriptor.cpp; 0 on gfx1250); the gfx9 value makes every gfx11 access read 0.
-- The constructor's spelling depends on LLVM: up to LLVM 20 llvm.amdgcn.make.buffer.rsrc.p1 with
-- an i32 record count, from LLVM 21 .p8.p1 with i64 (LLVM PR #126828).
-- Offsets are bytes, i32. Values are loaded/stored as any 1..16-byte scalar or vector type.
-- Partly out of range: gfx9-gfx12 range-check each dword of a vector load (the in-range dwords load); gfx1250 checks
-- the whole vector, so a load straddling the end of the resource reads all zeros there (kb/gpu/gfx1250.md, SOURCED;
-- std.target fact buffer_whole_vector_range); a straddling store is taken to be dropped whole (UNVERIFIED: the
-- sources state it for loads). A load or store that may
-- straddle the end and whose in-range part matters uses r:load_partial / r:store_partial (dword by dword where the
-- check is whole-vector, one access elsewhere).
--
-- Options of buffer.resource(base, nbytes, opts) (each a choice a shipped kernel made; the bytes of
-- the code object depend on them):
--   flags    DWORD3 (default target.buffer_rsrc_word3). Words seen in ports: 0x00027000 (gfx9 raw,
--            32-bit data format), 0x31027000 (gfx10.3+ raw with OOB_SELECT = 3), 0x21027000
--            (OOB_SELECT = 2, used on both families by the FlyDSL norm kernels).
--   pointee  "i32" (default) or "i8": the element type of the resource pointer (ptr<i8,buffer> is
--            what jitkc.buffer uses, as FlyDSL's kernels do; LLVM ignores it, the BIR text does not).
--   unsigned true: a device i32 extent is zero-extended to the i64 record count instead
--            of sign-extended; an extent >= 2^31 bytes then works. The code object differs.
--   policy   the cache policy of every load and store through the resource (default "default"); one access
--            overrides it with its own opts {policy = ...} (below).
--
-- Cache policy (the instruction's cache bits; the aux operand of the intrinsics):
--   "default"   no bits: the target's normal caching. The code object is the one without a policy.
--   "stream"    data used once (read once, or written and not read back soon): the bits LLVM gives a
--               `!nontemporal` global access (p:load(i, T, {md = "nontemporal"})): gfx9 glc slc; gfx942 / gfx950 nt;
--               gfx10 slc (stores glc slc); gfx11 slc dlc (stores glc slc dlc); gfx12 / gfx1250 th:TH_*_NT.
--   "coherent"  bypass the caches that are not coherent across the device (data another workgroup wrote in this
--               dispatch, published with a fence or atomic): the bits of a relaxed agent-scope atomic access.
--               Loads: gfx9 glc; gfx942 / gfx950 sc1; gfx10 glc dlc; gfx11 glc; gfx12 / gfx1250 scope:SCOPE_DEV.
--               Stores: gfx942 / gfx950 sc1, gfx12 / gfx1250 scope:SCOPE_DEV, none elsewhere (writes already
--               reach the device-coherent level). A policy is a cache hint, not an ordering: fences and barriers
--               are still the caller's.
--   Bits per generation: std.target cache_policy (one table); what they do: kb/gpu/cdna-common.md,
--   gfx908.md, gfx1151.md, gfx1250.md (§Cache policy). Each access method takes opts {policy = "..."} last.
-- Targets: all (VERIFIED(hw) gfx1151; the gfx9 flags VERIFIED by the CDNA kernels on gfx942/gfx950).
-- Do not use when: the base is not wave-uniform (the resource lives in SGPRs; a divergent base
-- makes LLVM emit a waterfall loop).

local M = {}
M.VERSION = 6

-- A byte offset >= 2^31: outside every resource (reads 0, writes dropped).
M.OOB = -0x80000000

-- off when ok (i1) holds, else an offset outside every resource.
function M.masked(off, ok)
  return jitkc.select(ok, off, jitkc.const("i32", M.OOB))
end

-- "vec<f16,8>" -> "f16", 8; anything else -> nil. Plain string ops: jkl patterns are not part of
-- the kernel sandbox (they cannot be interrupted by the compile budget).
local function vec_parts(t)
  if t:sub(1, 4) ~= "vec<" or t:sub(-1) ~= ">" then return nil end
  local body = t:sub(5, -2)
  for i = 1, #body do
    if body:sub(i, i) == "," then return body:sub(1, i - 1), tonumber(body:sub(i + 1)) end
  end
  return nil
end

-- LLVM overload suffix of a type string: "i32" -> "i32", "vec<f16,8>" -> "v8f16".
local function mangle(t)
  local e, n = vec_parts(t)
  if e and n then return "v" .. n .. e end
  return t
end
M.mangle = mangle

local Resource = {}
Resource.__index = Resource

local POLICIES = {default = true, stream = true, coherent = true}

local function check_policy(p)
  if p ~= nil and not POLICIES[p] then
    error("std.buffer: unknown cache policy '" .. tostring(p) .. "' (default, stream, coherent)")
  end
  return p
end

-- The aux operand of one access: 0 (the jkl integer, the operand a policy-free call emits) or the target's bits.
-- dir "load" | "store". opts (an access's {policy = ...}) overrides the resource's policy.
local function aux(self, dir, opts)
  local p = check_policy(opts and opts.policy) or self.policy
  if p == nil or p == "default" then return 0 end
  return jitkc.import("std.target").facts().cache_policy[p][dir]
end

-- buffer.resource(base, nbytes [, opts]): base a ptr<T,global> device value, nbytes an i32 or i64
-- device value (or jkl integer). Stride 0 (raw buffer). opts: flags, pointee, unsigned, policy (see the header).
-- r.rsrc is the resource pointer, for intrinsics this module does not wrap.
function M.resource(base, nbytes, opts)
  local o = opts or {}
  local word3 = o.flags or target.buffer_rsrc_word3
  jitkc.require(word3 ~= nil, "std.buffer: no buffer resource flags for " .. target.name)
  local pt = "ptr<" .. (o.pointee or "i32") .. ",buffer>"
  local name, it = "llvm.amdgcn.make.buffer.rsrc.p8.p1", "i64"
  if jitkc.llvm_version() < 21 then name, it = "llvm.amdgcn.make.buffer.rsrc.p1", "i32" end
  local rsrc
  if type(nbytes) == "number" then
    -- Operand constants in argument order (the order a hand-written call emits them).
    local stride = jitkc.const("i16", 0)
    rsrc = jitkc.intrinsic(name, pt, base, stride, jitkc.const(it, nbytes), word3)
  elseif o.unsigned then
    -- zero-extended extent (the extension reaches the code object), stride constant first
    local stride = jitkc.const("i16", 0)
    rsrc = jitkc.intrinsic(name, pt, base, stride, nbytes:ucast(it), word3)
  else
    local n = nbytes:cast(it)
    rsrc = jitkc.intrinsic(name, pt, base, jitkc.const("i16", 0), n, word3)
  end
  return setmetatable({rsrc = rsrc, policy = check_policy(o.policy)}, Resource)
end

-- Loads `t` (default "vec<i32,4>") at byte offset `off` (+ `soff`).
-- soff (optional): a wave-uniform byte offset (jkl number or uniform device value, e.g. a K-loop
-- step) that goes to the instruction's scalar SOFFSET operand, so a loop-invariant per-lane `off`
-- needs no per-iteration VALU. Range checking applies to off + soff. opts: {policy = ...} (the header).
function Resource:load(off, t, soff, opts)
  t = t or "vec<i32,4>"
  return jitkc.intrinsic("llvm.amdgcn.raw.ptr.buffer.load." .. mangle(t), t, self.rsrc, off, soff or 0,
                         aux(self, "load", opts))
end

-- As :load, for a vector of whole dwords that may straddle the end of the resource with its in-range dwords
-- needed: on targets whose range check covers the whole vector (gfx1250) it loads dword by dword, each checked
-- alone, so the in-range dwords read as on gfx9-gfx12; elsewhere it is one :load. Costs n dword loads there: use it
-- only where a straddle is possible (or branch to it for the straddling case, as the conv ports do).
function Resource:load_partial(off, t, soff, opts)
  t = t or "vec<i32,4>"
  local e, n = vec_parts(t)
  if not jitkc.import("std.target").facts().buffer_whole_vector_range or not n then return self:load(off, t, soff, opts) end
  local eb = ({i8 = 1, i16 = 2, f16 = 2, bf16 = 2, i32 = 4, f32 = 4, i64 = 8, f64 = 8})[e]
  jitkc.require(eb ~= nil and (eb * n) % 4 == 0, "std.buffer: load_partial takes whole dwords, not " .. t)
  local nd = eb * n // 4
  if nd == 1 then return self:load(off, t, soff, opts) end
  local d = {}
  if type(off) == "number" then off = jitkc.const("i32", off) end
  -- Opaque offsets, as in :store_partial: LLVM's load/store optimizer may otherwise merge the adjacent dword loads
  -- back into one straddling vector load.
  for i = 0, nd - 1 do d[i + 1] = self:load(jitkc.opaque(off + 4 * i), "i32", soff, opts) end
  return jitkc.vec(table.unpack(d)):bitcast(t)
end

-- One element of scalar type `t` at byte offset `off`. 16-bit floats (f16 / bf16) travel as i16
-- (the buffer intrinsics have no bf16 overload): loaded as i16, bitcast to `t`.
function Resource:load_elem(off, t, opts)
  if t == "f16" or t == "bf16" then return self:load(off, "i16", nil, opts):bitcast(t) end
  return self:load(off, t, nil, opts)
end

-- Stores one scalar element v (16-bit floats bitcast to i16, as :load_elem).
function Resource:store_elem(off, v, opts)
  local t = v:type()
  if t == "f16" or t == "bf16" then v = v:bitcast("i16") end
  self:store(off, v, nil, opts)
end

-- Direct buffer -> LDS load (buffer_load_dword ... lds; CDNA only, jitkc.require elsewhere): `bytes`
-- (jkl 1, 2, 4; also 12 or 16 on gfx950) per lane from byte offset `off` (+ `soff`) into LDS at
-- `lds` (a ptr<_,lds>; the hardware writes lane i's bytes at lds + M0-relative i * bytes, so `lds`
-- must be wave-uniform: readfirstlane it). No VGPR is written; the data lands asynchronously and a
-- wait on vmcnt (jitkc.barrier() or an explicit s.waitcnt) makes it visible. opts: {policy = ...} (load bits).
function Resource:load_lds(lds, bytes, off, soff, opts)
  jitkc.require(target.is_cdna and target.wave_size == 64, "std.buffer: load_lds (buffer -> LDS DMA) is CDNA-only")
  jitkc.intrinsic("llvm.amdgcn.raw.ptr.buffer.load.lds", "void", self.rsrc, lds, bytes, off, soff or 0, 0,
                  aux(self, "load", opts))
end

-- Stores v at byte offset `off` (+ `soff`, as in :load). opts: {policy = ...} (the header).
function Resource:store(off, v, soff, opts)
  jitkc.intrinsic("llvm.amdgcn.raw.ptr.buffer.store." .. mangle(v:type()), "void", v, self.rsrc, off, soff or 0,
                  aux(self, "store", opts))
end

-- As :store, for a vector of whole dwords that may straddle the end of the resource with its in-range dwords
-- needed: on targets whose range check covers the whole vector (gfx1250) it stores dword by dword, each checked
-- alone, so the in-range dwords land as on gfx9-gfx12; elsewhere it is one :store (the same code as :store).
-- Costs n dword stores there: use it only where a straddle is possible (or branch to it for the straddling case).
function Resource:store_partial(off, v, soff, opts)
  local t = v:type()
  local e, n = vec_parts(t)
  if not jitkc.import("std.target").facts().buffer_whole_vector_range or not n then
    return self:store(off, v, soff, opts)
  end
  local eb = ({i8 = 1, i16 = 2, f16 = 2, bf16 = 2, i32 = 4, f32 = 4, i64 = 8, f64 = 8})[e]
  jitkc.require(eb ~= nil and (eb * n) % 4 == 0, "std.buffer: store_partial takes whole dwords, not " .. t)
  local nd = eb * n // 4
  if nd == 1 then return self:store(off, v, soff, opts) end
  local d = v:bitcast("vec<i32," .. nd .. ">")
  if type(off) == "number" then off = jitkc.const("i32", off) end
  -- Each dword's offset goes through jitkc.opaque: LLVM's load/store optimizer otherwise merges the adjacent dword
  -- stores back into one buffer_store_b64..b128, which straddles again (seen on gfx1250).
  for i = 0, nd - 1 do self:store(jitkc.opaque(off + 4 * i), d:extract(i), soff, opts) end
end

return M
