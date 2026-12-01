-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- std.hook: fusion hook calls for blocks, fail-closed on undeclared names (L0).
--
--   local hook = jitkc.import("std.hook")
--   hook.check("c", "epilogue")                     -- error unless the descriptor declares epilogue hook "c"
--   v = hook.epilogue("c", v, {m = row, n = col}, valid)   -- jitkc.epilogue + the checks below
--   if hook.requested("c") then ... end             -- the fusion request attaches a chain to "c"
--
-- Semantics: jitkc.hooks() (compiler) lists the descriptor's hooks; check() turns a block called
-- with a misspelled or undeclared hook name into an error naming the declared ones before any code
-- is emitted. epilogue() also fails closed when the fusion request asks for terminal reductions at the
-- hook (jitkc.epilogue's contrib), which these blocks do not reduce yet (the fusion request format v0 has
-- none). Emits exactly what jitkc.epilogue emits: no device code of its own.
-- Targets: all (compile time only). VERIFIED by tests/lang/check_lang.py (jitkc.hooks) and every block's
-- hook path. Do not use when: the kernel calls jitkc.epilogue itself (the compiler already rejects an
-- undeclared hook name there).

local M = {}
M.VERSION = 1

function M.check(name, kind)
  local h = jitkc.hooks()
  local d = h[name]
  if not d then
    local names = {}
    for _, e in ipairs(h) do names[#names + 1] = e.name end
    error("std.hook: hook '" .. tostring(name) .. "' is not declared in the descriptor's fusion section (declared: "
          .. (#names > 0 and table.concat(names, ", ") or "none") .. ")", 2)
  end
  if kind and d.kind ~= kind then
    error("std.hook: hook '" .. name .. "' is a " .. d.kind .. " hook, used as " .. kind, 2)
  end
  return d
end

function M.requested(name) local d = jitkc.hooks()[name]; return d ~= nil and d.requested end

function M.epilogue(name, v, coords, valid)
  M.check(name, "epilogue")
  local r, contrib = jitkc.epilogue(name, v, coords, valid)
  if contrib and #contrib > 0 then
    error("std.hook: the fusion request asks for terminal reductions at hook '" .. name .. "'; this block does not reduce them", 2)
  end
  return r
end

return M
