-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT

-- std.version: the jitkc-std library version, and a fail-closed major pin a kernel can declare today.
--
--   local v = jitkc.import("std")    -- this table (also jitkc.import("std.version"))
--   v.pin(1)                       -- error unless std's major is 1 (fail closed, at compile time)
--   if v.at_least(1, 2) then ... end
--
-- Semantics: one semver for the whole library (std/VERSION; this file must say the same, which
-- tests/std/check_std.py checks), versioned by its API and semantic contract (docs/design.md §13): a
-- major removes or changes an API or its documented semantics or numerics; a minor adds API or fixes
-- behaviour to match the contract; a patch changes no API. A changed code object alone is not a version
-- event: content keys hash the std version and every imported module.
-- Each module also carries M.VERSION, an integer API level bumped with that module's API.
-- Targets: all (no device code).
-- Do not use for: feature tests of one module (read that module's M.VERSION instead).
-- Declarative pin (compiler): the descriptor field "std": "1" fails closed on another major
-- before the kernel runs; the std version (std/VERSION) is in the artifact key and metadata
-- ("std_version"). pin() stays for kernels that want the check in code.

local M = {}
M.VERSION_STRING = "1.1.0"
M.MAJOR, M.MINOR, M.PATCH = 1, 1, 0
M.VERSION = 1

function M.pin(major)
  if type(major) ~= "number" then error("std.version.pin: pass the major version as an integer") end
  if major ~= M.MAJOR then
    error("std.version.pin: the kernel pins std major " .. major .. ", this library is " .. M.VERSION_STRING)
  end
end

function M.at_least(major, minor)
  return M.MAJOR > major or (M.MAJOR == major and M.MINOR >= (minor or 0))
end

return M
