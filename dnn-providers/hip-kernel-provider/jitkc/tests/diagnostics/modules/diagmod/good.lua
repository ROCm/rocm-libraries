-- Copyright © Advanced Micro Devices, Inc., or its affiliates.
-- SPDX-License-Identifier: MIT
-- Test module for check_diagnostics.py (line numbers are asserted).
local M = {}
function M.twice(v) return v * 2.0 end
function M.bad_compare(a, b)
  return a < b                                   -- line 7: '<' on device values raises here
end
function M.loop_value(n)
  local s
  jitkc.for_(0, n, 1, function(j)
    s = jitkc.const("f32", 1.0) + j:cast("f32")    -- line 12: defined inside the loop body
  end)
  return s
end
return M
