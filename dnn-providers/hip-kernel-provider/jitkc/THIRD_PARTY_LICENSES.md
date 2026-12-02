# Third-Party Licenses

jitkc contains source code vendored from, and portions derived from, the following third-party project.

---

## Lua

- **Version:** 5.4.7 (tag `v5.4.7`, commit `1ab3208`)
- **License:** MIT
- **Project:** https://github.com/lua/lua
- **Use:** The `*.c` and `*.h` files under `third_party/lua/` are vendored unmodified from
  that tag. With `JITKC_FRONTEND=lua`, jitkc compiles them as C++ into the jitkc compiler library and
  `jitkc-worker` to run kernel files. `third_party/lua/VENDORED.txt` records the version and the files the
  build excludes.
- **Portions derived from Lua 5.4.7** in jkl, jitkc's own kernel-language interpreter (`src/jkl`,
  `JITKC_FRONTEND=jkl`); the rest of jkl is written for jitkc:
  - `src/jkl/sort_lua_derived.cpp`: `table.sort`, adapted from `ltablib.c` (`sort`, `auxsort`, `partition`,
    `sort_comp`). The sort is not stable, and the order it leaves equal elements in reaches kernel output, so jkl
    performs the same comparisons and swaps as Lua.

Lua's license, as stated in `lua.h` and copied to `third_party/lua/LICENSE`:

```
Copyright (C) 1994-2024 Lua.org, PUC-Rio.

Permission is hereby granted, free of charge, to any person obtaining
a copy of this software and associated documentation files (the
"Software"), to deal in the Software without restriction, including
without limitation the rights to use, copy, modify, merge, publish,
distribute, sublicense, and/or sell copies of the Software, and to
permit persons to whom the Software is furnished to do so, subject to
the following conditions:

The above copyright notice and this permission notice shall be
included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```
