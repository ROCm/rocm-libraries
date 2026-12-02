# jkl: the kernel language and its interpreter

Source: `src/jkl/` (the interpreter), `src/front/lua_front.cpp` (the `jitkc` builder functions, shared by both
implementations), `tests/jkl/` (its tests), `tools/frontend_gate.py` (the identity gate).

A kernel file's `code:` section, the jitkc-std modules in `std/` and the test kernels are written in **jkl**, jitkc's
kernel language. jkl is a Lua-inspired language: a source-compatible subset of Lua 5.4. Every kernel, module and
test in the tree runs unchanged under it. If you know Lua 5.4, you know jkl: write kernel code as you would write
Lua, without the features listed under [What jkl leaves out](#what-jkl-leaves-out).

Two implementations run the language, chosen at build time with `JITKC_FRONTEND`:

| `JITKC_FRONTEND` | Implementation |
|---|---|
| `jkl` (default) | jitkc's own interpreter (`src/jkl`, about 9,000 lines of C++20, no dependencies) |
| `lua` | the vendored Lua 5.4.7 (`third_party/lua`), kept as the reference until it is removed |

Both run the same front end (`lua_front.cpp`). They give the same BIR, the same source locations, the same
diagnostics, the same code objects and the same content keys for every kernel source in the tree, on every target.
`tools/frontend_gate.py` checks this; see [Evidence](#evidence).

A kernel file still says `language: lua`. That header value names the kernel language for both implementations,
and it is part of each kernel's content key, so changing it would re-key every artifact.

## What jitkc code uses

Measured over the tree (about 7,900 lines of kernel and std code; counts are approximate):

| Feature | Use |
|---|---|
| `local`, closures, nested and higher-order functions, recursion | everywhere; device loop and branch bodies are closures passed to `jitkc.for_` / `jitkc.if_` / `jitkc.func` |
| Numeric `for` (compile-time unrolling), generic `for` with `ipairs` / `pairs`, `while`, `repeat`, `break` | 323 / 46 / 11 / 5 / 1 |
| `if` / `elseif`, `a and b or c` defaults | 419 / 114, about 156 lines |
| Multiple assignment and results, varargs `...`, `select` | about 235 lines, 10, 129 |
| Tables as 0-based arrays, records and trees; `#t` (mostly `t[#t + 1] = v`) | 785 constructors, 88 |
| `setmetatable` with `__index` (std "objects") | 17 |
| Method calls `a:b()` on device values and std objects | about 1,130 |
| Integer `//`, `%`, bitwise operators; float constants and arithmetic; `^` | 113 / 131 / about 138; about 190 lines |
| Device-value operators through the host's metamethods (`+ - * / % // & \| ~ << >> unary-`, indexing) | pervasive |
| `table.unpack` / `sort` / `concat`; `string.format`, `:sub`, `tostring`, `tonumber`, `..`; `math.min` / `max` / `huge` / `exp` | 48 / 3 / 1; 1, 37, 17, 6, 271; 16 / 7 / 3 |
| `type`, `error`, `assert` | 40 / 46 / 24 |

## The language

Everything in Lua 5.4 that is not listed under [What jkl leaves out](#what-jkl-leaves-out) is in jkl, with Lua 5.4's
meaning, including the details kernel output depends on:

- **Values.** nil, booleans, 64-bit integers, double floats, strings (byte strings), tables, functions (closures),
  and host objects (device values, `jitkc.var`, `jitkc.func` handles, alias scopes).
- **Numbers.** Integer and float subtypes: `/` and `^` always give a float; `//` and `%` floor (`-7 // 2 == -4`,
  `-7 % 2 == 1`); integer arithmetic wraps; integer `//` or `%` by zero is an error; a float used as an integer
  (table key, bitwise operand, `for` limit) must have an exact integer value. A float prints with 14 significant
  digits and keeps `.0` when it has an integer value (`2.0 .. ""` is `"2.0"`, `1e16 .. ""` is `"1e+16"`). Strings
  convert to numbers in arithmetic (`"10" + 1 == 11`), not in bitwise operations.
- **Syntax.** All of Lua 5.4's statements and expressions except `goto`, labels and local attributes: `local`,
  `local function`, `function a.b:c()`, `if`/`elseif`/`else`, numeric and generic `for`, `while`, `repeat`/`until`,
  `do`, `break`, `return`, multiple assignment, varargs, method calls, `f"str"` and `f{...}` calls, long strings and
  comments, every escape sequence, hexadecimal and float numerals.
- **Evaluation order.** Operands and arguments left to right; in a multiple assignment the targets' tables and
  keys first, then the values, then the stores from the last target to the first. Device operations follow this
  order, so it fixes the order of BIR ops.
- **Tables.** `#t` of a sequence is its length (keys from 0 are not counted, so a 0-based array of n items has
  `#t == n - 1`); a constructor's positional items, nils included, fill indices 1..n. `pairs` order is
  deterministic (see below).
- **Metatables.** `__index`, `__newindex` (tables or functions, chained), `__call`, the arithmetic, bitwise,
  concatenation, comparison (`__eq`, `__lt`, `__le`), `__len` and `__unm` metamethods, `__tostring`, `__name`,
  `__metatable`, `__pairs`. Strings have the string library as their metatable's `__index`.
- **Functions.** Closures capture variables, and every loop iteration has its own loop variable; `return f(x)` is
  a tail call; variadic functions; any number of results.
- **Errors.** `error(msg [, level])` and `assert` add `file:line:` like Lua's; runtime errors name the value
  (`attempt to index a nil value (local 'p')`, `(global 'x')`, `(field 'y')`, `(upvalue 'z')`, `(method 'm')`);
  every diagnostic carries a traceback whose frames are named as Lua names them.
- **Libraries.**
  - base: `assert`, `error`, `getmetatable`, `ipairs`, `next`, `pairs`, `print` (jitkc: to stderr with the kernel
    line), `rawequal`, `rawget`, `rawlen`, `rawset`, `select`, `setmetatable`, `tonumber`, `tostring`, `type`, `_G`.
  - `table`: `concat`, `insert`, `move`, `pack`, `remove`, `sort`, `unpack`.
  - `string`: `byte`, `char`, `format`, `len`, `lower`, `rep`, `reverse`, `sub`, `upper`, also as methods (`s:sub(2)`).
  - `math`: `abs`, `acos`, `asin`, `atan`, `ceil`, `cos`, `exp`, `floor`, `fmod`, `huge`, `log`, `max`,
    `maxinteger`, `min`, `mininteger`, `modf`, `pi`, `sin`, `sqrt`, `tan`, `tointeger`, `type`, `ult`.
  - `jitkc`, `knob`, `target` and the descriptor's params are the front end's, the same for both implementations
    (`reference.md`).

There is no syntax or semantic mapping between Lua and jkl: a construct jkl has means what it means in Lua 5.4.

## What jkl leaves out

| Left out | Why | What a kernel gets instead |
|---|---|---|
| `goto` and labels | unused; unstructured jumps make generator code harder to read | a syntax error: `'goto' is not part of jkl`, `labels ('::name::') are not part of jkl` |
| `<const>` and `<close>` local attributes | unused | a syntax error: `local attributes ('<const>', '<close>') are not part of jkl` |
| `pcall`, `xpcall` | kernel errors are diagnostics, never caught and retried | the globals are nil |
| `load`, `loadfile`, `dofile`, `require`, binary chunks | kernels never load code; modules come from the host's snapshot (`jitkc.import`) | the globals are nil (they were removed from Lua's sandbox too) |
| coroutines, `io`, `os`, `debug`, `package`, `utf8` | no use in a compile-time generator; no file, clock or environment access | not defined (none was in Lua's sandbox) |
| `collectgarbage`, `warn`, `_VERSION` | no collector control; no warnings channel | not defined |
| string patterns (`find`, `match`, `gmatch`, `gsub`) | backtracking runs unbounded inside one call | jitkc's error, as before: `string pattern functions ... are not available in kernel code` |
| `string.pack`, `unpack`, `packsize`, `dump` | unused | not defined |
| `math.random`, `randomseed` | kernel code is deterministic | not defined (jitkc removed them from Lua too) |
| `__gc`, `__close`, `__mode` | no finalizers or weak tables: a compile is one short run | ignored |

## Where jkl and the vendored Lua can differ

None of these reaches a kernel in the tree: the gates show identical output for all of them. They are listed so that
nobody depends on them.

- **Lua's own nondeterminism.** Lua seeds its string hash per state (address and clock), so some of its output
  varies from run to run; jkl's does not.
  - `pairs` visits keys in hash order in Lua (pitfall 25). jkl visits the array part in index order, then the other
    keys in the order they were added (a key removed and added again may move to the end). The same program always
    gives the same order.
  - A host function reachable under several names (jitkc registers one stub as `string.find`, `match`, `gmatch`
    and `gsub`): Lua's traceback and argument errors pick one name at random, jkl the first registered
    (`string.find`). The regression case `hang-lua-pattern` prints that name.
  - `table.sort` randomizes the pivot of a large unbalanced partition in Lua (clock and time); jkl keeps the middle
    element, so its order is deterministic. Without that randomization jkl sorts exactly as Lua does, ties included.
- **`#` of a table that is not a sequence** (`t[1], t[2], t[4]` set, `t[3]` nil). Lua defines the result as any
  border, and its choice depends on how it sized the table's array part; jkl returns the border at the end of its
  array part (`2` here, where Lua gives `4`). No kernel or std path takes the length of a non-sequence (measured on
  every descriptor's paths).
- **Budgets.** The step budget (50 million, deterministic) counts operations: statements, calls, operators, index
  operations and loop iterations, not Lua VM instructions, so a straight-line kernel spends a similar number of
  steps. An endless loop stops with the same message at a possibly different line.
- **Depth limits.** Language function calls nest at most 1,000 deep (`stack overflow`; Lua allows several hundred
  thousand). Host-call nesting (metamethods, `jitkc` bodies, imports) and syntax nesting stop at 200, as in Lua
  (`C stack overflow`).
- **Memory.** Objects are reference-counted and freed when unreachable (a reference cycle lives until the compile
  ends); every allocation goes through the front end's budgeted allocator, with the same 256 MB cap. The bytes used
  differ in detail from Lua's collector, so a program near the cap may stop at a different point with the same
  message.
- **Register limit.** Lua rejects an expression or function that needs more than 255 registers; jkl has no
  registers. It keeps Lua's limits of 200 locals and 255 upvalues per function.
- **Addresses.** `tostring` of a table or function shows an address in both, and it differs between runs.

## The sandbox and limits

| Property | How jkl provides it |
|---|---|
| No file, OS, clock or code loading | the language has none of them; the libraries are the four above |
| Imports from the host's snapshot | `jitkc.import` runs only text the compiler resolved before the kernel ran (`modules.md`) |
| Deterministic memory cap | every object and buffer comes from the front end's budgeted allocator (256 MB) |
| Deterministic operation cap | the front end's count hook, called every 1,000 steps (50 million) |
| Bounded native calls | no pattern matching; `string.rep` and `table.unpack` check their sizes before they allocate |
| Content keys over token streams | unchanged: the key hashes the kernel text and each module's token stream (`modules.md`) |
| `file:line` on every IR op | each operation records the line Lua attributes to it (below), so locations match |
| Errors unwind C++ frames | errors are C++ exceptions, so the builder's locals are destroyed |
| Several compiles at once | a state shares nothing with another; the API's few statics are thread-local |

## Source lines

Every BIR op and diagnostic names the line that ran, so jkl records, for each operation, the line Lua 5.4 gives it:

- a call: the line of its `(` (or of the string or `{` argument);
- `o:m(...)`: the method lookup at the line of `m`;
- `+ - * / // % ^ & | ~ << >> ..` and unary operators: the operator's line (a chain `a .. b .. c` concatenates
  at once, at the line of its last `..`);
- `== ~= < <= > >=`: the line of the right operand's last token;
- `t[k]` and `t.k`: the line where the value is first needed, which is at the next `.`, `[`, `:` or `(`, at a
  binary operator, at a `,` in a list, at the `)` of a parenthesized expression or argument list, or at the end
  of the statement's expressions;
- `t[k] = v`: the line of the last token of the assigned expressions; `function t.f()` at the `function` line.

A multi-line expression therefore puts each op on the line of its operator, as before.

## Pitfalls

`pitfalls.md` lists the mistakes Lua lets through silently (a device value as an `if` condition, `v == 3` on a
device value, stray globals). jkl keeps Lua's behavior for each of them: rejecting them would change what valid
kernels do (std tests optional device values with `if v then`, and kernels define global helper functions). jkl
removes one hazard outright, the varying `pairs` order (pitfall 25), without changing the output of any valid kernel.

## Evidence

`tools/frontend_gate.py` builds a corpus from the tree: every descriptor under `kernels/`, `ported/`, `tests/`,
`examples/` and `kb/gpu/probes` on every target in the target table, with its defaults, its catalog vectors, its
fusion requests and up to 2,000 enumerated or sampled knob vectors per target, plus the cases in
`tests/robust/regressions`. Gate A compares `jitkc bir --locations` (the BIR text with every op's location, the
exact float constants and the artifact notes, or the diagnostic with its traceback) between the two builds; Gate B
compiles a subset and compares the code-object bytes, the launch metadata and the content key.

The tests in `tests/jkl` run in CTest (`-L nogpu`):

| Test | Checks |
|---|---|
| `jitkc_jkl_semantics` | 213 cases (`tests/jkl/cases/semantics.cases`: errors and their names, tracebacks, lines of multi-line expressions, numbers, strings, metamethods, closures, sort ties, syntax errors, budgets) against the outputs Lua 5.4.7 gave (`semantics.expected`) |
| `jitkc_jkl_unit` | memory accounting and the cap, a close that frees everything (cycles included), the step budget, the recursion and nesting limits, the iteration order, states on several threads, recovery after errors |
| `jitkc_jkl_differential` | while the vendored Lua is in the tree: every kernel and std path of every descriptor on every target, and the cases, through `tests/jkl/mock_front.cpp` (the front end's sandbox with recording stand-ins for the builder) built against jkl and against Lua |

`tests/jkl/mutation_check.py` mutates the interpreter in the places that must match Lua exactly (floor division,
number text, constructor lengths, operand and store order, sort ties, every line rule, value names, tail calls,
error levels, loop counts, closures per iteration, the memory budget) and checks that a test fails for each.

## Code layout

| File | Contents |
|---|---|
| `src/jkl/lex.cpp` | the lexer (Lua 5.4's tokens, escapes and numerals; its error messages) |
| `src/jkl/parse.cpp` | the parser: syntax tree with resolved locals and upvalues, and the source line of each operation |
| `src/jkl/interp.cpp` | the evaluator, calls and tail calls, metamethods, errors, tracebacks, budgets |
| `src/jkl/table.cpp`, `number.cpp` | tables (array part and insertion-ordered hash part); number conversions and arithmetic |
| `src/jkl/lib_*.cpp` | the base, table, string and math libraries |
| `src/jkl/sort_lua_derived.cpp` | `table.sort`, adapted from Lua 5.4.7 (MIT; `THIRD_PARTY_LICENSES.md`) for its exact order of equal elements |
| `src/jkl/lua_api.h`, `capi.cpp` | the embedding API: the stack interface `lua_front.cpp` uses, with the names and behavior of the Lua C API functions it calls |

jkl is jitkc's own code, written from the Lua 5.4 reference manual and Lua's observed behavior; only
`sort_lua_derived.cpp` is derived from Lua's source.

## Changing the language

- A new `jitkc` function or method: `lua_front.cpp` as before (`reference.md`); both implementations get it.
- A language or library change: add a case to `tests/jkl/cases/semantics.cases` and regenerate
  `semantics.expected` with the Lua oracle (`tests/jkl/differential.py MOCK_JKL MOCK_ORACLE --cases-only
  --write-expected ...`) while Lua is in the tree; run `tools/frontend_gate.py` on the corpus before merging.
