# Modules (`jitkc.import`) and jitkc-std

Source: `src/core/modules.{h,cpp}` (resolution, key), `src/front/jkl_front.cpp` (`b_import`), `std/*.lua`
(the standard library). Regression checks: `tests/diagnostics/check_diagnostics.py` §8 (`mod.jitkc`, CPU);
`jitkc_test_std tests/std gfx1151` (GPU: the std.shuffle / std.buffer / swizzled std.lds helpers no shipped
kernel uses).

## Using a module

```lua
code:
  local wmma = jitkc.import("std.wmma")      -- a table of functions; run once per compile, cached
  local W = wmma.atom(knob.dtype)
```

- A module is a jkl file that **returns a table**. It runs at compile time, like kernel code, and builds
  device code only when the kernel calls its functions.
- `jitkc.import` takes a **string literal**. The compiler scans the kernel (and every module it finds) for
  `jitkc.import("...")` literals **before** running the kernel, reads those files, and hashes their text
  into the artifact key. `local n = "std.wmma"; jitkc.import(n)` fails with
  `module 'std.wmma' was not named by a string literal`. Conditional imports are fine
  (`if knob.x then jitkc.import("std.softmax") end`): every literal is resolved, only the executed ones run.
- Kernels still never open files: the compiler reads module text, the kernel only runs that snapshot. The
  text that ran is exactly the text that was hashed.
- A module sees the base library, `jitkc`, `target` and `print`, **not** the descriptor's params or `knob`:
  pass what it needs as arguments. Its own globals are private to it.
- Import cycles fail: `import cycle: a -> b -> a`.

## Where names resolve

| Name | Searched |
|---|---|
| `std.<a>[.<b>...]` | only the std the compiler uses (below): `<std>/<a>/<b>.lua`. A kernel directory cannot shadow std. `jitkc.import("std")` is `std.version`. |
| any other dotted name `x.y` | each extra root in order, as `<root>/x/y.lua`: first the descriptor's `module_paths` (relative to the descriptor file), then the context's module paths |

- **std is compiled into the library** (`jitkc_client`; generated from `B/std` by `cmake/embed_std.cmake`
  at build time, `std/**/*.lua` + `VERSION`): no path is baked in and no file is read. Metadata module paths
  read `embedded:std/x.lua`. Override: `jitkcContextOptions_t.stdDir`, `jitkc --std-dir DIR` (a directory, read
  as before). A development build with `-DJITKC_DEV_STD_DIR=ON` defaults to the live `B/std` instead, so std
  edits need no rebuild; a release build never does. Without it, **edit std then rebuild** (only the
  generated table and the link run), or pass `--std-dir B/std`.
- **Version pin:** descriptor `"std": "1"` names the std major the kernel is written against. A kernel that
  imports std (transitively) against another major fails closed (`unsupported`, before any jkl runs); without
  the field it compiles against the current major with a metadata warning. `std/VERSION` (and
  `std.version`'s `VERSION_STRING`) is the library semver.
- Extra roots: descriptor `"module_paths": ["common"]`; C API `jitkcContextOptions_t.modulePaths` /
  `modulePathCount`; `jitkc --module-path DIR` (repeatable). A descriptor root stays inside the descriptor's
  directory, as `"kernel"` does: an absolute path, a drive or a `..` component is a parse error. Roots
  elsewhere (a directory shared by several descriptors) come from the host: context module paths or
  `--module-path`. A descriptor root needs the kernel to be loaded with `jitkcKernelLoadFile` (a descriptor
  loaded from memory has no directory).
- Names are dotted identifiers (`[A-Za-z_][A-Za-z0-9_]*`, separated by `.`); no paths, no `..`.

## Key, metadata, diagnostics

- Artifact key = build id, LLVM version, descriptor, kernel text, **every resolved module's name and jkl
  token stream** (comments and layout dropped: editing a module's header or comments does not re-key AOT
  artifacts; any token edit does), the names that resolved to nothing, the **std version** (when std is
  used), knobs, target, fusion request. The kernel file itself enters raw (its lines are what diagnostics
  name). Get the key without compiling: `jitkcCompileKey` / `jitkc key`.
- Artifact metadata `"modules"`: `{name, file, path, digest}` (digest of the exact text) for each module the
  kernel names (transitively; a superset of what one knob vector runs); `"std_version"` when std is used.
- Locations: an error raised in a module names the module file and line (`std/wmma.lua:75: ...`, or
  `diagmod/good.lua:5` for a module under an extra root), and the jkl traceback continues to the kernel
  line. IR ops built inside a module record `kernel.jitkc:<line> via std/x.lua:<line>`, so verifier errors
  name both: `mod.jitkc:18: value %8 (defined at mod.jitkc:17 via diagmod/good.lua:10) is used by ...`.
- `jitkc.require` inside a module rejects the compile as `unsupported`, like in a kernel.

## Writing a module

- Document the API at the top of the file: a usage snippet, the hardware facts (with their labels), and
  each option's trade-off.
- Functions take device values and jkl numbers, return device values; never cache a device value in a
  module table across calls (a value made inside one `jitkc.for_` body is invalid after it; a loop helper
  that carries state takes and returns it, and passes it to `jitkc.for_` as iter_args). Make per-lane
  constants in a constructor the kernel calls at top level (`wmma.lanes(tid)`).
- Iterate tables that drive code generation in a deterministic order: `pairs()` order over string keys
  varies between runs, so the same source could give different code. Use arrays, or sort the keys.
- Use `error(msg)` for API misuse, `jitkc.require(cond, msg)` for an unsupported target/dtype.
- Pick intrinsic spellings by `target` facts and `jitkc.llvm_version()`, in one table per module.

## jitkc-std modules (`B/std/`)

The index lists modules only. To see which kernels import a module, run
`python3 kb/tools/jitkc_reuse.py --users [std.<module>]`.

<!-- std-index:begin -->

jitkc-std 1.1.0. Generated from the module headers by `kb/tools/std_index.py --write`; do not edit by hand.

| Module | Layer | Purpose | API | M.VERSION | Targets |
|---|---|---|---|---|---|
| `std.hook` | ? | fusion hook calls for blocks, fail-closed on undeclared names (L0). | `check(name,kind)`<br>`requested(name)`<br>`epilogue(name,v,coords,valid)` | 1 | all (compile time only). VERIFIED by tests/lang/check_lang.py (jitkc.hooks) and every block's |
| `std.buffer` | L0 | AMDGPU raw buffer resources: bounds-checked loads (out of range -> 0) and stores | `masked(off,ok)`<br>`resource(base,nbytes,opts)`<br>`:load(off,t,soff,opts)`<br>`:load_partial(off,t,soff,opts)`<br>`:load_elem(off,t,opts)`<br>`:store_elem(off,v,opts)`<br>`:load_lds(lds,bytes,off,soff,opts)`<br>`:store(off,v,soff,opts)`<br>`:store_partial(off,v,soff,opts)` | 6 | all (VERIFIED(hw) gfx1151; the gfx9 flags VERIFIED by the CDNA kernels on gfx942/gfx950). |
| `std.convert` | L0 | numeric conversions whose rounding is part of the kernel's contract. | `bf16_rne_pack(v)`<br>`bf16_round_bits(b,mode)`<br>`bf16_word(lo,hi,pack)`<br>`bf16x2(lo,hi,opts)`<br>`sat(x,lo,hi)`<br>`to_int_sat(x,to,lo,hi)` | 2 | all (integer ops; "perm" is v_perm_b32, every target). |
| `std.math` | L0 | transcendental and min/max forms with named accuracy / NaN contracts (L0). | `exp2(x,mode)`<br>`rcp(x,mode)`<br>`rsq(x,mode)`<br>`max(a,b,nan)`<br>`min(a,b,nan)`<br>`dx10_clamp(on)`<br>`tanh(x)`<br>`erf(x)`<br>`fma2(a,b,c)`<br>`sigmoid(x,mode)`<br>`silu(x,mode)`<br>`gelu(x,form)` | 2 | all (v_exp / v_rcp / v_rsq exist on every target; llvm.maximum lowers everywhere). |
| `std.mfma` | L0 | wave64 MFMA atoms (CDNA1-4: gfx908, gfx90a, gfx942, gfx950) with the std.mma atom contract. | `default_shape(ab,name)`<br>`wide_shape(ab,shape)`<br>`has(ab,shape,b)`<br>`blgp_src(blgp,lane)`<br>`atom(p,acc,shape)`<br>`:acc_in(vals)`<br>`:acc_out(vals)`<br>`:lanes(lane)`<br>`:lanes_static(lane)`<br>`:block(ln)`<br>`:zero_acc()`<br>`:a_src_block(b)`<br>`:operand(v)`<br>`:mma(a,b,c,opts)`<br>`:runs(ln)`<br>`:load_row(bp,rowbase,ln)`<br>`:round(v)`<br>`:split(v)`<br>`:load(ptr,off,align)`<br>`:k0(ln)`<br>`:lane_offset(ln,ld)`<br>`:c_group_row0(ln,g)`<br>`:c_row(ln,i,base)`<br>`:c_col(ln,base)`<br>`:a_coord(ln,e)`<br>`:b_coord(ln,e)`<br>`:c_coord(ln,i)`<br>`sparse_atom(p)`<br>`scaled_atom(p)`<br>`has_scaled()`<br>`:lanes(lane)`<br>`:lanes_static(lane)`<br>`:zero_acc()`<br>`:a_coord(ln,e)`<br>`:b_coord(ln,e)`<br>`:scale_coord(ln)`<br>`:c_row(ln,i,base)`<br>`:c_col(ln,base)`<br>`:c_coord(ln,i)`<br>`:runs(ln,bits)`<br>`:load_row(bp,rowbase,ln,which)`<br>`:mma(a,b,c,sa,sb,opsel)`<br>`has_sparse()`<br>`:index(pos)`<br>`:lanes(lane)`<br>`:lanes_static(lane)`<br>`:zero_acc()`<br>`:operand(v)`<br>`:a_operand(v)`<br>`:mma(a,b,c,idx)`<br>`:k0(ln)`<br>`:a_coord(ln,e,pos)`<br>`:b_coord(ln,e)`<br>`:c_row(ln,i,base)`<br>`:c_col(ln,base)`<br>`:c_coord(ln,i)` | 6 | VERIFIED(hw) by jitkc_test_mfma (every form the target has vs a CPU reference, and the gemm_blocks |
| `std.mma` | L0 | one matrix-multiply atom contract over every target family (L0). | `check(A,who)`<br>`family()`<br>`:lanes(tid)`<br>`:zero_acc()`<br>`:operand(v)`<br>`:mma(a,b,c)`<br>`:k0()`<br>`:lane_offset()`<br>`:a_coord(_,e)`<br>`:b_coord(_,e)`<br>`:c_coord()`<br>`:c_row(_,_,base)`<br>`:c_col(_,base)`<br>`atom(p)`<br>`publish(A,key)` | 5 | per family above; an unknown family is an error. |
| `std.shuffle` | L0 | cross-lane data movement with named patterns instead of magic constants. | `permlanex16(x,sel,opts)`<br>`xor16(x,opts)`<br>`perm(a,b,sel)`<br>`half_selectors(ln)`<br>`pack2(p0,p1,dtype,rounding)`<br>`dpp(x,ctrl,opts)`<br>`swizzle(x,pattern)`<br>`from_lane(x,src)`<br>`permlane32_swap(x,y,opts)`<br>`xor32(x,how)`<br>`ballot(pred)`<br>`none(pred)`<br>`readfirstlane(x)`<br>`reduce(x,op,lanes)`<br>`tree(vals,op2,op3)`<br>`fold(vals,op,init)` | 1 | as listed above. VERIFIED(hw) gfx1151; wave64 parts (swizzle, bpermute, ballot.i64) |
| `std.target` | L0 | per-architecture facts derived from the compiler's target table, in one place. | `facts()`<br>`lds()`<br>`require(cond,why)`<br>`status(module)` | 7 | the target table except gfx9-4-generic (no facts yet: an error, like an unknown target); lds(): every |
| `std.types` | L0 | compile-time helpers for jitkc type strings (pure jkl, emit no device code). | `parts(t)`<br>`elem(t)`<br>`lanes(t)`<br>`vec(e,n)`<br>`bits(t)`<br>`bytes(t)`<br>`is_float(t)`<br>`const(v,x)`<br>`mangle(t)` | 1 | all. Do not use for: device values' contents (this module only reads type strings). |
| `std.version` | L0 | the jitkc-std library version, and a fail-closed major pin a kernel can declare today. | `pin(major)`<br>`at_least(major,minor)` | 1 | all (no device code). |
| `std.wmma` | L0 | wave32 WMMA atoms for RDNA3/3.5 (gfx11), RDNA4 (gfx12) and gfx1250. | `family()`<br>`atom(ab,acc,opts)`<br>`lanes(tid)`<br>`:k_hw(ln,e)`<br>`:k_run(ln,e)`<br>`:a_coord(ln,e)`<br>`:b_coord(ln,e)`<br>`:c_coord(ln,r)`<br>`:lanes(tid)`<br>`:lanes_static(lane)`<br>`:zero_acc()`<br>`:zero()`<br>`:operand(v)`<br>`:mma(a,b,c)`<br>`:k0(ln)`<br>`:lane_offset(ln,ld)`<br>`:runs(ln)`<br>`:load_row(bp,rowbase,ln)`<br>`:load(ptr,off,align)`<br>`:c_row(ln,r,base)`<br>`:c_col(ln,base)`<br>`:acc_to_b(vals,how,ln)`<br>`scaled_atom(p)`<br>`:lanes(tid)`<br>`:lanes_static(lane)`<br>`:zero_acc()`<br>`:a_coord(ln,e)`<br>`:b_coord(ln,e)`<br>`:scale_coord(ln)`<br>`:c_row(ln,r,base)`<br>`:c_col(ln,base)`<br>`:c_coord(ln,r)`<br>`:runs(ln,bits)`<br>`:load_row(bp,rowbase,ln,which)`<br>`:mma(a,b,c,sa,sb)` | 4 | gfx11 (RDNA3/3.5) VERIFIED(hw) gfx1151; gfx12 VERIFIED(hw) gfx1201; gfx1250 COMPILED; every |
| `std.copy` | L1 | cooperative global -> LDS tile copies, split into stages (issue / commit) so a pipeline | `plan(p)`<br>`:issue(row0,col0,buf)`<br>`:lds_type()`<br>`:commit(buf,regs,dummy)` | 3 | "regs" all (VERIFIED(hw) gfx1151, gfx942, gfx950 through the GEMM kernels std was extracted from, |
| `std.grid` | L1 | workgroup -> tile mapping: grouped raster, XCD remap, split-K / batch decode (L1). | `xcd_remap(pid,G,xcds)`<br>`grouped(pid,p)`<br>`split(pid,s)` | 1 | all (integer ops). The XCD remap pays on gfx942 (+7..12% at 4096^3, kb/gpu/gfx942.md); on |
| `std.index` | L1 | index arithmetic: flat <-> multi-dimensional coordinates, runtime divisors with magic | `split(x,dims,opts)`<br>`flatten(coords,dims)`<br>`conv_in(o,r,geo,extent)`<br>`conv_origin(o,geo)`<br>`conv_out(extent,k,geo)`<br>`divisor(d)`<br>`:div(x)`<br>`:rem(x)`<br>`:divrem(x)`<br>`divisor_from(mb,l,d)`<br>`divisor64_from(mb,l,d)`<br>`divisor64(d)`<br>`:div(x)`<br>`:rem(x)`<br>`:divrem(x)` | 3 | all (integer ops; llvm.ctlz for divisor setup). |
| `std.lds` | L1 | shared-memory (LDS) tile layouts and cooperative global -> LDS copies. | `layout(p)`<br>`:alloc(elem,extra,name)`<br>`:offset(buf,r,c)`<br>`:frag_base(W,ln,row0)`<br>`:frag_at(base,buf,drow,k)`<br>`:load_frag(W,ptr,base,buf,drow,k)`<br>`cost(m,addrs,dw,wave)`<br>`layout_align(f,es)`<br>`layout_prices(f,elem,accesses)`<br>`layout_cost(f,elem,accesses)`<br>`frag_access(W,ksteps)`<br>`copy_access(p)`<br>`derive(p)`<br>`read_tr16(ptr,idx)`<br>`read_shifted(ptr,dword_base,nd,shift,align)`<br>`arena(p)`<br>`:region(name,elem,count,phase)`<br>`:reserve(name,need)`<br>`:bytes()`<br>`:alloc()`<br>`:list(phase)`<br>`:names()`<br>`:region_ptr(name)`<br>`:enter(phase,opts)`<br>`copy_plan(p)`<br>`:load_global(ptr,row0,ld,col0,vt,align)`<br>`:buffer_offsets(row0,ld,esize)`<br>`:load_buffer(res,offs,col0,vt,esize)`<br>`:store(ptr,L,buf,regs,align,dummy)` | 8 | all (plain offsets and loads); frag_base / frag_at / load_frag take any std.mma atom; swizzle = "auto" |
| `std.view` | L1 | tensor views: a base pointer, extents and strides, with bounds and buffer resources (L1). | `new(p)`<br>`:offset(c)`<br>`:at(c)`<br>`:load(c,t,align)`<br>`:store(c,v,align)`<br>`:valid(c)`<br>`:slice(c)`<br>`:tile(origin,sizes)`<br>`:window(origin,sizes)`<br>`:bytes()`<br>`:resource(opts)` | 2 | all. Do not use when: strides are negative (offsets assume a non-negative layout), or the |
| `std.fma_tile` | L2 | a thread's VALU register-tile GEMM (f32 FMAs) in the issue order RDNA and CDNA want (L2). | `plan(p)`<br>`:slot(i,j)`<br>`:zero()`<br>`:get(acc,i,j)`<br>`:step(acc,a,b)` | 1 | all. COMPILED gfx1151, gfx1201, gfx942 (tests/kernels/valu_gemm, ISA rules in valu_gemm.test.json); |
| `std.frag` | L2 | register-tile values over an MMA atom, with named layout conversions (L2). | `zero(A,role,p)`<br>`get(F,i,j)`<br>`set(F,i,j,v)`<br>`mma(F,af,bf,opts)`<br>`each(F,fn)`<br>`map(F,fn)`<br>`convert(F,to,opts)`<br>`store(F,p)` | 3 | the std.mma families. Do not use when: the tile is consumed from LDS (store it with |
| `std.mask` | L2 | attention masks as key spans, and predicated fills (L2). | `span(p)`<br>`visible(rel,span)`<br>`causal(q,kv,off)`<br>`fill(ok,v,fill)` | 1 | all (integer ops). Do not use when: the mask is data (a boolean / additive mask tensor): |
| `std.quant` | L2 | quantization helpers (symmetric int8 today; fp8 / MX once the type system has them). | `int8_sym(amax)`<br>`to_int8(v,inv,opts)` | 2 | all. |
| `std.reduce` | L2 | lane-vector, wave and workgroup reductions with named strategies. | `sum(a,b)`<br>`lanes(v,op)`<br>`wave(x,op,opts)`<br>`block_n(vals,op,opts)`<br>`block(v,op,opts)` | 1 | all; "dpp" is RDNA and gfx1250 (falls back to "swizzle" elsewhere). VERIFIED(hw) gfx1151 (wave32); |
| `std.rng` | L2 | counter-based random numbers. | `philox4x32(c0,c1,k0,k1)`<br>`philox(seed,off)` | 1 | all (plain integer ops; the high product is an i64 multiply). |
| `std.scan` | L2 | prefix sums (and any associative op) over lanes, waves and a workgroup (L2). | `sum(a,b)`<br>`wave(x,op,opts)`<br>`block(x,op,opts)` | 1 | all (wave32 and wave64). Do not use when: a single total is wanted (std.reduce is cheaper). |
| `std.softmax` | L2 | online (streaming) softmax state for attention-style K loops. | `online(p)`<br>`:max_of(vals)`<br>`:sum_of(vals)`<br>`:step(vals,opts)`<br>`:rescale(accs,st)`<br>`:finish()`<br>`:lse(fin)` | 1 | all for the arithmetic; the default combine (xor16) is wave32 gfx10+: pass `peer` on |
| `std.welford` | L2 | streaming mean / variance (Welford) with lane, wave and workgroup merges (L2). | `init()`<br>`push(st,x)`<br>`merge(a,b)`<br>`from_sums(n,s,ss)`<br>`wave(st,opts)`<br>`block(st,opts)`<br>`finish(st)` | 1 | all (wave32 and wave64; the peer moves of std.reduce). |
| `std.xwg` | L2 | reductions across workgroups (L2): deterministic two-pass partials, single-pass last-block, | `store_partial(ws,slot,v,tid)`<br>`reduce_partials(ws,base,count,op,opts)`<br>`atomic_sum(p,v,tid)`<br>`last_block(p)`<br>`atomic_max(p,v,tid)`<br>`atomic_min(p,v,tid)` | 2 | all. VERIFIED(hw) last_block, atomic_max gfx1151 (tests/std/selftest/xwg.jitkc, one and several |
| `std.pipeline` | L3 | software pipelining of a tiled K loop (prologue / steady state / drain). | `vars(regs)`<br>`set(vars,regs)`<br>`get(vars)`<br>`kloop(p)`<br>`pingpong(p)`<br>`kloop_carry(p)` | 4 | all (control flow only). VERIFIED(hw) gfx908 / gfx90a / gfx942 through tests/kernels/gemm_blocks |
| `std.sched` | L3 | scheduling hints and waits with named masks instead of magic numbers (L3). | `fence(mask)`<br>`group(mask,size,sync)`<br>`pattern(groups,reps,sync)`<br>`iglp(n)`<br>`prio(n)`<br>`region(groups,fn,opts)`<br>`ds_read_cycles(bytes)`<br>`hotloop_counts(p)`<br>`hotloop(p)`<br>`wait_vm(n)`<br>`wait_lgkm(n)`<br>`wait_all()` | 3 | all. VERIFIED by |
| `std.tiles` | L3 | work decomposition over workgroups: persistent tile loops, split-K and stream-K ranges (L3). | `grid_count()`<br>`groups(d)`<br>`persistent_carry(total,inits,body,nwg)`<br>`persistent(total,body,nwg)`<br>`split_k(ks,splits,K,BK)`<br>`stream_k(pid,nwg,num_tiles,iters_per_tile)`<br>`stream_k_tile(r,iters_per_tile)` | 2 | all. Do not use when: tiles map 1:1 to workgroups (std.grid). |
| `std.block.attn` | L4 | one KV-tile step of flash attention on register fragments (L4). | `step(p)` | 1 | gfx11 (WMMA). Do not use when: the KV loop needs interleaved stages (softmax(i) with mma(i+1)): |
| `std.block.gemm` | L4 | a workgroup GEMM main loop over any std.mma matrix atom, split into stages (L4). | `atom(p)`<br>`kmajor_layout(q)`<br>`:alloc(elem)`<br>`:offset(buf,r,c)`<br>`:store_offset(buf,k,r)`<br>`:copy_view()`<br>`:frag_base(W,ln,row0)`<br>`:frag_at(base,buf,drow,k)`<br>`:reads_per_frag(W)`<br>`:load_frag(W,ptr,base,buf,drow,k)`<br>`:reads_per_frag()`<br>`:frag_base(W,ln,row0)`<br>`:issue(k)`<br>`:commit(_,regs)`<br>`:load_frag(W,_,_,_,drow,kk)`<br>`lds_need(p)`<br>`new(p)`<br>`:issue(k)`<br>`:commit(buf,regs)`<br>`:fragments(buf,kk)`<br>`:step_reads()`<br>`:compute(buf)`<br>`:compute_overlapped(buf)`<br>`:prime_fragments(buf)`<br>`:carried()`<br>`:carry_set(af,bf)`<br>`:compute_fused(buf,nbuf,item)`<br>`:acc_enter()`<br>`:acc_ready()`<br>`:chunked()`<br>`:fold()`<br>`:total()`<br>`:hotloop(depth)`<br>`:mainloop(k_begin,ktiles,opts)`<br>`:store(p)`<br>`:out_coord(i,j,r,c)` | 11 | wmma_gfx11, wmma_gfx12, wmma_gfx1250 (COMPILED), mfma (any std.mma matrix atom); "dot" declines |
| `std.block.igemm` | L4 | implicit-GEMM convolution operand A (channels-last input) as GEMM rows (L4). | `pixel(m,d,geo)`<br>`base(px,d,c_off)`<br>`tap(rsrc,px,base,tap,c,d,geo,vt,ok_c,esize)` | 1 | all. Do not use when: the input is NCHW (use a transposed view; std.view). |
| `std.block.moe` | L4 | mixture-of-experts pieces: top-k routing, gathered rows, weighted scatter-add (L4). | `topk(logits,k,opts)`<br>`gather_row(x,tok,ld)`<br>`scatter_add(y,tok,ld,col,v,w,opts)`<br>`entry(tbl,i,opts)`<br>`count(counts,expert)` | 2 | all (f32 global atomic add: every jitkc target). Do not use when: E > 64 per thread (registers). |
| `std.block.quant` | L4 | block-scaled quantization of register-resident values (L4). | `lds_need()`<br>`int8_group(vals,opts)`<br>`dequant_int8(codes,scale)` | 1 | all. fp8 (OCP / FNUZ) and MX (E8M0 shared exponents, fp4 / fp6 codes) wait for the |
| `std.block.rows` | L4 | row-wise workgroup blocks: strided row sums, statistics, normalized stores (L4). | `lds_need(RED,n,phase)`<br>`scratch(RED,n)`<br>`sums(cols,NT,tid,n,f,RED,scratch)`<br>`stats(cols,NT,tid,load,kind,RED,scratch,eps)`<br>`store(cols,NT,tid,f,p)` | 1 | all (std.reduce). Do not use when: the row fits a register-resident path the kernel wants |
| `std.epilogue` | L4 | writing matrix-atom accumulators out: fusion hooks, conversion, packed stores. | `hook_each(name,vals,coords_of,valid)`<br>`store_acc(W,ln,acc,p)`<br>`staged_layout(W,p)`<br>`store_acc_staged(W,ln,acc_of,p)`<br>`gather8(W,ln,vals,dtype,how)` | 3 | hook_each: any. store_acc: every std.mma atom with one block (c_row / c_col; not the MFMA 4x4x4 |

<!-- std-index:end -->

`std.wmma` makes the kernels on it compile for gfx12 with the gfx12 operand layout
(`gemm_wmma_lds --target gfx1201` emits 4-VGPR `v_wmma_f32_16x16x16_f16` operands); that layout is
UNVERIFIED on hardware. `acc_to_b` / `gather8 "perm"` are gfx11-only (`jitkc.require`).

Test kernels on std: `tests/kernels/gemm_sched` (block.gemm, wmma, mfma, pipeline, sched), `tests/kernels/rownorm`
(reduce), `tests/kernels/stencil2d` (index), `tests/kernels/gemm_blocks` (block.gemm, mma, tiles, grid) and `tests/kernels/valu_gemm` (fma_tile).

## Module bundles (self-contained output)

`jitkc hipdnn` copies every module a kernel imports into `<out>/jitkc_modules/` (std modules under `std/`,
taken from the std the compiler uses) and writes `jitkc_modules/digests.json` (`{"modules": {name: digest},
"std_version"}`). For a descriptor loaded from a file, the compiler looks at `<descriptor dir>/jitkc_modules`:
- **with `digests.json`**: every listed module comes from the bundle (it wins over the embedded std and every
  root, so a catalog keeps compiling against the std it was built with) and **only while its text has the
  recorded digest**; an edited or torn bundle is an error naming the file and both digests (fail closed).
  The std version is the bundle's.
- without it (older outputs): the bundle is searched last, only for names nothing else has.
The key covers module name + tokens, not location, so a bundled compile has the same key as the source-tree
compile. `jitkcKernelModulesJson(ctx, k, &json, &diag)` lists the resolved set (`name`, `path`,
`bundle_path`, `digest`, plus `missing` and `std_version`). Regression check: `check_diagnostics.py` §9.
`cmake --install` still copies std's sources to `<prefix>/share/jitkc/std` (to read, or as an explicit
`stdDir`).
