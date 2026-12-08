// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

//! Direct rocKE IR (`ck.dsl.ir/v1`) to gfx1151 HSACO compiler.

pub mod alias;
pub mod analysis;
pub mod asm;
pub mod ast;
pub mod fx;
mod fma_chains;
mod fma_mix;
#[rustfmt::skip]
pub mod gen_isa;
mod idioms;  // W15 climb r0 fix: SWAR popcount -> v_bcnt (`nopopcount` debug flag: off)
pub mod isa;
mod hashcons;
pub mod isel;
mod loadorder;
pub mod lds_swizzle;
pub mod mir;
mod mma_order;
mod pressure_trace;
pub mod opt;
pub mod parse;
mod parse_par;
pub mod peephole;
pub mod post;
pub mod print;
pub mod reassoc;
mod ring_form;
pub mod regalloc;
mod reload;
pub(crate) mod remat;
pub mod unroll;
pub mod voff_split;
mod scan;
mod scan_line;
pub mod session;
pub mod validate;
mod spill;
mod stream;
mod uniform_masks;
pub mod vopd;

use std::time::{Duration, Instant};

use crate::error::CompileError;
use crate::hsaco_writer::{write_kernel_object, KernelArgMeta, KernelObjectSpec};
pub use crate::target::Target;
use ast::{Scalar, Type};

thread_local! {
    /// rustgemm: AGPRs the kernel's `agpr_alloc = [lo, hi]` asks for (`lo`; 0: no request). Set by the
    /// parser for the kernel being compiled.
    static AGPR_ACC_REQUEST: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// rustgemm: records the kernel's AGPR request (see `AGPR_ACC_REQUEST`).
pub(crate) fn set_agpr_acc_request(lo: u32) {
    AGPR_ACC_REQUEST.with(|c| c.set(lo));
}

/// rustgemm: the AGPRs the kernel being compiled asks for (0: none).
#[allow(dead_code)]
pub(crate) fn agpr_acc_request() -> u32 {
    AGPR_ACC_REQUEST.with(|c| c.get())
}

thread_local! {
    /// rust-compiler-v2: the most AGPRs the kernel's `agpr_alloc = [lo, hi]` allows (`hi`; 256: the whole file).
    /// Set by the parser for the kernel being compiled.
    static AGPR_CAP: std::cell::Cell<u32> = const { std::cell::Cell::new(256) };
}

/// rust-compiler-v2: records the kernel's AGPR cap (see `AGPR_CAP`).
pub(crate) fn set_agpr_cap(hi: u32) {
    AGPR_CAP.with(|c| c.set(hi.min(256)));
}

/// rust-compiler-v2: the most AGPRs the kernel being compiled may use (256 unless `agpr_alloc` caps it).
pub(crate) fn agpr_cap() -> u32 {
    AGPR_CAP.with(|c| c.get())
}

/// Conservative-mode switches for bisecting miscompiles, e.g.
/// `ROCKE_DIRECT_DEBUG=waitall,nocoalesce,nolicm,noldsreuse,noldscse,nosimplify,nofuse,nosched,nodelay,novopd,noclause,nowiden,noshrink`
/// (and `nohashcons`, which parses repeated constants as written).
/// `nopeephole` skips the proven peephole rules, `nopeephole_<family>` one family of them.
/// `nounroll` leaves rolled the loops the IR does not mark `unroll = true` (`unroll::Auto`).
/// `noalias` keeps every pair of global accesses in order, as if no kernel argument were `noalias`.
/// `nohoist` leaves spill reloads right before their uses, where the spiller puts them (`reload`).
/// `nommaorder` keeps program order when it does not fit the VGPRs (`mma_order`).
/// `nomix` keeps shared f16 conversions (`fma_mix`); `nomasks` evaluates a row's guard at each use (`uniform_masks`).
/// `nodivbypass` runs the 64-bit expansion of every 64-bit division by a runtime value (`isel::div_bypass`).
/// `nointerleave` keeps long FMA accumulator chains in program order (`fma_chains`).
/// gfx950: `norelief` tries no window with its SGPR results sunk (`gfx9::relief`); `nozeroacc` keeps
/// the copies of a zero accumulator (`gfx9::zero_acc`); `noliteralreuse` moves a literal into a
/// register at each use (`gfx9::legalize`); `nom0hoist` reads an LDS DMA address's first lane at
/// each load (`gfx9::m0_hoist`); `notight` takes load sinking alone or program order before a window
/// that fits only by packing tuples first (`schedule_and_allocate`); `nowideadd` keeps the carry
/// adds of a pair and a zero-extended VGPR (`gfx9::wide_add`).
pub(crate) fn debug_flag(name: &str) -> bool {
    std::env::var("ROCKE_DIRECT_DEBUG").is_ok_and(|v| v.split(',').any(|f| f.trim() == name))
}

/// A direct-only code-generation lever named in `ROCKE_DIRECT_LEVERS`
/// (comma-separated), default off: every lever changes what the compiler
/// emits for the same IR, and none is on unless named. The levers:
///
/// - `storewait`: a `tile.sync` barrier waits on vmcnt only for the vector
///   memory stores (and LDS DMA loads) still in flight, not for loads: the
///   count of VMEM ops issued after the youngest outstanding store
///   (`target::gfx9::waitcnt`). Loads write only the issuing wave's
///   registers, so no other wave can observe them across the barrier.
/// - `nopause`: a `tile.tagged_poll` retry runs without its pause (the
///   direct poll is a leaf no pass can hoist, so the pause keeps nothing in
///   the loop).
/// - `nofence`: `tile.sched_barrier` (mask 0) is no scheduling boundary.
/// - `dppmirror`: `tile.dpp_xor` masks 7, 8 and 15 as register DPP
///   (row_half_mirror, row_ror:8, row_mirror; `target::gfx9::isel_hooks`)
///   instead of `ds_swizzle_b32`, as the LLVM lowering.
/// - `dppcombine`: a `v_mov_b32_dpp` folds into the `v_add_u32` reading it
///   (`target::gfx9::dpp`), as LLVM's `GCNDPPCombine`.
/// - `vmemfirst`: the list scheduler issues vector memory loads first among
///   the ready instructions (`rir::post`).
/// - `loadorder`: `vmemfirst`, and of those loads the one read first issues
///   first (deeper in-order `vmcnt` waits; `rir::post`).
/// - `ldsquads`: four aligned dword LDS loads of one address merge into one
///   `ds_read_b128` on gfx950 too (as on gfx1151).
/// - `dppcombinef`: with `dppcombine`, the f32 add / mul / max and the u32
///   max fold their DPP move too (`target::gfx9::dpp::dpp_form`).
/// - `ldspairs`: two dword LDS loads (stores) of one base within 1 KiB merge
///   into `ds_read2_b32` (`ds_write2_b32`; `target::gfx9::lds_pairs`).
/// - `minmax`: a compare whose every select picks the larger (smaller) of its
///   operands becomes `v_max` / `v_min` (`target::gfx9::minmax`).
/// - `xorcmp`: a signed compare of two values xor'ed with the sign bit is an
///   unsigned compare of the values (`rir::opt`).
/// - `wgfence`: a workgroup-scope fence waits only for stores, LDS DMA and
///   LDS (release) or nothing (acquire), as LLVM without tgsplit
///   (`target::gfx9::isel_hooks`, `WaitRelease` in `target::gfx9::waitcnt`).
/// - `litreuse`: straight-line blocks reuse a literal's register (and an
///   SGPR's VGPR copy) as loop blocks do (`target::gfx9::legalize`).
/// - `bufoffany`: a buffer access's constant voffset part (0..4095) goes
///   to the offset field even when the rest's sign is unknown (`rir::opt`).
/// - `fmax3`: a `v_max_f32` (`v_min_f32`) whose operand is the only use of an earlier one in its block becomes one
///   `v_max3_f32` (`v_min3_f32`), as LLVM combines `fmaxnum` chains (`target::gfx9::minmax3`).
/// - `dsrebase`, `scalesep`, `loadorder`, `bitop3`, `selxor`, `subadd`: see
///   their passes (`rir::isel`, `target::gfx9::mfma`, `rir::post`,
///   `target::gfx9::bitop3`, `rir::opt`).
/// - `acqfence`: an acquire-only `memref.fence` waits and invalidates without
///   the release's `buffer_wbl2` (LLVM's gfx940 lowering; `rir::isel`).
/// - `wpecap`: a kernel's `waves_per_eu` maximum caps its occupancy through
///   the descriptor's VGPR granules, as COMGR's objects do (`rir::compile`).
/// - `loadfirst`: the list scheduler issues each vector memory load, and
///   the instructions its address waits on, as soon as they are ready, ahead
///   of instructions that could start sooner (`rir::post`): the loads keep
///   the most in flight.
/// - `cmpreassoc`: both sides of an i32 compare in a loop become (leaf sum) + constant before LICM, so a row of
///   compares against distinct constants (a causal mask) shares one base per iteration (`rir::reassoc`).
/// - `iglp`: `tile.iglp_opt` level 1 (LLVM's `MFMASmallGemmSingleWaveOpt`) orders the region it starts: each LDS read
///   issues next to an MFMA instead of in a burst ahead of them, the first `IGLP_LEAD` reads first (`target::gfx9::
///   sched_groups`). Off by default: it helps the unified 2D loop and slows the dense loop.
/// - `packtuple`: two f32 VALU instructions (`packfar`'s too) whose results are the two halves of one tuple pack
///   into one `v_pk_*` that writes the tuple (a `vec<f32x2>` operation; `target::gfx9::pack`).
/// - `rematv`: spilling also recomputes at their uses single-definition VGPR values computed from VGPRs defined once
///   outside every loop (a row of address offsets), when at least three share a source (`rir::spill`).
/// - `valcoal`: allocation also coalesces a copy of a dword defined once earlier in its block into the register of
///   its source while the source is still live, when the copy's dword is defined only there and dies in the block
///   (one tuple of two exps for a packed add: no `v_mov`; `rir::regalloc::coalesce`).
/// - `widewin`: a gfx950 kernel without MFMAs also tries scheduling windows of 128, 256 and 512 places, widest first, and
///   takes the widest whose schedule keeps the occupancy of load sinking alone: more loads in flight per wave (the
///   split-KV attention reduce kernels, whose launches are too small for other waves to hide the loads' latency).
/// - `smemsink`: the scalar compare-and-select pairs that read a scalar load's result move below the loads that follow
///   (`target::gfx9::smem_sink`): a block table's entries are then loaded together, not one memory round trip apart.
/// - `devfn`: every leading `inreg` parameter is preloaded, past the 14 user SGPRs (`opt::kernarg_preload`): the
///   build is disassembled into a device function (`dsv41_mono/direct_fn.py`), never launched.
/// - `litshare`: one register per literal and block before scheduling
///   (`target::gfx9::lits`; the debug flag `litshare` too).
///
/// A lever can also be scoped to a part of the kernel: an op's `dlevers`
/// string attribute (`"nofence,-loadorder"`: names to turn on, `-name` to
/// turn off) overrides the kernel's levers for that op, every op nested in
/// its regions that has no `dlevers` of its own, the ops the optimizer
/// rewrites it into, and the machine instructions selected for them
/// (`MInst::scope`, resolved by [`lever_at`]). `+` joins names too.
pub(crate) fn lever(name: &str) -> bool {
    if let Some(on) = SCOPE.with(|s| s.borrow().as_ref().and_then(|d| d.get(name))) {
        return on;
    }
    kernel_lever(name)
}

/// The kernel's lever `name` (`ROCKE_DIRECT_LEVERS`), whatever the scope.
pub(crate) fn kernel_lever(name: &str) -> bool {
    #[cfg(test)]
    if TEST_LEVERS.with(|l| l.borrow().iter().any(|f| f == name)) {
        return true;
    }
    std::env::var("ROCKE_DIRECT_LEVERS").is_ok_and(|v| v.split([',', '+']).any(|f| f.trim() == name))
}

/// Every lever name the compiler reads (`ROCKE_DIRECT_LEVERS` and `dlevers`
/// scopes), sorted; `lever_registry_tests` checks it against the sources.
/// Drivers reject any other name ([`unknown_levers`]): an unknown name would
/// otherwise be ignored silently and build the lever-off code.
pub const LEVERS: &[&str] = &[
    "acqfence", "addrfold", "bitop3", "bufoffany", "cmpreassoc", "devfn", "dmafree", "dmamanual", "dmamanualring",
    "dmamanualringw", "dppcombine", "dppcombinef", "dppcombinei", "dppmirror", "ds128", "dsb96",
    "dsfold", "dshoist", "dsrebase", "fmac", "fmax3", "fp6pass", "i16vec", "iglp", "ldsalias", "ldsduos", "ldsgroup", "ldspairs",
    "ldspairsfar", "ldsquads", "licm", "litreuse", "litshare", "loadfirst", "loadorder", "loopalign", "m0cse",
    "m0fill", "m0share", "masksall", "minmax", "minmax3", "nofence", "nopause", "novmfence", "packfar", "packtuple",
    "rematv", "scalesep", "selxor", "sgb", "smemfree", "smemsink", "soffshare", "soffsharek", "sreassoc", "storewait",
    "subadd", "u16zext", "valcoal", "vmemfirst", "vmlat100", "vmlat60", "wgfence", "widewin", "wpecap", "xorcmp",
];

/// The names of lever list `text` (`,` / `+` separated; `-name` turns a
/// lever off in a `dlevers` scope) that are no lever of [`LEVERS`].
pub fn unknown_levers(text: &str) -> Vec<String> {
    let d = LeverDelta::parse(text);
    d.on.into_iter().chain(d.off).filter(|n| !LEVERS.contains(&n.as_str())).collect()
}

/// One `dlevers` scope: the levers it turns on and off.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LeverDelta {
    pub on: Vec<String>,
    pub off: Vec<String>,
}

impl LeverDelta {
    pub fn parse(text: &str) -> Self {
        let mut d = Self::default();
        for name in text.split([',', '+', ' ']).map(str::trim).filter(|n| !n.is_empty()) {
            match name.strip_prefix('-') {
                Some(off) => d.off.push(off.to_string()),
                None => d.on.push(name.to_string()),
            }
        }
        d
    }

    /// `Some(on)` when this scope decides lever `name`.
    pub fn get(&self, name: &str) -> Option<bool> {
        if self.off.iter().any(|n| n == name) {
            Some(false)
        } else if self.on.iter().any(|n| n == name) {
            Some(true)
        } else {
            None
        }
    }
}

/// Lever `name` for a machine instruction of scope `scope` (an index into
/// `scopes`, 0: the kernel's levers).
pub(crate) fn lever_at(scopes: &[std::sync::Arc<LeverDelta>], scope: u16, name: &str) -> bool {
    match scope {
        0 => kernel_lever(name),
        s => scopes.get(s as usize).and_then(|d| d.get(name)).unwrap_or_else(|| kernel_lever(name)),
    }
}

/// Whether lever `name` is on anywhere: in the kernel's levers or in a scope.
pub(crate) fn lever_anywhere(scopes: &[std::sync::Arc<LeverDelta>], name: &str) -> bool {
    kernel_lever(name) || scopes.iter().any(|d| d.get(name) == Some(true))
}

/// Lever `name` for IR op `op`: its `dlevers` scope, else the kernel's.
pub(crate) fn op_lever(op: &ast::Op, name: &str) -> bool {
    op.str_attr("dlevers").and_then(|s| LeverDelta::parse(s).get(name)).unwrap_or_else(|| kernel_lever(name))
}

/// Whether some op of `kernel` turns lever `name` on in its scope.
pub(crate) fn scoped_anywhere(kernel: &ast::Kernel, name: &str) -> bool {
    let mut stack = vec![&kernel.body];
    while let Some(region) = stack.pop() {
        for op in &region.ops {
            if op.str_attr("dlevers").is_some_and(|s| LeverDelta::parse(s).get(name) == Some(true)) {
                return true;
            }
            stack.extend(op.regions.iter());
        }
    }
    false
}

/// Whether some op of `kernel` has a lever scope.
pub(crate) fn scoped_kernel(kernel: &ast::Kernel) -> bool {
    let mut stack = vec![&kernel.body];
    while let Some(region) = stack.pop() {
        for op in &region.ops {
            if op.attr("dlevers").is_some() {
                return true;
            }
            stack.extend(op.regions.iter());
        }
    }
    false
}

thread_local! {
    /// The scope of the op being optimized or selected on this thread.
    static SCOPE: std::cell::RefCell<Option<std::sync::Arc<LeverDelta>>> = const { std::cell::RefCell::new(None) };
}

/// Sets the scope [`lever`] reads on this thread; returns the previous one.
pub(crate) fn set_scope(scope: Option<std::sync::Arc<LeverDelta>>) -> Option<std::sync::Arc<LeverDelta>> {
    SCOPE.with(|s| std::mem::replace(&mut *s.borrow_mut(), scope))
}

#[cfg(test)]
thread_local! {
    static TEST_LEVERS: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Runs `f` with `names` as levers on this thread (tests: the environment is shared by every test thread).
#[cfg(test)]
pub(crate) fn with_levers<T>(names: &[&str], f: impl FnOnce() -> T) -> T {
    TEST_LEVERS.with(|l| *l.borrow_mut() = names.iter().map(|n| n.to_string()).collect());
    let out = f();
    TEST_LEVERS.with(|l| l.borrow_mut().clear());
    out
}

/// Measurement override: `ROCKE_DIRECT_FORCE_ATTRS=dead_lanes,m0_fill,peep_waits,peep_shifts,ds_rebase`
/// (any of `ast::Passes::NAMES`, and `m0_early`) turns those kernel attributes on in every kernel compiled,
/// whatever its IR says, so the passes can be measured before a builder sets them. A name that is no such
/// attribute is an error.
fn force_attrs(kernel: &mut ast::Kernel) -> Result<(), CompileError> {
    match std::env::var("ROCKE_DIRECT_FORCE_ATTRS") {
        Ok(list) => force_attr_list(kernel, &list),
        Err(_) => Ok(()),
    }
}

/// `force_attrs` with the comma-separated attribute names `list`.
fn force_attr_list(kernel: &mut ast::Kernel, list: &str) -> Result<(), CompileError> {
    for name in list.split(',').map(str::trim).filter(|name| !name.is_empty()) {
        if name == "m0_early" {
            kernel.m0_early = true;
        } else if !kernel.passes.set(name, true) {
            return Err(CompileError::new("ROCKE_DIRECT_UNSUPPORTED", format!("ROCKE_DIRECT_FORCE_ATTRS: no kernel attribute {name:?}")));
        }
    }
    Ok(())
}

#[cfg(test)]
mod attr_tests {
    use super::*;

    #[test]
    fn pass_attributes_parse_and_the_override_adds_to_them() {
        let text = |attrs: &str| {
            format!(
                "ckdsl.ir v1\nkernel @k {{\n  attrs {{ max_workgroup_size = i:64{attrs} }}\n  params {{\n    %Y : ptr<f32,global>\n  }}\n  \
                 region @entry {{\n    cf.return (  )\n  }}\n}}\n"
            )
        };
        let parsed = |attrs: &str| parse::parse(&text(attrs)).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(parsed("").passes, ast::Passes::default());
        let mut kernel = parsed(", m0_fill = b:true, ds_rebase = b:false");
        assert_eq!(kernel.passes, ast::Passes { m0_fill: true, ..Default::default() });
        force_attr_list(&mut kernel, " dead_lanes, peep_waits,,m0_early ").unwrap_or_else(|e| panic!("{e}"));
        let ast::Passes { dead_lanes, m0_fill, peep_waits, peep_shifts, ds_rebase, .. } = kernel.passes;
        assert_eq!((dead_lanes, m0_fill, peep_waits, peep_shifts, ds_rebase, kernel.m0_early), (true, true, true, false, false, true));
        assert_eq!(kernel.passes, ast::Passes { dead_lanes: true, m0_fill: true, peep_waits: true, ..Default::default() });
        // Only pass attributes are forced; a misspelt name is an error, as an unknown attribute is.
        for bad in ["dead_lane", "lds_dma_explicit"] {
            assert!(force_attr_list(&mut kernel, bad).is_err(), "{bad}");
        }
        assert!(parse::parse(&text(", dead_lane = b:true")).is_err());
        for name in ast::Passes::NAMES {
            let mut one = ast::Passes::default();
            assert!(one.set(name, true) && one != ast::Passes::default(), "{name}");
            assert_eq!(parsed(&format!(", {name} = b:true")).passes, one);
        }
    }
}

#[cfg(test)]
mod preload_tests {
    use super::*;
    use crate::rir::mir::{Opc, Opnd, Phys};

    /// `pointers` pointer parameters and an i32 `%n`: each lane stores,
    /// through the last pointer at its global index, `%n`'s bits plus what
    /// the others hold there.
    fn kernel(pointers: usize, attrs: &str) -> String {
        let mut t = format!("ckdsl.ir v1\nkernel @pre {{\n  attrs {{ max_workgroup_size = i:64{attrs} }}\n  params {{\n");
        for p in 0..pointers {
            t += &format!("    %P{p} : ptr<f32,global>\n");
        }
        t += "    %n : i32\n  }\n  region @entry {\n    %tid : i32 = gpu.thread_id (  ) { axis = s:\"x\" }\n";
        t += "    %bid : i32 = gpu.block_id (  ) { axis = s:\"x\" }\n    %c64 : i32 = arith.constant (  ) { ity = s:\"i32\", value = i:64 }\n";
        t += "    %row : i32 = arith.mul ( %bid, %c64 )\n    %i : i32 = arith.add ( %row, %tid )\n";
        t += "    %nf : f32 = arith.bitcast ( %n ) { target = s:\"f32\" }\n";
        let mut sum = "%nf".to_string();
        for p in 0..pointers - 1 {
            t += &format!("    %x{p} : f32 = memref.global_load_typed ( %P{p}, %i ) {{ align = i:4, elem_type = s:\"f32\" }}\n");
            t += &format!("    %s{p} : f32 = arith.fadd ( {sum}, %x{p} )\n");
            sum = format!("%s{p}");
        }
        t + &format!(
            "    memref.global_store_typed ( %P{}, %i, {sum} ) {{ align = i:4, elem_type = s:\"f32\" }}\n    cf.return (  )\n  }}\n}}\n",
            pointers - 1
        )
    }

    fn compiled(text: &str) -> CompiledKernel {
        compile_any_target(text, Target::Gfx950).unwrap_or_else(|e| panic!("{e}\n{text}"))
    }

    /// The kernel descriptor in a code object: the 64 bytes with the
    /// kernel's kernarg size, reserved bytes 12-15 zero and gfx950's kernel
    /// code properties.
    fn descriptor(hsaco: &[u8], kernarg_size: u32) -> [u8; 64] {
        let at = (0..hsaco.len() - 64)
            .step_by(4)
            .find(|&i| hsaco[i + 8..i + 12] == kernarg_size.to_le_bytes() && hsaco[i + 12..i + 16] == [0; 4] && hsaco[i + 56..i + 58] == [8, 0])
            .expect("a kernel descriptor");
        hsaco[at..at + 64].try_into().unwrap()
    }

    fn smem_loads(f: &mir::MFunc) -> Vec<i64> {
        let loads = |op: Opc| matches!(op, Opc::SLoadB32 | Opc::SLoadB64 | Opc::SLoadB128 | Opc::SLoadB256 | Opc::SLoadB512);
        f.blocks.iter().flat_map(|b| &b.insts).filter(|i| loads(i.op)).map(|i| i.imm).collect()
    }

    /// `text` with every parameter `inreg`.
    fn inreg(text: &str) -> String {
        let param = |l: &str| l.starts_with("    %") && l.contains(" : ") && !l.contains(" = ");
        text.lines().map(|l| if param(l) { format!("{l} {{ inreg = b:true }}\n") } else { format!("{l}\n") }).collect()
    }

    #[test]
    fn the_attribute_preloads_as_every_parameter_inreg_would() {
        // Five pointers and an i32: 44 bytes, 11 dwords preloaded into s2..s12.
        let (on, off) = (compiled(&kernel(5, ", kernarg_preload = b:true")), compiled(&kernel(5, "")));
        assert_eq!(on.hsaco, compiled(&inreg(&kernel(5, ""))).hsaco);
        // The kernel proper loads no argument, and reads the workgroup id
        // after the preloaded SGPRs (s13, against s2 without them).
        assert!(smem_loads(&on.func).is_empty(), "{}", on.listing());
        assert!(!smem_loads(&off.func).is_empty());
        let reads = |f: &mir::MFunc, s: u16| f.blocks.iter().flat_map(|b| &b.insts).any(|i| i.uses.contains(&Opnd::P(Phys::S(s), 1)));
        assert!(reads(&on.func, 13) && reads(&off.func, 2), "{}", on.listing());
        // USER_SGPR_COUNT 13 against 2, the rest of RSRC2 alike; the preload
        // length 11 from offset 0 against none; the 256-byte entry first.
        let (d_on, d_off) = (descriptor(&on.hsaco, 44), descriptor(&off.hsaco, 44));
        let rsrc2 = |d: &[u8; 64]| u32::from_le_bytes(d[52..56].try_into().unwrap());
        assert_eq!((rsrc2(&d_on) >> 1 & 0x1f, rsrc2(&d_off) >> 1 & 0x1f), (13, 2));
        assert_eq!(rsrc2(&d_on) & !(0x1f << 1), rsrc2(&d_off) & !(0x1f << 1));
        assert_eq!((u16::from_le_bytes([d_on[58], d_on[59]]), u16::from_le_bytes([d_off[58], d_off[59]])), (11, 0));
        let body = crate::target::gfx9::asm::assemble(&on.func).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(on.stats.code_bytes, 256 + body.len());
    }

    #[test]
    fn arguments_past_the_user_sgprs_still_load_and_off_is_unchanged() {
        // Eight pointers and an i32: 68 bytes; the first seven pointers fill
        // the 14 dwords, the last pointer and %n still load.
        let on = compiled(&kernel(8, ", kernarg_preload = b:true"));
        let body = smem_loads(&on.func);
        assert!(!body.is_empty() && body.iter().all(|&at| at >= 56), "{body:?}");
        assert_eq!(u16::from_le_bytes(descriptor(&on.hsaco, 68)[58..60].try_into().unwrap()), 14);
        // The attribute off is the code without it, byte for byte.
        assert_eq!(compiled(&kernel(8, ", kernarg_preload = b:false")).hsaco, compiled(&kernel(8, "")).hsaco);
        // gfx1151 has no kernarg preload.
        let err = compile_any_target(&kernel(2, ", kernarg_preload = b:true"), Target::Gfx1151).err().expect("refused");
        assert!(err.to_string().contains("kernarg preload"), "{err}");
    }
}

#[cfg(test)]
mod thread_tests {
    use super::*;

    /// `values` loads all live at once (each a short chain of products,
    /// summed in reverse): far past the registers, so it spills, and large
    /// enough for the spilling to run on several threads.
    fn spilling_kernel(values: usize) -> String {
        let mut t = String::from(
            "ckdsl.ir v1\nkernel @spills {\n  attrs { max_workgroup_size = i:64 }\n  params {\n    %X : ptr<f32,global>\n    \
             %Y : ptr<f32,global>\n  }\n  region @entry {\n    %tid : i32 = gpu.thread_id (  ) { axis = s:\"x\" }\n",
        );
        for i in 0..values {
            t += &format!("    %c{i} : i32 = arith.constant (  ) {{ ity = s:\"i32\", value = i:{} }}\n", 64 * i);
            t += &format!("    %p{i} : i32 = arith.add ( %tid, %c{i} )\n");
            t += &format!("    %v{i} : f32 = memref.global_load_typed ( %X, %p{i} ) {{ align = i:4, elem_type = s:\"f32\" }}\n");
            t += &format!("    %a{i} : f32 = arith.fmul ( %v{i}, %v{i} )\n    %b{i} : f32 = arith.fmul ( %a{i}, %v{i} )\n");
            t += &format!("    %e{i} : f32 = arith.fmul ( %b{i}, %v{i} )\n");
        }
        let mut sum = format!("%e{}", values - 1);
        for i in (0..values - 1).rev() {
            t += &format!("    %s{i} : f32 = arith.fadd ( {sum}, %e{i} )\n");
            sum = format!("%s{i}");
        }
        t + &format!(
            "    memref.global_store_typed ( %Y, %tid, {sum} ) {{ align = i:4, elem_type = s:\"f32\" }}\n    cf.return (  )\n  }}\n}}\n"
        )
    }

    #[test]
    fn one_thread_and_four_give_the_same_bytes() {
        let text = spilling_kernel(700);
        let one = compile_parsed_by_on(&text, &parse::parse, 1, Target::Gfx1151).unwrap_or_else(|e| panic!("{e}"));
        assert!(spilled(&one.stats) > 0, "spills");
        assert!(one.stats.instructions >= regalloc::PARALLEL_MIN_INSTS, "{} instructions", one.stats.instructions);
        let four = compile_parsed_by_on(&text, &parse::parse, 4, Target::Gfx1151).unwrap_or_else(|e| panic!("{e}"));
        assert!(one.hsaco == four.hsaco, "the thread count changed the code object");
    }

    /// `spilling_kernel` with `noalias` arguments and a store ahead of the
    /// loads, which the facts let the loads pass.
    fn spilling_kernel_with_facts(values: usize) -> String {
        spilling_kernel(values)
            .replace("%X : ptr<f32,global>", "%X : ptr<f32,global> { align = i:4, noalias = b:true, readonly = b:true }")
            .replace(
                "%Y : ptr<f32,global>\n",
                "%Y : ptr<f32,global> { align = i:4, noalias = b:true }\n    %Z : ptr<i32,global> { align = i:4, noalias = b:true }\n",
            )
            .replacen("    %c0 :", "    memref.global_store_typed ( %Z, %tid, %tid ) { align = i:4, elem_type = s:\"i32\" }\n    %c0 :", 1)
    }

    #[test]
    fn a_resumed_spill_gives_the_code_of_the_spilling_compile() {
        for (text, facts) in [(spilling_kernel(300), false), (spilling_kernel_with_facts(300), true)] {
            let auto = Some(unroll::Auto::DEFAULT);
            let Err(Failure::Unfit(resume)) = compile_with(&text, false, false, &parse::parse, auto, &mut 0, 0, Target::Gfx1151, None) else {
                panic!("fits without spilling");
            };
            assert_eq!(alias::relaxes(&resume.selected.sel.func), facts);
            let resumed = resume.spill(0, 0).unwrap_or_else(|e| panic!("{e}"));
            let full = compile_with(&text, false, true, &parse::parse, auto, &mut 0, 0, Target::Gfx1151, None)
                .map_err(Failure::into_error)
                .unwrap_or_else(|e| panic!("{e}"));
            assert!(spilled(&full.stats) > 0, "spills");
            assert!(resumed.hsaco == full.hsaco, "the resumed spill changed the code object");
            let compiled = compile(&text).unwrap_or_else(|e| panic!("{e}"));
            assert!(compiled.hsaco == full.hsaco, "compile does not resume the spilling compile");
        }
    }

    #[test]
    fn an_attempt_given_the_earlier_outcome_spills_the_same() {
        for text in [spilling_kernel(300), spilling_kernel_with_facts(300)] {
            let auto = Some(unroll::Auto::DEFAULT);
            let attempt = |earlier| compile_with(&text, false, false, &parse::parse, auto, &mut 0, 0, Target::Gfx1151, earlier);
            let Err(Failure::Unfit(first)) = compile_with(&text, true, false, &parse::parse, auto, &mut 0, 0, Target::Gfx1151, None) else {
                panic!("fits without spilling");
            };
            let Err(Failure::Unfit(given)) = attempt(Some(first)) else { panic!("fits without spilling") };
            let Err(Failure::Unfit(alone)) = attempt(None) else { panic!("fits without spilling") };
            assert_eq!(given.error.message, alone.error.message);
            assert_eq!(given.candidates.len(), alone.candidates.len());
            for ((wa, fa, pa), (wb, fb, pb)) in given.candidates.iter().zip(&alone.candidates) {
                assert!(wa == wb && pa == pb && same_function(fa, fb), "a candidate differs");
            }
            let (given, alone) = (given.spill(0, 0).expect("spills"), alone.spill(0, 0).expect("spills"));
            assert!(given.hsaco == alone.hsaco, "the earlier outcome changed the code object");
        }
    }
}

/// The schedules spilling chooses among: each scheduling window, load
/// sinking alone (0) and program order (1), with their pressures.
type Candidates = Vec<(usize, mir::MFunc, regalloc::Pressure)>;

/// Why `schedule_and_allocate` gives no allocation.
enum Unallocated {
    Error(CompileError),
    /// Nothing fits without spilling, which was not asked for: the error,
    /// and the candidates spilling would choose among from here on.
    Unfit(CompileError, Candidates),
}

impl From<CompileError> for Unallocated {
    fn from(error: CompileError) -> Self {
        Unallocated::Error(error)
    }
}

/// Schedules `func` and assigns its registers. The pressure of load
/// sinking alone sets the occupancy to keep; the widest scheduling window
/// whose pressure keeps it is allocated within the VGPR budget of that
/// occupancy, and taken if the assignment keeps the occupancy too. When
/// fragmentation costs a wave, the occupancy to keep falls to what load
/// sinking alone actually assigns, as the choice by trial allocation had
/// it. When load sinking alone does not fit, program order does if it can.
/// With `spill`, a function that does not fit the hardware spills, in the
/// schedule whose assignment needs the fewest registers, on up to `threads`
/// threads (0: as the machine allows). Returns the allocation and the window
/// (0 for load sinking alone, 1 for program order). `sunk` is `func` after
/// load sinking (`post::sink_load_uses` with a budget of 32), and `known`
/// its schedules.
fn schedule_and_allocate(
    func: &mut mir::MFunc,
    sunk: &mir::MFunc,
    known: &Schedules,
    lds_size: u32,
    wg: u32,
    spill: bool,
    threads: usize,
) -> Result<(regalloc::Allocation, usize), Unallocated> {
    let t = func.target.info();
    let waves = |vgprs: u32| t.occupancy(vgprs, lds_size, wg);
    let hw = regalloc::Limits::for_func(func);
    let base_pressure = known.pressure();
    if debug_flag("trace") {
        eprintln!("trace: entry sunk v{} s{} hw v{}", base_pressure.vgprs, base_pressure.sgprs, hw.vgprs);
        pressure_trace::trace_peak(sunk, "sunk");
        for w in [64, 32, 16] {
            let (orders, p) = known.schedule(w);
            eprintln!("trace: entry window {w} v{} s{}", p.vgprs, p.sgprs);
            pressure_trace::trace_peak(&post::reordered(sunk, &orders), &format!("w{w}"));
        }
    }
    let fits_hw = |p: &regalloc::Pressure| p.vgprs <= hw.vgprs && p.sgprs <= hw.sgprs;
    let mut target = waves(base_pressure.vgprs.min(hw.vgprs));
    if debug_flag("tracepressure") {
        eprintln!("pressure: sunk {} vgpr {} sgpr; hw {} vgpr; target waves {}", base_pressure.vgprs, base_pressure.sgprs, hw.vgprs, target);
        regalloc::trace_pressure(sunk, "sunk");
        for w in [64usize, 32, 16] {
            let (_, p) = known.schedule(w);
            eprintln!("pressure: window {w}: {} vgpr {} sgpr", p.vgprs, p.sgprs);
        }
    }
    let budget = |target: u32| regalloc::Limits { vgprs: t.vgpr_budget(target, lds_size, wg).min(hw.vgprs), sgprs: hw.sgprs };
    let windows: &[usize] = if debug_flag("nosched") {
        &[]
    } else if func.target == Target::Gfx950 && kernel_lever("widewin") && !crate::target::gfx9::unrolled::has_mfma(func) {
        &[512, 256, 128, 64, 32, 16]
    } else {
        &[64, 32, 16]
    };
    let mut base: Option<(mir::MFunc, regalloc::Allocation)> = None;
    // Each window's schedule and pressure; `None` until a later step needs
    // them if the window could not be tried (`schedule_capped`).
    let mut scheduled: Vec<(usize, Option<(Vec<Vec<u32>>, regalloc::Pressure)>)> = Vec::with_capacity(windows.len());
    let mut allocated: Vec<Option<(mir::MFunc, regalloc::Allocation)>> = Vec::with_capacity(windows.len());
    let base_alloc = |target: u32| -> Option<(mir::MFunc, regalloc::Allocation)> {
        let mut b = sunk.clone();
        let a = known.allocate(&mut b, budget(target)).ok()?;
        Some((b, a))
    };
    // Past these, a pressure fails the test below at `target`: past the
    // hardware, or past the most VGPRs up to it that keep `target` waves.
    let cap = regalloc::Limits { vgprs: (0..=hw.vgprs).rev().find(|&v| waves(v) >= target).unwrap_or(0), sgprs: hw.sgprs };
    let mut lowered = false;
    // gfx950: the widest window that fits only by packing tuples first, kept
    // for when load sinking alone or program order is all that remains.
    let mut tight: Option<(mir::MFunc, regalloc::Allocation, usize)> = None;
    let keeps_tight = func.target == Target::Gfx950 && !debug_flag("notight");
    let mut keep_tight = |a: Option<regalloc::Allocation>, g: &mir::MFunc, p: regalloc::Pressure, window: usize, target: u32| match a {
        Some(a) if a.tight && keeps_tight => {
            if tight.is_none() && waves(a.num_vgprs) >= target {
                tight = Some((g.clone(), regalloc::Allocation { pressure: p, ..a }, window));
            }
            None
        }
        a => a.filter(|a| !a.tight),
    };
    for &window in windows {
        let mut schedule = if lowered { None } else { known.schedule_capped(window, cap) };
        // gfx950: a window past the cap, or whose assignment does not fit, may
        // fit once its SGPR results sink to their readers (`gfx9::relief`).
        let mut relief = !lowered && func.target == Target::Gfx950 && !debug_flag("norelief");
        if schedule.is_none() && relief {
            schedule = known.schedule_relieved(sunk, window, cap);
            relief = false;
        }
        let mut tried = None;
        loop {
            if let Some((orders, p)) = schedule.as_ref().filter(|(_, p)| fits_hw(p) && waves(p.vgprs) >= target) {
                let (orders, p) = (orders, *p);
                let mut g = post::reordered(sunk, orders);
                // A window whose first fit overflows the hardware stays out even
                // when packing tuples first squeezes it in: measured slower than
                // the narrower window at the same occupancy (v2 d256 prefill).
                if let Some(a) = keep_tight(known.allocate(&mut g, budget(target)).ok(), &g, p, window, target) {
                    if waves(a.num_vgprs) >= target {
                        *func = g;
                        return Ok((regalloc::Allocation { pressure: p, ..a }, window));
                    }
                    // Fragmentation cost a wave: if load sinking alone loses it
                    // too, the occupancy to keep is what that reaches.
                    if base.is_none() && fits_hw(&base_pressure) {
                        base = base_alloc(target);
                    }
                    if let Some((_, ba)) = &base {
                        if waves(ba.num_vgprs) < target {
                            target = waves(ba.num_vgprs);
                            lowered = true;
                        }
                    }
                    tried = Some((g, a));
                }
            }
            if tried.is_some() || !relief {
                break;
            }
            relief = false;
            match known.schedule_relieved(sunk, window, cap) {
                Some(relieved) => schedule = Some(relieved),
                None => break,
            }
        }
        scheduled.push((window, schedule));
        allocated.push(tried);
    }
    if base.is_none() && fits_hw(&base_pressure) {
        base = base_alloc(target);
        if let Some((_, ba)) = &base {
            if waves(ba.num_vgprs) < target {
                target = waves(ba.num_vgprs);
                lowered = true;
            }
        }
    }
    if lowered {
        for ((window, schedule), tried) in scheduled.iter_mut().zip(allocated) {
            let (orders, p) = schedule.get_or_insert_with(|| known.schedule(*window));
            if !fits_hw(p) || waves(p.vgprs) < target {
                continue;
            }
            let attempt = tried.or_else(|| {
                let mut g = post::reordered(sunk, orders);
                known.allocate(&mut g, budget(target)).ok().filter(|a| !a.tight).map(|a| (g, a))
            });
            if let Some((g, a)) = attempt {
                if waves(a.num_vgprs) >= target {
                    *func = g;
                    return Ok((regalloc::Allocation { pressure: *p, ..a }, *window));
                }
            }
        }
    }
    // gfx950: a window that fits only by packing tuples first, rather than
    // load sinking alone or program order, which leave each lane mask just
    // before its select and, in program order, each load just before its
    // first use (the band-mask attention backward kernels past 102 SGPRs).
    if let Some((g, a, window)) = tight.take_if(|(_, a, _)| waves(a.num_vgprs) >= target) {
        *func = g;
        return Ok((a, window));
    }
    if let Some((b, ba)) = base.take_if(|(_, ba)| !ba.tight) {
        *func = b;
        return Ok((regalloc::Allocation { pressure: base_pressure, ..ba }, 0));
    }
    // Load sinking alone does not fit, or only by packing tuples first: as
    // before pressure was known, program order (no sinking) gets a try.
    let program = func.clone();
    let program_pressure = known.live.pressure(&program, None);
    if fits_hw(&program_pressure) {
        let mut g = program.clone();
        if let Ok(a) = known.allocate(&mut g, budget(waves(program_pressure.vgprs))) {
            if base.as_ref().is_none_or(|(_, ba)| waves(a.num_vgprs) >= waves(ba.num_vgprs)) {
                *func = g;
                return Ok((regalloc::Allocation { pressure: program_pressure, ..a }, 1));
            }
        }
    }
    if let Some((b, ba)) = base {
        *func = b;
        return Ok((regalloc::Allocation { pressure: base_pressure, ..ba }, 0));
    }
    let scheduled = scheduled.into_iter().map(|(window, schedule)| {
        let (orders, p) = schedule.unwrap_or_else(|| known.schedule(window));
        let g = post::reordered(sunk, &orders);
        if debug_flag("trace") {
            eprintln!("trace: window {window} pressure v{} s{}", p.vgprs, p.sgprs);
            pressure_trace::trace_peak(&g, &format!("w{window}"));
        }
        (window, g, p)
    });
    if debug_flag("trace") {
        pressure_trace::trace_peak(sunk, "sunk");
        pressure_trace::trace_peak(&program, "program");
        eprintln!("trace: sunk v{} s{} program v{} s{} hw v{}", base_pressure.vgprs, base_pressure.sgprs, program_pressure.vgprs, program_pressure.sgprs, hw.vgprs);
    }
    let candidates: Candidates = scheduled.chain([(0, sunk.clone(), base_pressure), (1, program, program_pressure)]).collect();
    let error = CompileError::new(
        "ROCKE_DIRECT_REGISTERS",
        format!(
            "out of registers: {} VGPR and {} SGPR dwords live at once (spilling not tried)",
            base_pressure.vgprs, base_pressure.sgprs
        ),
    );
    if !spill {
        return Err(Unallocated::Unfit(error, candidates));
    }
    Ok(spill_best(func, candidates, lds_size, wg, threads)?)
}

/// The rest of `schedule_and_allocate` with `spill` once nothing fits
/// without spilling: spills in the candidate whose assignment needs the
/// fewest registers past the hardware, as fragmentation varies by schedule
/// more than pressure does.
fn spill_best(
    func: &mut mir::MFunc,
    candidates: Candidates,
    lds_size: u32,
    wg: u32,
    threads: usize,
) -> Result<(regalloc::Allocation, usize), CompileError> {
    let t = candidates[0].1.target.info();
    let hw = regalloc::Limits::for_func(&candidates[0].1);
    let over = |p: &regalloc::Pressure| p.vgprs.saturating_sub(hw.vgprs) + p.sgprs.saturating_sub(hw.sgprs);
    // Banked AGPRs count in the unified registers, which must leave one workgroup room on a CU.
    let room = crate::target::gfx9::rules::workgroup_registers(t, wg);
    let agprs = candidates[0].1.agpr_limit != Some(0);
    for (window, f, _) in candidates.iter().filter(|_| agprs) {
        if let Some((g, a)) = crate::target::gfx9::agpr::allocate_banked(f, hw).filter(|(_, a)| a.unified_vgprs() <= room) {
            if debug_flag("showwindow") {
                eprintln!("rocke: banked AGPR allocation, scheduling window {} ({} unified VGPRs)", window, a.unified_vgprs());
            }
            *func = g;
            return Ok((a, *window));
        }
    }
    let large = candidates[0].1.blocks.iter().map(|b| b.insts.len()).sum::<usize>() >= regalloc::PARALLEL_MIN_INSTS;
    let threads = match threads {
        _ if !large => 1,
        0 => compile_threads(),
        n => n.min(4),
    };
    let needs = par_map(&candidates, threads, |(_, f, _)| {
        regalloc::assignment_need(f).unwrap_or(regalloc::Pressure { vgprs: u32::MAX / 4, sgprs: u32::MAX / 4 })
    });
    // gfx950: each candidate with its accumulator webs in AGPRs, moves in loops and all, where that fits (`gfx9::agpr_spill`).
    let mut banked = crate::target::gfx9::agpr_spill::banked_fits(&candidates, hw, room);
    // gfx950: the schedules a latency-bound spill without MFMAs is weighed against (`gfx9::latency`).
    let wider = crate::target::gfx9::latency::spill_candidates(&candidates, &needs, hw);
    let ((window, mut f, _), _) = candidates
        .into_iter()
        .zip(needs)
        .min_by_key(|((w, _, p), need)| (over(need), over(p), *w != 0))
        .expect("load sinking alone is a candidate");
    let cfg = regalloc::SpillConfig {
        lds_size,
        wg_size: wg.max(1),
        lds_slots: t.lds_spill_slots(lds_size, wg, hw.vgprs),
        agpr_slots: match f.target {
            Target::Gfx950 if !agprs => 0,
            Target::Gfx950 => crate::target::gfx9::spill::agpr_slots(t, hw.vgprs, lds_size, wg).min(agpr_cap()),
            Target::Gfx1151 => 0,
        },
        scratch_sgpr: None,
    };
    // gfx950: also the accumulator webs in AGPRs beside the spilled values; the cheapest wins (`gfx9::agpr_spill`).
    let spilled = crate::target::gfx9::agpr_spill::banked_spill(&f, cfg, room, |g, cfg| regalloc::allocate_spilling_on(g, hw, cfg, threads));
    banked.extend(spilled.into_iter().map(|(g, b)| (window, g, b)));
    let a = spill_with_wide_agprs(&mut f, hw, cfg, (agprs, room), (lds_size, wg), threads)?;
    if let Some((w, g, b)) = crate::target::gfx9::agpr_spill::cheapest(banked, (&f, &a), lds_size, wg) {
        *func = g;
        return Ok((b, w));
    }
    // gfx950: a wider window at the same waves, SGPRs in VGPR lanes, where that costs less (`gfx9::latency`).
    let spill = |g: &mut mir::MFunc, cfg| regalloc::allocate_spilling_on(g, hw, cfg, threads);
    if let Some((w, g, b)) = crate::target::gfx9::latency::spilled_faster(wider, (&f, &a, window), cfg, lds_size, wg, spill) {
        *func = g;
        return Ok((b, w));
    }
    *func = f;
    Ok((a, window))
}

/// `allocate_spilling_on` with `cfg`. When that overflows the scratch offset
/// range, the function is spilled again (gfx950):
/// 1. with every AGPR that `room` unified registers leave beside the VGPRs
///    (and the LDS slots the lower occupancy frees), taking the waves those
///    cost, as LLVM does for a kernel whose state needs the whole register
///    file (`(agprs, room)`: AGPRs enabled, the unified registers a workgroup
///    may use);
/// 2. with an SGPR below the last pair as the base of the scratch accesses past 4 KiB.
fn spill_with_wide_agprs(
    f: &mut mir::MFunc,
    hw: regalloc::Limits,
    cfg: regalloc::SpillConfig,
    (agprs, room): (bool, u32),
    (lds_size, wg): (u32, u32),
    threads: usize,
) -> Result<regalloc::Allocation, CompileError> {
    if f.target != Target::Gfx950 || debug_flag("nowideagpr") {
        return regalloc::allocate_spilling_on(f, hw, cfg, threads);
    }
    let backup = f.clone();
    let first = regalloc::allocate_spilling_on(f, hw, cfg, threads);
    if !first.as_ref().err().is_some_and(is_scratch_overflow) {
        return first;
    }
    let t = f.target.info();
    let wide = if agprs { room.saturating_sub(hw.vgprs.next_multiple_of(4)).min(256).min(agpr_cap()) } else { 0 };
    let mut cfg = cfg;
    if wide > cfg.agpr_slots {
        let unified = hw.vgprs.next_multiple_of(4) + wide;
        cfg = regalloc::SpillConfig { agpr_slots: wide, lds_slots: cfg.lds_slots.max(t.lds_spill_slots(lds_size, wg, unified)), ..cfg };
        *f = backup.clone();
        match regalloc::allocate_spilling_on(f, hw, cfg, threads) {
            Err(e) if is_scratch_overflow(&e) => {}
            r => return r,
        }
    }
    // The two SGPRs above it stay free for a relaxed branch (`assemble_relaxed`).
    let base = hw.sgprs - 3;
    *f = backup;
    regalloc::allocate_spilling_on(f, regalloc::Limits { sgprs: base, ..hw }, regalloc::SpillConfig { scratch_sgpr: Some(base as u16), ..cfg }, threads)
}

fn is_scratch_overflow(e: &CompileError) -> bool {
    e.kind == "ROCKE_DIRECT_REGISTERS" && e.message.contains("scratch offset range")
}

/// Threads one compile may run at once: `ROCKE_DIRECT_THREADS` if set, else
/// the machine's parallelism; at most four.
fn compile_threads() -> usize {
    std::env::var_os("ROCKE_DIRECT_THREADS")
        .and_then(|v| v.to_str().and_then(|v| v.trim().parse::<usize>().ok()))
        .filter(|&n| n > 0)
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()))
        .min(4)
}

/// `items.iter().map(f).collect()`, on up to `threads` scoped threads (the
/// calling one included). Each result depends only on its item, so the
/// thread count changes nothing but the time; a panic re-raises here.
fn par_map<T: Sync, R: Send>(items: &[T], threads: usize, f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let threads = threads.min(items.len());
    if threads <= 1 {
        return items.iter().map(f).collect();
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let work = || {
        let mut done = Vec::new();
        loop {
            let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if i >= items.len() {
                return done;
            }
            done.push((i, f(&items[i])));
        }
    };
    let mut slots: Vec<Option<R>> = items.iter().map(|_| None).collect();
    std::thread::scope(|s| {
        let helpers: Vec<_> = (1..threads).map(|_| s.spawn(work)).collect();
        let mut finished = vec![work()];
        for helper in helpers {
            finished.push(helper.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic)));
        }
        for (i, r) in finished.into_iter().flatten() {
            slots[i] = Some(r);
        }
    });
    slots.into_iter().map(|r| r.expect("every item is mapped")).collect()
}

/// The scheduling window of `widen_schedule`: in practice unbounded.
const WIDE_WINDOW: usize = 512;

/// Replaces the schedule `schedule_and_allocate` chose from `sunk` (the
/// function after load sinking) by one with `WIDE_WINDOW`, at the same
/// occupancy or one wave less, when `post::schedule_cost` gives the wide one
/// at least a twentieth less time. Only a schedule whose exposed latency
/// exceeds that twentieth is tried.
fn widen_schedule(
    sunk: &mir::MFunc,
    known: &Schedules,
    func: &mut mir::MFunc,
    (alloc, window): (regalloc::Allocation, usize),
    lds_size: u32,
    wg: u32,
) -> Result<(regalloc::Allocation, usize), CompileError> {
    let t = func.target.info();
    let waves = |vgprs: u32| t.occupancy(vgprs, lds_size, wg);
    let chosen = waves(alloc.num_vgprs);
    let cost = post::schedule_cost(func);
    let bar = cost.cycles(chosen) * 19 / 20;
    if debug_flag("nowiden") || window == 1 || bar <= cost.issue() {
        return Ok((alloc, window));
    }
    let hw = regalloc::Limits::for_func(func);
    let Some((orders, p)) = known.schedule_capped(WIDE_WINDOW, hw) else {
        return Ok((alloc, window));
    };
    let f = post::reordered(sunk, &orders);
    let wide = post::schedule_cost(&f);
    for target in [chosen, chosen.saturating_sub(1)].into_iter().filter(|&t| t >= 1 && waves(p.vgprs) >= t) {
        if wide.cycles(target) >= bar {
            continue;
        }
        let mut g = f.clone();
        let budget = regalloc::Limits { vgprs: t.vgpr_budget(target, lds_size, wg).min(hw.vgprs), sgprs: hw.sgprs };
        let Ok(a) = known.allocate(&mut g, budget) else {
            continue;
        };
        let reached = waves(a.num_vgprs);
        if a.tight || reached < target {
            continue;
        }
        if wide.cycles(reached) < bar {
            *func = g;
            return Ok((regalloc::Allocation { pressure: p, ..a }, WIDE_WINDOW));
        }
        if reached >= chosen {
            break;
        }
    }
    Ok((alloc, window))
}

/// The passes after allocation: pseudo expansion, wait counts, VOPD pairing,
/// the WMMA hazard, clauses, ALU delay hints, the VGPR release, FMAC
/// shrinking. Returns the VOPD pair counts.
fn finish(func: &mut mir::MFunc, num_vgprs: u32) -> Result<(u32, u64), CompileError> {
    if func.target == Target::Gfx950 {
        crate::target::gfx9::finish(func, num_vgprs)?;
        return Ok((0, 0));
    }
    // The block instructions a pass rebuilt, for the next pass to build in.
    let mut spare = Vec::new();
    post::expand_pseudos_with(func, &mut spare)?;
    post::insert_waitcnt_with(func, &mut spare);
    if !debug_flag("novopd") {
        vopd::form_pairs_with(func, &mut spare);
    }
    let pairs = vopd::count_pairs(func);
    post::fix_wmma_hazards(func);
    if !debug_flag("noclause") {
        post::form_clauses(func);
    }
    if !debug_flag("nodelay") {
        post::insert_delay_alu_with(func, &mut spare);
    }
    post::add_vgpr_release(func, num_vgprs);
    if !debug_flag("noshrink") {
        vopd::shrink_fmac(func);
    }
    Ok(pairs)
}

/// `schedule_and_allocate`, then `widen_schedule` unless it spilled.
fn schedule_and_widen(
    func: &mut mir::MFunc,
    lds_size: u32,
    wg: u32,
    spill: bool,
    threads: usize,
) -> Result<(regalloc::Allocation, usize), Unallocated> {
    let mut sunk = func.clone();
    post::sink_load_uses(&mut sunk, 32);
    let known = Schedules::new(&sunk)?;
    let chosen = schedule_and_allocate(func, &sunk, &known, lds_size, wg, spill, threads)?;
    if debug_flag("trace") {
        eprintln!("trace: chose window {} v{} spill {:?}", chosen.1, chosen.0.num_vgprs, chosen.0.spill.scratch_dwords);
    }
    if debug_flag("showwindow") {
        eprintln!("rocke: scheduling window {} ({} VGPRs, {} spilled dwords)", chosen.1, chosen.0.num_vgprs, chosen.0.spill.lds_dwords + chosen.0.spill.scratch_dwords);
    }
    if spill || chosen.0.spill.lds_dwords + chosen.0.spill.scratch_dwords > 0 {
        return Ok(chosen);
    }
    let widened = widen_schedule(&sunk, &known, func, chosen, lds_size, wg)?;
    if func.target != Target::Gfx950 {
        return Ok(widened);
    }
    let schedule = |window: usize, cap: regalloc::Limits| known.schedule_capped(window, cap).map(|(orders, p)| (post::reordered(&sunk, &orders), p));
    let hw = regalloc::Limits::for_func(func);
    let spilling = |f: &mut mir::MFunc, cfg| regalloc::allocate_spilling_on(f, hw, cfg, threads);
    let widened = crate::target::gfx9::latency::lower(func, widened, &schedule, spilling, lds_size, wg);
    let traded = crate::target::gfx9::trade::trade(func, widened, &schedule, |f, budget| known.allocate(f, budget), lds_size, wg);
    Ok(crate::target::gfx9::bank_wide::widen_banked(func, traded, schedule, lds_size, wg))
}

/// What every schedule `schedule_and_widen` tries of one function after load
/// sinking shares: the liveness facts (`regalloc::Liveness`) and the blocks'
/// dependence graphs.
struct Schedules {
    live: regalloc::Liveness,
    units: regalloc::UnitLists,
    dags: post::Dags,
}

impl Schedules {
    fn new(sunk: &mir::MFunc) -> Result<Schedules, CompileError> {
        let live = regalloc::Liveness::new(sunk)?;
        let units = live.unit_lists(sunk);
        Ok(Schedules { live, units, dags: post::Dags::new(sunk) })
    }

    /// The order of each block of the function these are of that
    /// `post::schedule_window` gives with `window`, and its pressure.
    fn schedule(&self, window: usize) -> (Vec<Vec<u32>>, regalloc::Pressure) {
        let orders = self.dags.orders(window);
        let p = self.live.pressure_listed(&self.units, Some(&orders));
        (orders, p)
    }

    /// `schedule(window)`, or `None` once its pressure is known to exceed
    /// `cap` in a class.
    fn schedule_capped(&self, window: usize, cap: regalloc::Limits) -> Option<(Vec<Vec<u32>>, regalloc::Pressure)> {
        self.live.pressure_capped(&self.units, cap, |b| self.dags.block_order(b, window))
    }

    /// `schedule_capped` with gfx950's SGPR relief of each block's order
    /// (`gfx9::relief::sink`); `sunk` is the function these are of.
    fn schedule_relieved(&self, sunk: &mir::MFunc, window: usize, cap: regalloc::Limits) -> Option<(Vec<Vec<u32>>, regalloc::Pressure)> {
        let order = |b: usize| crate::target::gfx9::relief::sink(sunk, b, self.dags.block_order(b, window), |i| self.dags.successors(b, i));
        self.live.pressure_capped(&self.units, cap, order)
    }

    /// `regalloc::pressure` of the function these are of.
    fn pressure(&self) -> regalloc::Pressure {
        self.live.pressure_listed(&self.units, None)
    }

    /// `regalloc::allocate_within` of `f`, a reordering of the function these are of.
    fn allocate(&self, f: &mut mir::MFunc, budget: regalloc::Limits) -> Result<regalloc::Allocation, CompileError> {
        regalloc::allocate_within_known(f, budget, &self.live)
    }
}

/// `schedule_and_widen` with the alias facts, when they relax an order, and
/// without them. The facts' schedule is taken when it spills less, or as
/// much and runs more waves, or as many and issues no more instructions
/// (after `finish`, weighted by 8 to the power of their loop depth) while
/// `post::schedule_cost` gives it at least a twentieth fewer cycles at that
/// occupancy, or no more there and at least a twentieth fewer for one wave
/// alone. Smaller modeled gains measured slower as often as faster
/// (depthwise convolutions; the bar is `widen_schedule`'s), and so did more
/// instructions with many waves resident (`fmha_appendkv` with rotary
/// embedding). The facts' schedule is not allocated when the one without
/// them spills (more loads in flight only cost registers there), nor unless,
/// before allocation, it gives one wave alone that twentieth in the widest
/// window up to the one taken without them whose pressure, plus the
/// registers that allocation lost to fragmentation without them, keeps that
/// occupancy (load sinking alone if none): more waves only hide more of the
/// latency it saves. What fits only with the facts fails as before.
fn schedule_with_facts(
    func: &mut mir::MFunc,
    lds_size: u32,
    wg: u32,
    spill: bool,
    threads: usize,
) -> Result<(regalloc::Allocation, usize), Unallocated> {
    if !alias::relaxes(func) {
        return schedule_and_widen(func, lds_size, wg, spill, threads);
    }
    let mut ordered = alias::without_facts(func);
    let strict = schedule_and_widen(&mut ordered, lds_size, wg, spill, threads)?;
    Ok(prefer_facts(func, ordered, strict, lds_size, wg, spill, threads))
}

/// The rest of `schedule_with_facts` once `ordered`, `func` without the
/// facts, has the allocation `strict`; `func` gets the schedule taken.
fn prefer_facts(
    func: &mut mir::MFunc,
    ordered: mir::MFunc,
    strict: (regalloc::Allocation, usize),
    lds_size: u32,
    wg: u32,
    spill: bool,
    threads: usize,
) -> (regalloc::Allocation, usize) {
    if strict.0.spill.lds_dwords + strict.0.spill.scratch_dwords > 0 {
        *func = ordered;
        return strict;
    }
    let faster = |a: u64, b: u64| a < b && a * 20 <= b * 19;
    let t = func.target.info();
    let waves = t.occupancy(strict.0.unified_vgprs().max(1), lds_size, wg);
    let fragmented = strict.0.num_vgprs.saturating_sub(strict.0.pressure.vgprs);
    let hw = regalloc::Limits::for_func(func);
    let mut sunk = func.clone();
    post::sink_load_uses(&mut sunk, 32);
    let mut probe = None;
    for window in [WIDE_WINDOW, 64, 32, 16].into_iter().filter(|&w| w <= strict.1) {
        let mut f = sunk.clone();
        post::schedule_window(&mut f, window);
        let Ok(p) = regalloc::pressure(&f) else { continue };
        if p.vgprs <= hw.vgprs && p.sgprs <= hw.sgprs && t.occupancy(p.vgprs + fragmented, lds_size, wg) >= waves {
            probe = Some(f);
            break;
        }
    }
    let probe = probe.unwrap_or(sunk);
    if !faster(post::schedule_cost(&probe).cycles(1), post::schedule_cost(&ordered).cycles(1)) {
        *func = ordered;
        return strict;
    }
    let Ok(relaxed) = schedule_and_widen(func, lds_size, wg, spill, threads) else {
        *func = ordered;
        return strict;
    };
    // (spilled dwords, waves per SIMD, cycles at those waves, cycles of one wave).
    let rank = |f: &mir::MFunc, a: &regalloc::Allocation| {
        let waves = t.occupancy(a.unified_vgprs().max(1), lds_size + a.spill.lds_bytes, wg);
        let cost = post::schedule_cost(f);
        (a.spill.lds_dwords + a.spill.scratch_dwords, waves, cost.cycles(waves), cost.cycles(1))
    };
    let (r, s) = (rank(func, &relaxed.0), rank(&ordered, &strict.0));
    let issued = |f: &mir::MFunc, a: &regalloc::Allocation| {
        let mut g = f.clone();
        finish(&mut g, a.num_vgprs).ok()?;
        Some(g.blocks.iter().map(|b| 8u64.pow(b.loop_depth.min(4)) * b.insts.len() as u64).sum::<u64>())
    };
    let fewer_issued = || matches!((issued(func, &relaxed.0), issued(&ordered, &strict.0)), (Some(a), Some(b)) if a <= b);
    let better = r.0 < s.0
        || r.0 == s.0
            && (r.1 > s.1 || r.1 == s.1 && (faster(r.2, s.2) || r.2 <= s.2 && faster(r.3, s.3)) && fewer_issued());
    if better {
        return relaxed;
    }
    *func = ordered;
    strict
}

#[derive(Debug, Default, Clone)]
pub struct CompileStats {
    pub instructions: usize,
    pub code_bytes: usize,
    pub vgprs: u32,
    pub sgprs: u32,
    pub lds_bytes: u32,
    pub kernarg_bytes: u32,
    pub phases: Vec<(&'static str, Duration)>,
    /// Most VGPR / SGPR dwords live at once in the allocated schedule.
    pub pressure_vgprs: u32,
    pub pressure_sgprs: u32,
    /// Scheduling window taken (0: load sinking alone; 1: program order).
    pub window: usize,
    /// Waves per SIMD the resources allow.
    pub waves: u32,
    /// VOPD dual-issue instructions, and those weighted by 8^loop depth.
    pub vopd_pairs: u32,
    pub vopd_weighted: u64,
    pub spill: regalloc::SpillStats,
    /// Loops unrolled beyond the IR's hints (`unroll::Auto`).
    pub unrolled: usize,
}

pub struct CompiledKernel {
    pub name: String,
    pub hsaco: Vec<u8>,
    pub stats: CompileStats,
    /// The target the code object is for.
    pub target: Target,
    func: mir::MFunc,
    /// Plain first-fit did not fit the hardware (see `compile`).
    tight: bool,
    /// When the IR's ops carry `@loc`s (and then the code object carries
    /// DWARF): the source map as JSON (`srcloc::SourceMap::json`), and as built.
    pub srcmap: Option<String>,
    pub source_map: Option<crate::srcloc::SourceMap>,
}

impl CompiledKernel {
    /// Text listing of the machine code with byte offsets and encodings.
    pub fn listing(&self) -> String {
        match self.target {
            Target::Gfx1151 => asm::listing(&self.func),
            Target::Gfx950 => crate::target::gfx9::asm::listing(&self.func),
        }
        .expect("the code assembled once")
    }
}

/// Compiles one rocKE IR kernel to a loadable gfx1151 code object.
pub fn compile(text: &str) -> Result<CompiledKernel, CompileError> {
    compile_parsed_by(text, &parse::parse, Target::Gfx1151)
}

/// Compiles one rocKE IR kernel to a loadable code object for `target`; a
/// target the compiler does not support is a `request` error.
pub fn compile_for(text: &str, target: Target) -> Result<CompiledKernel, CompileError> {
    compile_parsed_by(text, &parse::parse, target.require_supported()?)
}

/// `compile_for` without the support check, for a target the back end
/// knows but does not support yet (gfx950): its code objects are for the
/// tests and offline checks that bring the target up. Sessions and the FFI
/// never call it.
pub fn compile_any_target(text: &str, target: Target) -> Result<CompiledKernel, CompileError> {
    compile_parsed_by(text, &parse::parse, target)
}

/// `compile_any_target` with at most `vgprs` VGPRs for the allocation:
/// below what the kernel needs it spills, which is how the tests and the
/// offline checks exercise spilling where no kernel needs it. Sessions and
/// the FFI never call it.
pub fn compile_any_target_limited(text: &str, target: Target, vgprs: u32) -> Result<CompiledKernel, CompileError> {
    let limited = |text: &str| parse::parse(text).map(|kernel| ast::Kernel { vgpr_limit: Some(vgprs), ..kernel });
    compile_parsed_by(text, &limited, target)
}

/// `compile_for`, with `parse` (which gives `parse::parse`'s result)
/// parsing the text, as a session does on its own threads.
pub(crate) fn compile_parsed_by(
    text: &str,
    parse: &dyn Fn(&str) -> Result<ast::Kernel, CompileError>,
    target: Target,
) -> Result<CompiledKernel, CompileError> {
    compile_parsed_by_on(text, parse, 0, target)
}

/// `compile_parsed_by` with independent steps on up to `threads` threads
/// (0: as the machine allows, at most four); the result is the same for
/// every count.
pub(crate) fn compile_parsed_by_on(
    text: &str,
    parse: &dyn Fn(&str) -> Result<ast::Kernel, CompileError>,
    threads: usize,
    target: Target,
) -> Result<CompiledKernel, CompileError> {
    // gfx950: a kernel that spills, or runs fewer waves than it could, is compiled again with its
    // loop-invariant addresses and masks computed where they are used (`remat`), and keeps that
    // compile when it spills less or, spilling no more, runs more waves. The first compile notes whether
    // the pass finds anything (`remat::hook`); when it finds nothing there is no second compile.
    let retry = target == Target::Gfx950 && !debug_flag("noremat") && !remat::enabled() && !remat::off();
    if retry {
        remat::reset();
    }
    let first = compile_unrolling(text, parse, threads, target);
    if !retry {
        return first;
    }
    let hardware = target.info().max_vgprs;
    if first.as_ref().is_ok_and(|u| !remat::could_gain(u.stats.vgprs, u.stats.waves, hardware, spilled(&u.stats) > 0)) {
        return first;
    }
    remat::reset();
    let second = remat::with(true, || compile_unrolling(text, parse, threads, target));
    if debug_flag("tracepressure") {
        eprintln!(
            "remat retry: {} recomputations; first {:?}, second {:?}",
            remat::changed(),
            first.as_ref().map(|u| (u.stats.vgprs, u.stats.waves, spilled(&u.stats))),
            second.as_ref().map(|u| (u.stats.vgprs, u.stats.waves, spilled(&u.stats)))
        );
    }
    if remat::changed() == 0 {
        return first;
    }
    match (first, second) {
        (Ok(a), Ok(b)) => Ok(if debug_flag("rematforce") || keeps_remat(&b, &a) { b } else { a }),
        (Err(_), Ok(b)) => Ok(b),
        (first, _) => first,
    }
}

/// Whether the compile with loop-invariant values recomputed (`recomputed`) is kept over `plain`: it spills less,
/// or spills no more and runs more waves for at most 3% more instructions, or both are alike and it issues at
/// least 3% fewer (the dead address chains and AGPR moves it saves). Instructions are counted with each block
/// weighted by 8 to the power of its loop depth. More waves bought with many more instructions did not pay
/// (a second level of `rir::remat` was tried and dropped for that reason).
fn keeps_remat(recomputed: &CompiledKernel, plain: &CompiledKernel) -> bool {
    let (r, p) = (&recomputed.stats, &plain.stats);
    let weighted = |k: &CompiledKernel| k.func.blocks.iter().map(|b| b.insts.len() as u64 * 8u64.pow(b.loop_depth.min(4))).sum::<u64>();
    let (wr, wp) = (weighted(recomputed), weighted(plain));
    if spilled(r) != spilled(p) {
        return spilled(r) < spilled(p);
    }
    if r.waves != p.waves {
        return r.waves > p.waves && wr * 100 <= wp * 103;
    }
    wr * 100 <= wp * 97
}

/// `compile_parsed_by_on` before its retry with `remat`.
fn compile_unrolling(
    text: &str,
    parse: &dyn Fn(&str) -> Result<ast::Kernel, CompileError>,
    threads: usize,
    target: Target,
) -> Result<CompiledKernel, CompileError> {
    if debug_flag("nounroll") {
        return compile_retrying(text, parse, None, &mut 0, threads, target);
    }
    // Loops unrolled beyond the IR's hints stay unrolled only if that
    // spills no more than leaving them rolled and keeps its occupancy;
    // without spills at the most waves there are, nothing can do better.
    // A retry can keep an earlier attempt's result, so a result is judged by
    // its own count; `unrolled` (the last attempt's) only covers an error.
    let mut unrolled = 0;
    // gfx950 also unrolls loops whose only waits on a carried value are empty register pins (`gfx9::unrolled`).
    let auto = if target == Target::Gfx950 { crate::target::gfx9::unrolled::auto() } else { unroll::Auto::DEFAULT };
    let first = compile_retrying(text, parse, Some(auto), &mut unrolled, threads, target);
    match &first {
        Ok(u) if u.stats.unrolled == 0 => return first,
        Err(_) if unrolled == 0 => return first,
        Ok(u) if spilled(&u.stats) == 0 && u.stats.waves >= target.info().max_waves => return first,
        _ => {}
    }
    let rolled = compile_retrying(text, parse, None, &mut 0, threads, target);
    // gfx950 weighs an unrolled compile that loses waves by its cost (`gfx9::unrolled`).
    let keeps = |u: &CompiledKernel, r: &CompiledKernel| match target {
        Target::Gfx950 => crate::target::gfx9::unrolled::keeps(&u.func, &u.stats, &r.func, &r.stats),
        Target::Gfx1151 => keeps_unrolled(&u.stats, &r.stats),
    };
    match (first, rolled) {
        (Ok(u), Ok(r)) => Ok(if keeps(&u, &r) { u } else { r }),
        (Ok(u), Err(_)) => Ok(u),
        (Err(_), rolled) => rolled,
    }
}

/// VGPR dwords spilled to LDS or scratch.
fn spilled(stats: &CompileStats) -> u32 {
    stats.spill.lds_dwords + stats.spill.scratch_dwords
}

/// Whether a compile with loops unrolled by `unroll::Auto` is kept over
/// the compile that leaves them rolled: it spills no more and keeps the
/// occupancy.
fn keeps_unrolled(unrolled: &CompileStats, rolled: &CompileStats) -> bool {
    spilled(unrolled) <= spilled(rolled) && unrolled.waves >= rolled.waves
}

/// `compile_with` and its retries; `unrolled` gets the loops `auto` unrolled.
fn compile_retrying(
    text: &str,
    parse: &dyn Fn(&str) -> Result<ast::Kernel, CompileError>,
    auto: Option<unroll::Auto>,
    unrolled: &mut usize,
    threads: usize,
    target: Target,
) -> Result<CompiledKernel, CompileError> {
    // Merged LDS loads live longer: a kernel they push out of registers
    // compiles without them, and spills only if it still does not fit. One
    // that only packing tuples first fits also tries without them (as plain
    // first fit, which did not fit, always did) and keeps the higher
    // occupancy.
    let result = match compile_with(text, true, false, parse, auto, unrolled, threads, target, None) {
        Err(failure) if failure.error().kind == "ROCKE_DIRECT_REGISTERS" => {
            let earlier = match failure {
                Failure::Unfit(resume) => Some(resume),
                Failure::Error(_) => None,
            };
            let second = match earlier {
                Some(first) if !first.merged_loads => without_lds_cse(first, threads, *unrolled),
                earlier => compile_with(text, false, false, parse, auto, unrolled, threads, target, earlier),
            };
            match second {
                // Spilling compiles the same up to where this stopped.
                Err(Failure::Unfit(resume)) => return resume.spill(*unrolled, threads),
                Err(failure) if failure.error().kind == "ROCKE_DIRECT_REGISTERS" => {
                    compile_with(text, false, true, parse, auto, unrolled, threads, target, None)
                }
                result => result,
            }
        }
        // gfx950, a kernel without MFMAs that unrolled a loop and lost waves for it: merged LDS loads (copies of
        // one loop reading what another reads) live across all the unrolled loads and keep them from being in
        // flight together; the compile without merging keeps the waves.
        Ok(first) if crate::target::gfx9::unrolled::lost_waves_without_mfma(&first.func, &first.stats, target) => {
            match compile_with(text, false, false, parse, auto, unrolled, threads, target, None) {
                Ok(other) if other.stats.waves > first.stats.waves && spilled(&other.stats) <= spilled(&first.stats) => Ok(other),
                _ => Ok(first),
            }
        }
        Ok(packed) if packed.tight => match compile_with(text, false, false, parse, auto, unrolled, threads, target, None) {
            Ok(other) if other.stats.waves > packed.stats.waves => Ok(other),
            _ => Ok(packed),
        },
        result => result,
    };
    result.map_err(Failure::into_error)
}

/// Phase times of a compile so far.
struct Laps {
    phases: Vec<(&'static str, Duration)>,
    mark: Instant,
}

impl Laps {
    fn lap(&mut self, name: &'static str) {
        let now = Instant::now();
        self.phases.push((name, now - self.mark));
        self.mark = now;
    }
}

/// A kernel through instruction selection, and its phase times.
struct Selected {
    kernel: ast::Kernel,
    sel: isel::IselResult,
    laps: Laps,
}

/// Why `compile_with` gives no kernel.
enum Failure {
    Error(CompileError),
    /// Nothing fits without spilling: the error, and where a compile with
    /// spilling goes on from.
    Unfit(Box<Resume>),
}

impl Failure {
    fn error(&self) -> &CompileError {
        match self {
            Failure::Error(error) => error,
            Failure::Unfit(resume) => &resume.error,
        }
    }

    fn into_error(self) -> CompileError {
        match self {
            Failure::Error(error) => error,
            Failure::Unfit(resume) => resume.error,
        }
    }
}

impl From<CompileError> for Failure {
    fn from(error: CompileError) -> Self {
        Failure::Error(error)
    }
}

/// A compile without spilling stopped where nothing fit: the same compile
/// with spilling gets there with this state.
struct Resume {
    error: CompileError,
    selected: Selected,
    candidates: Candidates,
    /// Merging LDS loads changed the kernel (`opt::Facts::merged_loads`).
    merged_loads: bool,
}

impl Resume {
    /// The compile with spilling, from where the one without stopped. With
    /// alias facts that relax an order, the candidates are those of the
    /// schedule without them, and a spill that places nothing still competes
    /// with the facts' schedule, as in `schedule_with_facts`.
    fn spill(self, unrolled: usize, threads: usize) -> Result<CompiledKernel, CompileError> {
        let Resume { selected: mut s, candidates, .. } = self;
        let (lds_size, wg) = (s.sel.lds_size, s.kernel.max_workgroup_size);
        let (alloc, window) = if alias::relaxes(&s.sel.func) {
            let mut ordered = mir::MFunc::default();
            let strict = spill_best(&mut ordered, candidates, lds_size, wg, threads)?;
            prefer_facts(&mut s.sel.func, ordered, strict, lds_size, wg, true, threads)
        } else {
            spill_best(&mut s.sel.func, candidates, lds_size, wg, threads)?
        };
        if debug_flag("showwindow") {
            eprintln!("rocke: spilling compile, scheduling window {} ({} VGPRs, {} spilled dwords)", window, alloc.num_vgprs, alloc.spill.lds_dwords + alloc.spill.scratch_dwords);
        }
        complete(s, alloc, window, unrolled)
    }
}

/// One attempt. With `earlier`, an attempt without spilling that stopped
/// where nothing fit, one that schedules the same function takes its
/// outcome (`schedule_unless_known`).
fn compile_with(
    text: &str,
    lds_cse: bool,
    spill: bool,
    parse: &dyn Fn(&str) -> Result<ast::Kernel, CompileError>,
    auto: Option<unroll::Auto>,
    unrolled: &mut usize,
    threads: usize,
    target: Target,
    earlier: Option<Box<Resume>>,
) -> Result<CompiledKernel, Failure> {
    let mut laps = Laps { phases: Vec::new(), mark: Instant::now() };
    let mut kernel = match parse(text) {
        Err(e) if target == Target::Gfx950 && e.message.contains("used before definition") => {
            match crate::target::gfx9::early_constants::reorder(text) {
                Some(reordered) => parse(&reordered)?,
                None => return Err(e.into()),
            }
        }
        parsed => parsed?,
    };
    force_attrs(&mut kernel)?;
    kernel.wave = target.info().wave;
    opt::inherit_scopes(&mut kernel);
    if target == Target::Gfx950 {
        crate::target::gfx9::mask_splat::fold(&mut kernel);
        crate::target::gfx9::cpol::take_nontemporal(&mut kernel);
        crate::target::gfx9::trunc_mix::mark(&mut kernel);
    }
    validate::kernel(&kernel)?;
    let (mut lds, lds_size) = analysis::lds_layout(&kernel);
    validate::lds_pool(lds_size, target.info())?;
    laps.lap("parse");
    let facts = if lds_cse {
        opt::optimize(&mut kernel, &mut lds)?
    } else {
        opt::optimize_keeping_lds_loads(&mut kernel, &mut lds)?
    };
    let facts = match auto {
        Some(auto) => {
            let (facts, n) = unroll::unroll_optimized(&mut kernel, &mut lds, facts, auto, !lds_cse)?;
            *unrolled = n;
            facts
        }
        None => facts,
    };
    if target == Target::Gfx950 {
        crate::target::gfx9::widen::after_unroll(&mut kernel);
    }
    let merged_loads = facts.merged_loads;
    if target == Target::Gfx1151 {
        fma_chains::interleave(&mut kernel);
    }
    laps.lap("optimize");
    let (facts, lds_size) = lds_swizzle::run(&mut kernel, facts, &mut lds, lds_size);
    laps.lap("swizzle");
    let uniform = analysis::classify(&kernel);
    validate::uniformity(&kernel, &uniform)?;
    let mut sel = isel::select_for(target, &kernel, &facts, uniform, &lds, lds_size)?;
    sel.func.vgpr_limit = kernel.vgpr_limit;
    sel.func.agpr_limit = kernel.agpr_limit;
    sel.func.lds_dma_explicit = kernel.lds_dma_explicit;
    sel.func.m0_early = kernel.m0_early;
    sel.func.passes = kernel.passes;
    if target == Target::Gfx950 {
        // Past the registers one workgroup's waves leave per SIMD, no workgroup fits a CU.
        let most = crate::target::gfx9::rules::workgroup_registers(target.info(), kernel.max_workgroup_size);
        if most < target.info().max_vgprs {
            sel.func.vgpr_limit = Some(sel.func.vgpr_limit.map_or(most, |v| v.min(most)));
        }
    }
    post::remove_dead_copies(&mut sel.func);
    if target == Target::Gfx950 {
        // gfx950 takes the peephole rules and VALU fusion valid on gfx9
        // (`prepare`); guard reuse is gfx11's.
        laps.lap("isel");
        crate::target::gfx9::prepare(&mut sel.func);
        laps.lap("prepare");
        crate::target::gfx9::legalize::run(&mut sel.func);
        crate::target::gfx9::lits::share(&mut sel.func);
        remat::hook(&mut sel.func, |vgprs| target.info().occupancy(vgprs.max(1), sel.lds_size, kernel.max_workgroup_size));
    } else {
        peephole::optimize(&mut sel.func);
        uniform_masks::reuse_masks(&mut sel.func);
        if !debug_flag("nofuse") {
            post::fuse_valu(&mut sel.func);
        }
    }
    laps.lap(if target == Target::Gfx950 { "legalize" } else { "isel" });
    if !lds_cse || spill {
        mma_order::fit(&mut sel.func);
    }
    // Overlapping latencies costs registers: take the widest scheduling
    // window that keeps the occupancy of load sinking alone.
    let (alloc, window) = match schedule_unless_known(&mut sel, kernel.max_workgroup_size, spill, threads, earlier) {
        Ok(chosen) => chosen,
        Err(Unallocated::Error(error)) => return Err(Failure::Error(error)),
        Err(Unallocated::Unfit(error, candidates)) => {
            let selected = Selected { kernel, sel, laps };
            return Err(Failure::Unfit(Box::new(Resume { error, selected, candidates, merged_loads })));
        }
    };
    Ok(complete(Selected { kernel, sel, laps }, alloc, window, *unrolled)?)
}

/// The attempt without LDS-load CSE, from `first`, the one with it, when
/// merging LDS loads changed nothing there: up to instruction selection it
/// is the same kernel and function, which this attempt then reorders for
/// the WMMA order (`mma_order::fit`). Unchanged by that, it stops where
/// `first` did.
fn without_lds_cse(first: Box<Resume>, threads: usize, unrolled: usize) -> Result<CompiledKernel, Failure> {
    let mut fitted = first.selected.sel.func.clone();
    mma_order::fit(&mut fitted);
    if same_function(&fitted, &first.selected.sel.func) {
        return Err(Failure::Unfit(first));
    }
    let Resume { selected: Selected { kernel, mut sel, laps }, merged_loads, .. } = *first;
    sel.func = fitted;
    match fma_mix::schedule_folding(&mut sel.func, sel.lds_size, kernel.max_workgroup_size, false, threads) {
        Ok((alloc, window)) => Ok(complete(Selected { kernel, sel, laps }, alloc, window, unrolled)?),
        Err(Unallocated::Error(error)) => Err(Failure::Error(error)),
        Err(Unallocated::Unfit(error, candidates)) => {
            let selected = Selected { kernel, sel, laps };
            Err(Failure::Unfit(Box::new(Resume { error, selected, candidates, merged_loads })))
        }
    }
}

/// `fma_mix::schedule_folding` of `sel`, or, when `earlier` stopped where
/// nothing fit without spilling after scheduling the same function with the
/// same LDS size and workgroup size, the outcome it got: scheduling depends
/// on nothing else.
fn schedule_unless_known(
    sel: &mut isel::IselResult,
    wg: u32,
    spill: bool,
    threads: usize,
    earlier: Option<Box<Resume>>,
) -> Result<(regalloc::Allocation, usize), Unallocated> {
    let same = |e: &Resume| {
        !spill && e.selected.sel.lds_size == sel.lds_size && e.selected.kernel.max_workgroup_size == wg && same_function(&e.selected.sel.func, &sel.func)
    };
    if let Some(earlier) = earlier.filter(|e| same(e)) {
        let Resume { error, candidates, .. } = *earlier;
        return Err(Unallocated::Unfit(error, candidates));
    }
    fma_mix::schedule_folding(&mut sel.func, sel.lds_size, wg, spill, threads)
}

/// Whether `a` and `b` are the same function: target, VGPR limit, virtual
/// registers and every instruction of every block.
fn same_function(a: &mir::MFunc, b: &mir::MFunc) -> bool {
    // Every field is named (no `..`), so a field added to these types does
    // not compile until it is compared here.
    let reg = |x: &mir::VRegInfo, y: &mir::VRegInfo| {
        let mir::VRegInfo { class, size, align, fixed } = *x;
        class == y.class && size == y.size && align == y.align && fixed == y.fixed
    };
    let inst = |x: &mir::MInst, y: &mir::MInst| {
        // Where an instruction came from does not change the code.
        let mir::MInst { op, defs, uses, imm, mods, mem, scope, loc: _ } = x;
        *op == y.op && *defs == y.defs && *uses == y.uses && *imm == y.imm && *mods == y.mods && *mem == y.mem && *scope == y.scope
    };
    let block = |x: &mir::MBlock, y: &mir::MBlock| {
        let mir::MBlock { insts, loop_depth } = x;
        *loop_depth == y.loop_depth && insts.len() == y.insts.len() && insts.iter().zip(&y.insts).all(|(p, q)| inst(p, q))
    };
    let mir::MFunc { blocks, vregs, target, vgpr_limit, agpr_limit, scopes, lds_dma_explicit, m0_early, passes, locs: _ } = a;
    *scopes == b.scopes
        && *target == b.target
        && *vgpr_limit == b.vgpr_limit
        && *agpr_limit == b.agpr_limit
        && *lds_dma_explicit == b.lds_dma_explicit
        && *m0_early == b.m0_early
        && *passes == b.passes
        && vregs.len() == b.vregs.len()
        && vregs.iter().zip(&b.vregs).all(|(x, y)| reg(x, y))
        && blocks.len() == b.blocks.len()
        && blocks.iter().zip(&b.blocks).all(|(x, y)| block(x, y))
}

/// The rest of a compile once registers are assigned.
fn complete(
    selected: Selected,
    alloc: regalloc::Allocation,
    window: usize,
    unrolled: usize,
) -> Result<CompiledKernel, CompileError> {
    let Selected { kernel, mut sel, mut laps } = selected;
    let target = sel.func.target;
    let lds_total = sel.lds_size + alloc.spill.lds_bytes;
    reload::hoist(&mut sel.func, &alloc, sel.lds_size, target.info().occupancy(alloc.unified_vgprs().max(1), lds_total, kernel.max_workgroup_size));
    laps.lap("regalloc");
    let (vopd_pairs, vopd_weighted) = match target {
        // gfx950's passes lap themselves: `expand`, `waitcnt`, `hazards`.
        Target::Gfx950 => crate::target::gfx9::finish_lapped(&mut sel.func, alloc.num_vgprs, &mut |name| laps.lap(name)).map(|()| (0, 0))?,
        Target::Gfx1151 => {
            let pairs = finish(&mut sel.func, alloc.num_vgprs)?;
            laps.lap("post");
            pairs
        }
    };
    let mut alloc = alloc;
    // gfx950: a branch past the 16-bit word offset jumps through the first SGPR pair no instruction uses.
    let spare = alloc.num_sgprs.next_multiple_of(2) as u16;
    let (body, relaxed) = match target {
        Target::Gfx1151 => (asm::assemble(&sel.func)?, false),
        Target::Gfx950 => crate::target::gfx9::asm::assemble_relaxed(&sel.func, Some(spare))?,
    };
    if relaxed {
        alloc.num_sgprs = spare as u32 + 2;
    }
    let code = match target {
        // Kernarg preload: the 256-byte entry that loads the preloaded
        // arguments for firmware that does not preload (which skips it).
        Target::Gfx950 if sel.preload > 0 => {
            let mut code = crate::target::gfx9::preload_entry(sel.preload)?;
            code.extend(body);
            code
        }
        _ => body,
    };
    laps.lap("encode");

    let vgprs = alloc.num_vgprs.max(1);
    let vgprs = if target == Target::Gfx950 { vgprs.max(crate::target::gfx9::pack::vgprs_named(&sel.func)) } else { vgprs };
    let rsrc1 = 0xe0af_0000 | (vgprs.div_ceil(8) - 1);
    let rsrc2 = (2 << 1)
        | (sel.wg_ids[0] as u32) << 7
        | (sel.wg_ids[1] as u32) << 8
        | (sel.wg_ids[2] as u32) << 9
        | u32::from(alloc.spill.scratch_bytes > 0);
    let rsrc3 = (code.len().div_ceil(128).min(63) as u32) << 4;
    let (rsrc1, rsrc2, rsrc3, sgpr_count) = match target {
        Target::Gfx1151 => (rsrc1, rsrc2, rsrc3, alloc.num_sgprs + 2),
        Target::Gfx950 => {
            let scratch = alloc.spill.scratch_bytes > 0;
            let agprs = alloc.spill.agpr_dwords;
            // rust-compiler-v2: `agpr_alloc = [lo, hi]` with hi < 256 caps the AGPRs (placement and spill slots
            // stay within it; this is the backstop).
            if agprs > agpr_cap() {
                return Err(CompileError::new(
                    "ROCKE_DIRECT_REGISTERS",
                    format!("the allocation uses {agprs} AGPRs, past the kernel's agpr_alloc cap of {}", agpr_cap()),
                ));
            }
            let r = crate::target::gfx9::program_resources_with_agprs(vgprs, agprs, alloc.num_sgprs, sel.wg_ids, scratch);
            let mut r = crate::target::gfx9::with_preload(r, sel.preload, sel.wg_ids);
            // Lever `wpecap`: `waves_per_eu = [_, max]` caps the occupancy as LLVM's amdgpu-waves-per-eu
            // does: the descriptor's register granules cover more than 512 / (max + 1) registers, so at
            // most `max` waves fit a SIMD (the metadata's counts stay the allocation's).
            let max = kernel.waves_per_eu.1;
            if lever("wpecap") && (1..8).contains(&max) {
                let floor = (512 / (max + 1) + 8).next_multiple_of(8);
                let granules = (r.rsrc1 & 0x3f) + 1;
                if granules * 8 < floor {
                    r.rsrc1 = r.rsrc1 & !0x3f | (floor / 8 - 1);
                }
            }
            (r.rsrc1, r.rsrc2, r.rsrc3, r.sgpr_count)
        }
    };
    let (offsets, kernarg_size) = opt::kernarg_layout(&kernel);
    let args = kernel
        .params
        .iter()
        .zip(&offsets)
        .map(|(p, &offset)| {
            let (size, pointer) = match p.ty {
                Type::Ptr(_) => (8, true),
                Type::Scalar(Scalar::I64) => (8, false),
                _ => (4, false),
            };
            KernelArgMeta {
                name: p.name.clone(),
                offset,
                size,
                pointer,
                access: None,
            }
        })
        .collect();
    let spec = KernelObjectSpec {
        target: sel.func.target.info().object,
        symbol: &kernel.name,
        code: &code,
        args,
        kernarg_size,
        group_segment_size: lds_total,
        max_flat_workgroup_size: kernel.max_workgroup_size,
        sgpr_count,
        vgpr_count: vgprs,
        agpr_count: alloc.spill.agpr_dwords,
        rsrc1,
        rsrc2,
        rsrc3,
        private_segment_size: alloc.spill.scratch_bytes,
        vgpr_spill_count: alloc.spill.lds_dwords + alloc.spill.scratch_dwords,
        kernarg_preload: sel.preload as u16,
    };
    let hsaco = write_kernel_object(&spec).map_err(|e| CompileError::new("ROCKE_DIRECT_ELF", e))?;
    // `sel.func`'s code starts after the kernarg preload entry.
    let entry = if target == Target::Gfx950 && sel.preload > 0 { 256 } else { 0 };
    let source_map = crate::srcloc::SourceMap::of(&sel.func, &kernel.name, entry)?;
    let (hsaco, srcmap) = match &source_map {
        None => (hsaco, None),
        Some(map) => {
            let debug = || {
                let (text_vaddr, _) = crate::hsaco_writer::text_section(&hsaco)?;
                Some((crate::hsaco_writer::with_sections(&hsaco, &map.dwarf(text_vaddr))?, map.json(text_vaddr)))
            };
            let (hsaco, json) = debug().ok_or_else(|| CompileError::new("ROCKE_DIRECT_ELF", "could not add the debug sections"))?;
            (hsaco, Some(json))
        }
    };
    laps.lap("elf");
    let instructions = sel.func.blocks.iter().map(|b| b.insts.len()).sum();
    Ok(CompiledKernel {
        name: kernel.name.clone(),
        hsaco,
        stats: CompileStats {
            instructions,
            code_bytes: code.len(),
            vgprs,
            sgprs: alloc.num_sgprs,
            lds_bytes: lds_total,
            kernarg_bytes: kernarg_size,
            phases: laps.phases,
            pressure_vgprs: alloc.pressure.vgprs,
            pressure_sgprs: alloc.pressure.sgprs,
            window,
            waves: sel.func.target.info().occupancy(alloc.unified_vgprs().max(1), lds_total, kernel.max_workgroup_size),
            vopd_pairs,
            vopd_weighted,
            spill: alloc.spill,
            unrolled,
        },
        target: sel.func.target,
        func: sel.func,
        tight: alloc.tight && window <= 1,
        srcmap,
        source_map,
    })
}

#[cfg(test)]
mod lever_registry_tests {
    use super::*;

    /// The string literal names passed to the lever lookups in `src` (`lever`,
    /// `kernel_lever`, `op_lever`, `lever_at`, `lever_anywhere`, `scoped_anywhere`).
    fn names_in(text: &str, out: &mut std::collections::BTreeSet<String>) {
        const CALLS: [&str; 6] = ["lever", "kernel_lever", "op_lever", "lever_at", "lever_anywhere", "scoped_anywhere"];
        let b = text.as_bytes();
        let ident = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
        let mut i = 0;
        while i < b.len() {
            if !ident(b[i]) || (i > 0 && ident(b[i - 1])) {
                i += 1;
                continue;
            }
            let mut j = i;
            while j < b.len() && ident(b[j]) {
                j += 1;
            }
            if j < b.len() && b[j] == b'(' && CALLS.contains(&&text[i..j]) && !text[..i].ends_with("fn ") {
                let mut depth = 0;
                let mut k = j;
                while k < b.len() {
                    match b[k] {
                        b'(' => depth += 1,
                        b')' => {
                            depth -= 1;
                            if depth == 0 {
                                break;
                            }
                        }
                        b'"' if depth == 1 => {
                            let end = k + 1 + text[k + 1..].find('"').expect("closing quote");
                            out.insert(text[k + 1..end].to_string());
                            break;
                        }
                        _ => {}
                    }
                    k += 1;
                }
            }
            i = j;
        }
    }

    fn scan(dir: &std::path::Path, out: &mut std::collections::BTreeSet<String>) {
        for e in std::fs::read_dir(dir).expect("read src") {
            let p = e.expect("dir entry").path();
            if p.is_dir() {
                scan(&p, out);
            } else if p.extension().is_some_and(|x| x == "rs") {
                names_in(&std::fs::read_to_string(&p).expect("read source"), out);
            }
        }
    }

    #[test]
    fn levers_is_every_lever_the_sources_read() {
        let mut used = std::collections::BTreeSet::new();
        scan(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src"), &mut used);
        let listed: std::collections::BTreeSet<String> = LEVERS.iter().map(|n| n.to_string()).collect();
        assert_eq!(listed.len(), LEVERS.len(), "LEVERS has a duplicate");
        let mut sorted = LEVERS.to_vec();
        sorted.sort_unstable();
        assert_eq!(sorted, LEVERS, "LEVERS is sorted");
        assert_eq!(used.difference(&listed).collect::<Vec<_>>(), Vec::<&String>::new(), "levers read but not listed");
        assert_eq!(listed.difference(&used).collect::<Vec<_>>(), Vec::<&String>::new(), "levers listed but never read");
    }

    #[test]
    fn unknown_levers_names_every_unknown_name() {
        assert!(unknown_levers("").is_empty());
        assert!(unknown_levers("scalesep, dsrebase+dmamanualringw").is_empty());
        assert!(unknown_levers("nofence,-loadorder").is_empty());
        assert_eq!(unknown_levers("scalesep,srm,-nosuch"), ["srm", "nosuch"]);
    }
}
