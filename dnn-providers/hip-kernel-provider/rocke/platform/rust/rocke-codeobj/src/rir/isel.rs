// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

//! Instruction selection: optimized AST to gfx11 machine IR on virtual
//! registers. Uniform values use SALU and SGPRs; divergent ones VALU and
//! VGPRs. Structured control flow becomes EXEC-masked regions or scalar
//! branches.

use super::ast::{Kernel, Op, OpKind, Region, Scalar, Type, ValueId};
use super::fx::{FxHashMap, FxHashSet};
use super::mir::*;
use super::opt::Facts;
use crate::error::CompileError;
use crate::target::{gfx9::isel_hooks, Target, TargetInfo};

#[path = "burs.rs"]
mod burs;
#[path = "gen_burs.rs"]
#[rustfmt::skip]
mod gen_burs;
#[path = "div_bypass.rs"]
mod div_bypass;
#[path = "isel_asm.rs"]
mod asm;

fn unsupported(message: impl Into<String>) -> CompileError {
    CompileError::new("ROCKE_DIRECT_UNSUPPORTED", message)
}

/// IEEE binary16 bits of `x`, rounding to nearest even.
pub fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if mant != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    let (m, shift) = if e <= 0 {
        if e < -10 {
            return sign;
        }
        (mant | 0x80_0000, (14 - e) as u32)
    } else {
        (mant, 13)
    };
    let mut h = (m >> shift) as u16;
    let rem = m & ((1 << shift) - 1);
    let half = 1 << (shift - 1);
    if rem > half || (rem == half && h & 1 != 0) {
        h += 1;
    }
    if e <= 0 {
        sign | h
    } else {
        sign | ((e as u16) << 10) + h
    }
}

/// bfloat16 bits of `x` as LLVM's `fptrunc float to bfloat` gives them on
/// gfx11: round to nearest even; a NaN keeps its sign and payload and is quieted.
pub fn f32_to_bf16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    if x.is_nan() {
        return ((bits | 0x40_0000) >> 16) as u16;
    }
    (bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

pub fn is_inline_int(v: u32) -> bool {
    (-16..=64).contains(&(v as i32))
}

pub fn is_inline_f32(v: u32) -> bool {
    matches!(
        v,
        0x3f00_0000 | 0xbf00_0000 | 0x3f80_0000 | 0xbf80_0000 | 0x4000_0000 | 0xc000_0000 | 0x4080_0000 | 0xc080_0000 | 0x3e22_f983
    )
}

/// Whether `hi` is the high dword of an f64 inline constant (±0.5, ±1, ±2,
/// ±4, whose low dwords are zero).
pub fn is_inline_f64(hi: u32) -> bool {
    matches!(
        hi,
        0x3fe0_0000 | 0xbfe0_0000 | 0x3ff0_0000 | 0xbff0_0000 | 0x4000_0000 | 0xc000_0000 | 0x4010_0000 | 0xc010_0000
    )
}

#[derive(Clone, Copy, Debug)]
struct SCmp {
    op: Opc,
    a: Opnd,
    b: Opnd,
}

#[derive(Clone, Copy, Debug)]
enum Val {
    /// 32-bit scalar: immediate or register.
    W(Opnd),
    /// 64-bit scalar as low and high halves.
    D(Opnd, Opnd),
    /// Register tuple: vectors and buffer descriptors.
    T(VRef),
    /// f16 in one half of a 32-bit operand.
    H(Opnd, bool),
    /// Uniform compare, materialized at each use.
    C(SCmp),
    /// Lane mask (divergent bool; uniform bools as 0 or -1).
    M(Opnd),
    /// LDS allocation base offset.
    L(u32),
    /// i8 in byte `k` of a 32-bit operand; the other bytes hold anything.
    B(Opnd, u8),
}

pub struct IselResult {
    pub func: MFunc,
    pub kernarg_size: u32,
    pub lds_size: u32,
    pub wg_ids: [bool; 3],
    /// Kernarg dwords preloaded into s[2..2 + preload] (gfx950,
    /// `opt::kernarg_preload`); the workgroup ids follow them.
    pub preload: u32,
}

struct Isel<'a> {
    /// The BURS prototype's plan (`ROCKE_DIRECT_DEBUG=burs`), else `None`.
    burs: Option<burs::Plan>,
    /// The lever scope of the op being selected (`MInst::scope`).
    scope: u16,
    k: &'a Kernel,
    facts: &'a Facts,
    uniform: Vec<bool>,
    f: MFunc,
    cur: usize,
    /// The `MInst::loc` of the op being selected, and the ids of the locations seen.
    cur_loc: u32,
    loc_ids: FxHashMap<super::ast::Loc, u32>,
    vals: Vec<Option<Val>>,
    lds: &'a FxHashMap<ValueId, u32>,
    depth: u32,
    /// The lanes that executed a `cf.return` under divergent control flow (`return_op`), when the kernel has one:
    /// EXEC restores leave them out, and the number of divergent `scf.if` / `scf.for` regions being selected.
    dead: Option<VRef>,
    divergent_depth: u32,
    single_wave: bool,
    /// The facts of the target selected for: wave size, lane-mask width.
    t: &'static TargetInfo,
    kernarg_ptr: VRef,
    /// The precolored user SGPRs of each preloaded parameter, by index.
    preload: FxHashMap<usize, VRef>,
    tid: VRef,
    bid: [Option<VRef>; 3],
    zero_v: Option<VRef>,
    uses: Vec<u32>,
    gathers: FxHashSet<ValueId>,
    chains: Chains,
    deferred: FxHashMap<ValueId, Deferred>,
    /// `analysis::canonical_f32`, computed at the first `arith.fmax`.
    canonical: Vec<bool>,
    /// f64 values produced by f64 arithmetic, hence never signaling NaNs.
    canon64: FxHashSet<ValueId>,
    /// SGPR holding `v_permlanex16_b32`'s low lane select, set at the entry.
    lane_sel: Option<VRef>,
    /// `vector.splat` results and the scalar they repeat: element-wise ops
    /// read the scalar, and the copies die unless something reads the tuple.
    splats: FxHashMap<ValueId, Opnd>,
    /// `arith.fneg` results every use of which is an f32 FMA operand: they
    /// become source negation modifiers.
    fneg_fma: FxHashMap<ValueId, ValueId>,
    /// i32 `arith.or`s that pack two f16 bit patterns, and their halves.
    packs: FxHashMap<ValueId, [PackPart; 2]>,
    /// Vote predicates `select(c, k1, k2)` of constants: c and whether k1 / k2 are nonzero.
    vote_sel: FxHashMap<ValueId, (ValueId, bool, bool)>,
    /// f16 `vector.trunc_f32_to` results of f32 vector products, and the factors.
    trunc_mul: FxHashMap<ValueId, (ValueId, ValueId)>,
    /// gfx950: scalar f16 conversions marked by `gfx9::trunc_mix` of an f32 `arith.fmul` or `arith.fma` result ->
    /// its factors and addend (`None`: the product alone); each is one `v_fma_mixlo_f16`.
    scalar_mix: FxHashMap<ValueId, (ValueId, ValueId, Option<ValueId>)>,
    /// `alias::value_tags`, by which VMEM instructions get `MInst::mem`;
    /// empty (every access `alias::ANY`) with `ROCKE_DIRECT_DEBUG=noalias`.
    mem_tags: Vec<u16>,
    /// What gfx950's LDS DMA selection reads of the kernel's LDS addresses
    /// (empty on gfx1151).
    lds_dma: crate::target::gfx9::lds_dma::Facts,
    /// Lever `dsrebase` (the kernel's `ds_rebase`): per block, an LDS address register plus a 64 KiB-aligned
    /// constant, and where in the block it was written (`lds_addr`).
    ds_bases: FxHashMap<(usize, Opnd, i64), (Opnd, usize)>,
    /// rustgemm lever `dshoist` (with `dsrebase`): the uniform loops being selected, innermost last, and the rebased
    /// LDS addresses put in their preheaders, by (preheader block, address register, 64 KiB part).
    loop_frames: Vec<LoopFrame>,
    ds_hoisted: FxHashMap<(usize, Opnd, i64), Opnd>,
    /// Lever `u16zext` (PLAN decision 18; the kernel's `u16_zext`, `ds_read_u16` only): VGPRs a zero-extending
    /// 16-bit load wrote (`buffer_load_ushort`, `ds_read_u16`): their high half is already zero, so a zero extension
    /// of their low half is the register itself (LLVM folds the `and 0xffff`), and no `v_and` waits for the load
    /// right after it issues.
    zero_hi16: crate::rir::fx::FxHashSet<u32>,
    /// rust-compiler-v2: allocations marked `dma_sync = "manual"` (their reads skip the waits for DMA into them).
    dma_manual: FxHashSet<ValueId>,
    /// kernel-agent lever `dmamanualringw`: the LDS writes of those allocations skip the DMA waits too.
    dma_manual_writes: bool,
    /// The kernel's `acc_init_keep`: per register of an `arith.constant_vec`,
    /// the block and the place in it right after the moves that set it.
    const_vecs: FxHashMap<u32, (usize, usize)>,
}

/// rustgemm: a uniform `scf.for` being selected (lever `dshoist`): its preheader block, where in it hoisted
/// instructions go (before the trip test), how many went there, the first virtual register of the body and the
/// registers the loop carries (defined again in it).
struct LoopFrame {
    block: usize,
    at: usize,
    n: usize,
    first_vreg: u32,
    carried: Vec<u32>,
}

/// One half of an f16 pair packed into an i32: an f16 (or i16) value, the
/// f16 conversion of an f32, or that of an f32 product.
#[derive(Clone, Copy)]
enum PackPart {
    Half(ValueId),
    Cvt(ValueId),
    Mix(ValueId, ValueId),
}

/// A 16-bit gather load waiting for the insert that receives it.
enum Deferred {
    /// Global address operands, modifiers, offset, memory tag.
    Global(Uses, u32, i64, u16),
    /// LDS address and offset.
    Lds(Opnd, i64),
    /// Buffer operands (voffset, rsrc, soffset), offset, memory tag.
    Buffer(Uses, i64, u16),
}

fn r(v: VRef) -> Opnd {
    Opnd::R(v)
}

fn sub(v: VRef, off: u8, n: u8) -> VRef {
    VRef {
        reg: v.reg,
        off: v.off + off,
        n,
    }
}

const NULL: Opnd = Opnd::P(Phys::Null, 1);

/// `v_permlanex16_b32` lane selects that make every lane read lane `L ^ 16`.
const PERMLANEX16_SEL: (u32, u32) = (0x7654_3210, 0xfedc_ba98);

impl<'a> Isel<'a> {
    // ----- infrastructure -----

    fn vreg(&mut self, class: Class, size: u8, align: u8) -> VRef {
        let reg = self.f.vregs.len() as u32;
        self.f.vregs.push(VRegInfo {
            class,
            size,
            align,
            fixed: None,
        });
        VRef { reg, off: 0, n: size }
    }

    fn sreg(&mut self, size: u8) -> VRef {
        let align = match size {
            1 => 1,
            2 => 2,
            _ => 4,
        };
        self.vreg(Class::S, size, align)
    }

    /// An SGPR lane mask: a compare result, a carry, a saved EXEC.
    fn mreg(&mut self) -> VRef {
        self.sreg(self.t.lane_mask_dwords)
    }

    /// EXEC and VCC as lane masks.
    fn exec(&self) -> Opnd {
        Opnd::P(Phys::ExecLo, self.t.lane_mask_dwords)
    }

    fn vcc(&self) -> Opnd {
        Opnd::P(Phys::VccLo, self.t.lane_mask_dwords)
    }

    /// The wave32 lane-mask opcode `op` at the target's lane-mask width.
    fn lm(&self, op: Opc) -> Opc {
        if self.t.lane_mask_dwords == 2 {
            isel_hooks::wide(op)
        } else {
            op
        }
    }

    /// Lane masks `a op b` in a new lane mask.
    fn m_bin(&mut self, op: Opc, a: Opnd, b: Opnd) -> Opnd {
        let dst = self.mreg();
        self.salu(self.lm(op), [r(dst)], [a, b]);
        r(dst)
    }

    /// Refuses `what` on gfx950, which has no lowering of it yet.
    fn gfx11_only(&self, what: &str) -> Result<(), CompileError> {
        match self.t.target {
            Target::Gfx950 => Err(unsupported(format!("{what} on gfx950"))),
            Target::Gfx1151 => Ok(()),
        }
    }

    fn vgpr(&mut self, size: u8) -> VRef {
        self.vreg(Class::V, size, 1)
    }

    fn emit(&mut self, mut inst: MInst) {
        inst.scope = self.scope;
        if inst.loc == NO_LOC {
            inst.loc = self.cur_loc;
        }
        self.f.blocks[self.cur].insts.push(inst);
    }

    /// The index of lever scope `text` in `f.scopes` (added on first sight).
    fn intern_scope(&mut self, text: &str) -> u16 {
        let delta = super::LeverDelta::parse(text);
        if self.f.scopes.is_empty() {
            self.f.scopes.push(std::sync::Arc::default());
        }
        if let Some(i) = self.f.scopes.iter().skip(1).position(|d| **d == delta) {
            return i as u16 + 1;
        }
        self.f.scopes.push(std::sync::Arc::new(delta));
        (self.f.scopes.len() - 1) as u16
    }

    /// Makes `op`'s location the one the instructions emitted for it get; an
    /// op the optimizer made without one gets none, so `srcloc` attributes
    /// them as compiler-made. Returns the enclosing op's.
    fn enter_loc(&mut self, op: &Op) -> u32 {
        let old = self.cur_loc;
        self.cur_loc = match &op.loc {
            Some(loc) => {
                let next = self.f.locs.len() as u32 + 1;
                let id = *self.loc_ids.entry(loc.clone()).or_insert(next);
                if id == next {
                    self.f.locs.push(loc.clone());
                }
                id
            }
            None => NO_LOC,
        };
        old
    }

    /// Gives the current location to the instructions without one emitted
    /// since `(block, length, blocks)`, including those target helpers push
    /// straight into the blocks.
    fn stamp_since(&mut self, (block, len, blocks): (usize, usize, usize)) {
        if self.cur_loc == NO_LOC {
            return;
        }
        let loc = self.cur_loc;
        let (before, new) = self.f.blocks.split_at_mut(blocks);
        let first = before[block].insts.iter_mut().skip(len);
        let rest = new.iter_mut().flat_map(|b| b.insts.iter_mut());
        for inst in first.chain(rest).filter(|i| i.loc == NO_LOC) {
            inst.loc = loc;
        }
    }

    fn new_block(&mut self) -> usize {
        self.f.blocks.push(MBlock {
            insts: Vec::new(),
            loop_depth: self.depth,
        });
        self.cur = self.f.blocks.len() - 1;
        self.cur
    }

    fn class_of(&self, o: Opnd) -> Option<Class> {
        match o {
            Opnd::R(v) => Some(self.f.vregs[v.reg as usize].class),
            Opnd::P(Phys::V(_), _) => Some(Class::V),
            Opnd::P(_, _) => Some(Class::S),
            Opnd::Imm(_) => None,
        }
    }

    fn is_v(&self, o: Opnd) -> bool {
        self.class_of(o) == Some(Class::V)
    }

    fn set(&mut self, v: ValueId, val: Val) {
        self.vals[v.0 as usize] = Some(val);
    }

    fn get(&self, v: ValueId) -> Result<Val, CompileError> {
        self.vals[v.0 as usize].ok_or_else(|| unsupported(format!("value {} used before selection", self.k.name_of(v))))
    }

    fn uni(&self, v: ValueId) -> bool {
        self.uniform[v.0 as usize]
    }

    fn copy(&mut self, dst: VRef, src: Opnd) {
        self.emit(MInst::new(Opc::Copy, [r(dst)], [src]));
    }

    /// Moves an operand into a fresh VGPR unless it already is one.
    fn to_v(&mut self, o: Opnd) -> Opnd {
        if self.is_v(o) {
            return o;
        }
        let dst = self.vgpr(1);
        self.copy(dst, o);
        r(dst)
    }

    /// The first active lane's value of `o`, or `o` itself when it is uniform.
    fn first_lane(&mut self, o: Opnd) -> Opnd {
        if !self.is_v(o) {
            return o;
        }
        let dst = self.sreg(1);
        self.emit(MInst::new(Opc::VReadfirstlaneB32, [r(dst)], [o]));
        r(dst)
    }

    /// Moves an operand into a fresh SGPR unless it already is one.
    fn to_s(&mut self, o: Opnd) -> Opnd {
        match self.class_of(o) {
            Some(Class::S) => o,
            Some(Class::V) => {
                let dst = self.sreg(1);
                self.emit(MInst::new(Opc::VReadfirstlaneB32, [r(dst)], [o]));
                r(dst)
            }
            None => {
                let dst = self.sreg(1);
                self.copy(dst, o);
                r(dst)
            }
        }
    }

    // ----- instruction builders with operand legalization -----

    fn valu(&mut self, op: Opc, defs: impl Into<Defs>, srcs: impl Into<Uses>, mods: u32) {
        let srcs = self.legalize_valu(op, srcs.into());
        self.emit(MInst::new(op, defs, srcs).with_mods(mods));
    }

    fn legalize_valu(&mut self, op: Opc, mut srcs: Uses) -> Uses {
        let flags = op.flags();
        let wide = flags & F_64BIT_SRC != 0;
        let half = flags & F_16BIT_SRC != 0;
        // An f64 source reads an immediate as its high dword, v_ldexp_f64's
        // exponent as a 32-bit value (`gen_isa::Form::F64`, `F64I32`).
        let form = if wide { super::gen_isa::form(op) } else { super::gen_isa::Form::Plain };
        let f64_src = |i: usize| match form {
            super::gen_isa::Form::F64 => Some(true),
            super::gen_isa::Form::F64I32 => Some(i == 0),
            _ => None,
        };
        let mut scalars = Uses::new();
        let mut literal: Option<u32> = None;
        for i in 0..srcs.len() {
            match srcs[i] {
                Opnd::Imm(v) if f64_src(i).is_some() => {
                    let is_f64 = f64_src(i) == Some(true);
                    let inline = is_inline_int(v) || if is_f64 { is_inline_f64(v) } else { is_inline_f32(v) };
                    if !inline {
                        if literal.is_none_or(|l| l == v) {
                            literal = Some(v);
                        } else if is_f64 {
                            srcs[i] = r(self.pair_v(Opnd::Imm(0), Opnd::Imm(v)));
                        } else {
                            srcs[i] = self.to_v(srcs[i]);
                        }
                    }
                }
                Opnd::Imm(v) => {
                    let inline = is_inline_int(v) || (!wide && is_inline_f32(v));
                    if half || (wide && !inline) {
                        srcs[i] = self.to_v(srcs[i]);
                    } else if !inline {
                        if literal.is_none_or(|l| l == v) {
                            literal = Some(v);
                        } else {
                            srcs[i] = self.to_v(srcs[i]);
                        }
                    }
                }
                o if self.class_of(o) == Some(Class::S) => {
                    if !scalars.contains(&o) {
                        scalars.push(o);
                    }
                }
                _ => {}
            }
        }
        let budget = 2 - literal.is_some() as usize;
        if scalars.len() > budget {
            // A lane mask (source 2 of a select or carry) reads from a scalar register only.
            if matches!(op, Opc::VCndmaskB32 | Opc::VAddCoCiU32 | Opc::VSubCoCiU32) {
                if let Some(at) = scalars.iter().position(|s| srcs.get(2) == Some(s)) {
                    scalars[..=at].rotate_right(1);
                }
            }
            let extra = Uses::from(&scalars[budget..]);
            for &o in extra.iter() {
                let n = o.dwords();
                let moved = if n == 1 {
                    self.to_v(o)
                } else {
                    let dst = self.vgpr(n);
                    self.copy(dst, o);
                    r(dst)
                };
                for s in srcs.iter_mut() {
                    if *s == o {
                        *s = moved;
                    }
                }
            }
        }
        srcs
    }

    fn salu(&mut self, op: Opc, defs: impl Into<Defs>, srcs: impl Into<Uses>) {
        let mut srcs: Uses = srcs.into();
        let wide = matches!(
            op,
            Opc::SLshlB64
                | Opc::SLshrB64
                | Opc::SAshrI64
                | Opc::SAndB64
                | Opc::SOrB64
                | Opc::SXorB64
                | Opc::SCselectB64
                | Opc::SCmpEqU64
                | Opc::SCmpLgU64
                | Opc::SMovB64
                | Opc::SAndNot1B64
                | Opc::SOrNot1B64
                | Opc::SNotB64
                | Opc::SAndSaveexecB64
        );
        let mut literal: Option<u32> = None;
        for (i, s) in srcs.iter_mut().enumerate() {
            if let Opnd::Imm(v) = *s {
                if is_inline_int(v) || (!wide && is_inline_f32(v)) {
                    continue;
                }
                let shift_amount = i == 1 && matches!(op, Opc::SLshlB64 | Opc::SLshrB64 | Opc::SAshrI64);
                if (wide && !shift_amount) || literal.is_some_and(|l| l != v) {
                    let n = if wide && !shift_amount { 2 } else { 1 };
                    let dst = self.sreg(n);
                    self.emit(MInst::new(Opc::Copy, [r(sub(dst, 0, 1))], [Opnd::Imm(v)]));
                    if n == 2 {
                        self.emit(MInst::new(Opc::Copy, [r(sub(dst, 1, 1))], [Opnd::Imm(0)]));
                    }
                    *s = r(dst);
                } else {
                    literal = Some(v);
                }
            }
        }
        self.emit(MInst::new(op, defs, srcs));
    }

    // ----- value accessors -----

    fn w(&mut self, v: ValueId) -> Result<Opnd, CompileError> {
        match self.get(v)? {
            Val::W(o) => Ok(o),
            Val::H(o, false) => Ok(o),
            Val::H(o, true) => {
                let dst = self.vgpr(1);
                self.valu(Opc::VLshrrevB32, [r(dst)], [Opnd::Imm(16), o], 0);
                Ok(r(dst))
            }
            Val::D(lo, _) => Ok(lo),
            Val::T(t) if t.n == 1 => Ok(r(t)),
            Val::B(o, 0) => Ok(o),
            Val::B(o, k) => Ok(match o {
                Opnd::Imm(c) => Opnd::Imm(c >> (8 * k)),
                _ if self.is_v(o) => self.v_bin(Opc::VLshrrevB32, Opnd::Imm(8 * k as u32), o),
                _ => self.s_bin(Opc::SLshrB32, o, Opnd::Imm(8 * k as u32)),
            }),
            Val::C(_) | Val::M(_) => {
                // An i1 used as a 32-bit value: 0 or 1.
                let mask = self.mask(v)?;
                Ok(self.bool_to_int(mask, self.uni(v)))
            }
            other => Err(unsupported(format!("value {} ({other:?}) is not a 32-bit scalar", self.k.name_of(v)))),
        }
    }

    fn d(&mut self, v: ValueId) -> Result<(Opnd, Opnd), CompileError> {
        match self.get(v)? {
            Val::D(lo, hi) => Ok((lo, hi)),
            Val::T(t) if t.n == 2 => Ok((r(sub(t, 0, 1)), r(sub(t, 1, 1)))),
            other => Err(unsupported(format!("value {} ({other:?}) is not 64-bit", self.k.name_of(v)))),
        }
    }

    /// The low dword of a 64-bit value.
    fn lo_dword(&mut self, v: ValueId) -> Result<Opnd, CompileError> {
        Ok(self.d(v)?.0)
    }

    fn tuple(&mut self, v: ValueId) -> Result<VRef, CompileError> {
        match self.get(v)? {
            Val::T(t) => Ok(t),
            Val::W(o) => {
                if let Opnd::R(vr) = o {
                    if self.is_v(o) {
                        return Ok(vr);
                    }
                }
                let dst = self.vgpr(1);
                self.copy(dst, o);
                Ok(dst)
            }
            Val::H(o, hi) => {
                let lo = if hi { self.w(v)? } else { o };
                if let Opnd::R(vr) = lo {
                    if self.is_v(lo) {
                        return Ok(vr);
                    }
                }
                let dst = self.vgpr(1);
                self.copy(dst, lo);
                Ok(dst)
            }
            Val::D(lo, hi) => {
                let pair = self.pair_v(lo, hi);
                Ok(pair)
            }
            Val::B(..) => {
                let lo = self.w(v)?;
                if let Opnd::R(vr) = lo {
                    if self.is_v(lo) {
                        return Ok(vr);
                    }
                }
                let dst = self.vgpr(1);
                self.copy(dst, lo);
                Ok(dst)
            }
            other => Err(unsupported(format!("value {} ({other:?}) is not a vector", self.k.name_of(v)))),
        }
    }

    /// The halves as one contiguous register pair of `class`.
    fn pair(&mut self, lo: Opnd, hi: Opnd, class: Class) -> VRef {
        if let (Opnd::R(a), Opnd::R(b)) = (lo, hi) {
            let info = self.f.vregs[a.reg as usize];
            if a.reg == b.reg && b.off == a.off + 1 && info.class == class && (class == Class::V || a.off % 2 == 0) {
                return VRef { reg: a.reg, off: a.off, n: 2 };
            }
        }
        let dst = if class == Class::S { self.sreg(2) } else { self.vgpr(2) };
        self.copy(sub(dst, 0, 1), lo);
        self.copy(sub(dst, 1, 1), hi);
        dst
    }

    fn pair_v(&mut self, lo: Opnd, hi: Opnd) -> VRef {
        self.pair(lo, hi, Class::V)
    }

    fn pair_s(&mut self, lo: Opnd, hi: Opnd) -> VRef {
        self.pair(lo, hi, Class::S)
    }

    fn wide_operand(&mut self, lo: Opnd, hi: Opnd) -> Opnd {
        if let (Opnd::Imm(l), Opnd::Imm(h)) = (lo, hi) {
            let value = ((h as u64) << 32 | l as u64) as i64;
            if (-16..=64).contains(&value) {
                return Opnd::Imm(value as u32);
            }
        }
        let class = if self.is_v(lo) || self.is_v(hi) { Class::V } else { Class::S };
        r(self.pair(lo, hi, class))
    }

    /// A source of an opcode of form `f64` / `f64_i32`, whose immediates
    /// `legalize_valu` keeps: a constant with a zero low dword is its high
    /// dword (`Opnd::Imm`) unless that reads as an inline integer.
    fn f64_operand(&mut self, lo: Opnd, hi: Opnd) -> Opnd {
        match (lo, hi) {
            (Opnd::Imm(0), Opnd::Imm(h)) if !is_inline_int(h) => Opnd::Imm(h),
            _ => self.wide_operand(lo, hi),
        }
    }

    // ----- booleans -----

    fn scc(&mut self, v: ValueId) -> Result<(), CompileError> {
        match self.get(v)? {
            Val::C(c) => self.salu(c.op, [], [c.a, c.b]),
            Val::M(m) => self.salu(self.lm(Opc::SCmpLgU32), [], [m, Opnd::Imm(0)]),
            Val::W(o) => self.salu(Opc::SCmpLgU32, [], [o, Opnd::Imm(0)]),
            other => return Err(unsupported(format!("{other:?} is not a condition"))),
        }
        Ok(())
    }

    fn mask(&mut self, v: ValueId) -> Result<Opnd, CompileError> {
        match self.get(v)? {
            Val::M(m) => Ok(m),
            Val::C(c) => {
                self.salu(c.op, [], [c.a, c.b]);
                let dst = self.mreg();
                self.salu(self.lm(Opc::SCselectB32), [r(dst)], [Opnd::Imm(u32::MAX), Opnd::Imm(0)]);
                Ok(r(dst))
            }
            Val::W(Opnd::Imm(c)) => Ok(Opnd::Imm(if c & 1 != 0 { u32::MAX } else { 0 })),
            other => Err(unsupported(format!("{other:?} is not a boolean"))),
        }
    }

    fn bool_to_int(&mut self, mask: Opnd, uniform: bool) -> Opnd {
        if let Opnd::Imm(m) = mask {
            return Opnd::Imm((m != 0) as u32);
        }
        if uniform {
            let dst = self.sreg(1);
            self.salu(self.lm(Opc::SCmpLgU32), [], [mask, Opnd::Imm(0)]);
            self.salu(Opc::SCselectB32, [r(dst)], [Opnd::Imm(1), Opnd::Imm(0)]);
            r(dst)
        } else {
            let dst = self.vgpr(1);
            self.valu(Opc::VCndmaskB32, [r(dst)], [Opnd::Imm(0), Opnd::Imm(1), mask], 0);
            r(dst)
        }
    }

    // ----- integer helpers -----

    fn range_lt(&self, v: ValueId, bound: i64) -> bool {
        self.facts.range_of(v).is_some_and(|r| r.lo >= 0 && r.hi < bound)
    }

    fn s_bin(&mut self, op: Opc, a: Opnd, b: Opnd) -> Opnd {
        let dst = self.sreg(1);
        self.salu(op, [r(dst)], [a, b]);
        r(dst)
    }

    fn v_bin(&mut self, op: Opc, a: Opnd, b: Opnd) -> Opnd {
        let dst = self.vgpr(1);
        self.valu(op, [r(dst)], [a, b], 0);
        r(dst)
    }

    fn v3(&mut self, op: Opc, a: Opnd, b: Opnd, c: Opnd, mods: u32) -> Opnd {
        let dst = self.vgpr(1);
        self.valu(op, [r(dst)], [a, b, c], mods);
        r(dst)
    }

    /// A VALU op with a register-pair result.
    fn v64(&mut self, op: Opc, srcs: impl Into<Uses>, mods: u32) -> VRef {
        let dst = self.vgpr(2);
        self.valu(op, [r(dst)], srcs, mods);
        dst
    }

    /// 32-bit integer binary op on operands (uniform -> SALU).
    fn int_bin(&mut self, kind: OpKind, a: Opnd, b: Opnd, uniform: bool, small: bool) -> Result<Opnd, CompileError> {
        if uniform {
            let op = match kind {
                OpKind::Add => Opc::SAddI32,
                OpKind::Sub => Opc::SSubI32,
                OpKind::Mul => Opc::SMulI32,
                OpKind::And => Opc::SAndB32,
                OpKind::Or => Opc::SOrB32,
                OpKind::Xor => Opc::SXorB32,
                OpKind::Shl => Opc::SLshlB32,
                OpKind::Lshr => Opc::SLshrB32,
                OpKind::Ashr => Opc::SAshrI32,
                OpKind::Smin => Opc::SMinI32,
                OpKind::Smax => Opc::SMaxI32,
                OpKind::UmulHi => Opc::SMulHiU32,
                OpKind::SmulHi => Opc::SMulHiI32,
                other => return Err(unsupported(format!("uniform {other:?}"))),
            };
            return Ok(self.s_bin(op, a, b));
        }
        // VOP2 wants the VGPR in src1; reversed shift forms take (amount, value).
        let (op, x, y) = match kind {
            OpKind::Add => (Opc::VAddNcU32, a, b),
            OpKind::Sub => {
                if !self.is_v(b) && self.is_v(a) {
                    (Opc::VSubrevNcU32, b, a)
                } else {
                    (Opc::VSubNcU32, a, b)
                }
            }
            OpKind::Mul if small => (Opc::VMulU32U24, a, b),
            OpKind::Mul => (Opc::VMulLoU32, a, b),
            OpKind::And => (Opc::VAndB32, a, b),
            OpKind::Or => (Opc::VOrB32, a, b),
            OpKind::Xor => (Opc::VXorB32, a, b),
            OpKind::Shl => (Opc::VLshlrevB32, b, a),
            OpKind::Lshr => (Opc::VLshrrevB32, b, a),
            OpKind::Ashr => (Opc::VAshrrevI32, b, a),
            OpKind::Smin => (Opc::VMinI32, a, b),
            OpKind::Smax => (Opc::VMaxI32, a, b),
            OpKind::UmulHi if small => (Opc::VMulHiU32U24, a, b),
            OpKind::UmulHi => (Opc::VMulHiU32, a, b),
            OpKind::SmulHi => (Opc::VMulHiI32, a, b),
            other => return Err(unsupported(format!("divergent {other:?}"))),
        };
        let commutative = matches!(
            op,
            Opc::VAddNcU32 | Opc::VMulU32U24 | Opc::VAndB32 | Opc::VOrB32 | Opc::VXorB32 | Opc::VMinI32 | Opc::VMaxI32
        );
        let (x, y) = if commutative && !self.is_v(y) && self.is_v(x) { (y, x) } else { (x, y) };
        Ok(self.v_bin(op, x, y))
    }

    fn add64(&mut self, a: (Opnd, Opnd), b: (Opnd, Opnd), uniform: bool, subtract: bool) -> (Opnd, Opnd) {
        if b == (Opnd::Imm(0), Opnd::Imm(0)) {
            return a;
        }
        if uniform {
            let dst = self.sreg(2);
            let (lo_op, hi_op) = if subtract { (Opc::SSubU32, Opc::SSubbU32) } else { (Opc::SAddU32, Opc::SAddcU32) };
            self.salu(lo_op, [r(sub(dst, 0, 1))], [a.0, b.0]);
            self.salu(hi_op, [r(sub(dst, 1, 1))], [a.1, b.1]);
            return (r(sub(dst, 0, 1)), r(sub(dst, 1, 1)));
        }
        let dst = self.vgpr(2);
        let carry = self.mreg();
        let (lo_op, hi_op) = if subtract { (Opc::VSubCoU32, Opc::VSubCoCiU32) } else { (Opc::VAddCoU32, Opc::VAddCoCiU32) };
        self.valu(lo_op, [r(sub(dst, 0, 1)), r(carry)], [a.0, b.0], 0);
        self.valu(hi_op, [r(sub(dst, 1, 1)), NULL], [a.1, b.1, r(carry)], 0);
        (r(sub(dst, 0, 1)), r(sub(dst, 1, 1)))
    }

    fn mul64(&mut self, a: (Opnd, Opnd), b: (Opnd, Opnd), uniform: bool) -> (Opnd, Opnd) {
        let zero = Opnd::Imm(0);
        if uniform {
            let dst = self.sreg(2);
            self.salu(Opc::SMulI32, [r(sub(dst, 0, 1))], [a.0, b.0]);
            let hi = r(sub(dst, 1, 1));
            if a.1 == zero && b.1 == zero {
                self.salu(Opc::SMulHiU32, [hi], [a.0, b.0]);
            } else {
                let mut acc = self.s_bin(Opc::SMulHiU32, a.0, b.0);
                if b.1 != zero {
                    let c = self.s_bin(Opc::SMulI32, a.0, b.1);
                    acc = self.s_bin(Opc::SAddI32, acc, c);
                }
                if a.1 != zero {
                    let c = self.s_bin(Opc::SMulI32, a.1, b.0);
                    acc = self.s_bin(Opc::SAddI32, acc, c);
                }
                self.copy(sub(dst, 1, 1), acc);
            }
            return (r(sub(dst, 0, 1)), hi);
        }
        let dst = self.vgpr(2);
        self.valu(Opc::VMadU64U32, [r(dst), NULL], [a.0, b.0, Opnd::Imm(0)], 0);
        if a.1 == zero && b.1 == zero {
            return (r(sub(dst, 0, 1)), r(sub(dst, 1, 1)));
        }
        let mut terms = vec![r(sub(dst, 1, 1))];
        if b.1 != zero {
            terms.push(self.v_bin(Opc::VMulLoU32, a.0, b.1));
        }
        if a.1 != zero {
            terms.push(self.v_bin(Opc::VMulLoU32, a.1, b.0));
        }
        let hi = if terms.len() == 3 {
            self.v3(Opc::VAdd3U32, terms[0], terms[1], terms[2], 0)
        } else {
            self.v_bin(Opc::VAddNcU32, terms[1], terms[0])
        };
        (r(sub(dst, 0, 1)), hi)
    }

    /// `x << k` for a 64-bit value and constant `k`.
    fn shl64(&mut self, v: ValueId, x: (Opnd, Opnd), k: u32, uniform: bool, result: ValueId) -> (Opnd, Opnd) {
        if k == 0 {
            return x;
        }
        if k >= 32 {
            let lo = Opnd::Imm(0);
            let hi = if k == 32 {
                x.0
            } else if uniform {
                self.s_bin(Opc::SLshlB32, x.0, Opnd::Imm(k - 32))
            } else {
                self.v_bin(Opc::VLshlrevB32, Opnd::Imm(k - 32), x.0)
            };
            return (lo, hi);
        }
        let hi_zero = x.1 == Opnd::Imm(0);
        // Result known below 2^32: the high word is zero.
        let fits = self.facts.range_of(result).is_some_and(|r| r.lo >= 0 && r.hi < (1i64 << 32));
        let _ = v;
        if hi_zero && fits {
            let lo = if uniform {
                self.s_bin(Opc::SLshlB32, x.0, Opnd::Imm(k))
            } else {
                self.v_bin(Opc::VLshlrevB32, Opnd::Imm(k), x.0)
            };
            return (lo, Opnd::Imm(0));
        }
        if uniform {
            let src = self.pair_s(x.0, x.1);
            let dst = self.sreg(2);
            self.salu(Opc::SLshlB64, [r(dst)], [r(src), Opnd::Imm(k)]);
            return (r(sub(dst, 0, 1)), r(sub(dst, 1, 1)));
        }
        if hi_zero {
            let lo = self.v_bin(Opc::VLshlrevB32, Opnd::Imm(k), x.0);
            let hi = self.v_bin(Opc::VLshrrevB32, Opnd::Imm(32 - k), x.0);
            return (lo, hi);
        }
        let src = self.wide_operand(x.0, x.1);
        let dst = self.vgpr(2);
        self.valu(Opc::VLshlrevB64, [r(dst)], [Opnd::Imm(k), src], 0);
        (r(sub(dst, 0, 1)), r(sub(dst, 1, 1)))
    }

    /// Signed 32-bit division by a runtime value (LLVM's expansion).
    fn sdiv32(&mut self, x: Opnd, y: Opnd, x_nonneg: bool, y_nonneg: bool) -> Opnd {
        let (ax, sx) = if x_nonneg {
            (x, None)
        } else {
            let s = self.v_bin(Opc::VAshrrevI32, Opnd::Imm(31), x);
            let t = self.v_bin(Opc::VAddNcU32, x, s);
            (self.v_bin(Opc::VXorB32, t, s), Some(s))
        };
        let (ay, sy) = if y_nonneg {
            (y, None)
        } else {
            let s = self.v_bin(Opc::VAshrrevI32, Opnd::Imm(31), y);
            let t = self.v_bin(Opc::VAddNcU32, y, s);
            (self.v_bin(Opc::VXorB32, t, s), Some(s))
        };
        let q = self.udiv32(ax, ay);
        let sign = match (sx, sy) {
            (None, None) => return q,
            (Some(s), None) | (None, Some(s)) => s,
            (Some(a), Some(b)) => self.v_bin(Opc::VXorB32, a, b),
        };
        let t = self.v_bin(Opc::VXorB32, q, sign);
        self.v_bin(Opc::VSubNcU32, t, sign)
    }

    fn udiv32(&mut self, n: Opnd, d: Opnd) -> Opnd {
        let fd = self.vgpr(1);
        self.valu(Opc::VCvtF32U32, [r(fd)], [d], 0);
        let rc = self.vgpr(1);
        self.valu(Opc::VRcpIflagF32, [r(rc)], [r(fd)], 0);
        let scaled = self.v_bin(Opc::VMulF32, Opnd::Imm(0x4f7f_fffe), r(rc));
        let z0 = self.vgpr(1);
        self.valu(Opc::VCvtU32F32, [r(z0)], [scaled], 0);
        let negd = self.v_bin(Opc::VSubNcU32, Opnd::Imm(0), d);
        let t = self.v_bin(Opc::VMulLoU32, negd, r(z0));
        let zz = self.v_bin(Opc::VMulHiU32, r(z0), t);
        let z = self.v_bin(Opc::VAddNcU32, r(z0), zz);
        let mut q = self.v_bin(Opc::VMulHiU32, n, z);
        let qd = self.v_bin(Opc::VMulLoU32, q, d);
        let mut rem = self.v_bin(Opc::VSubNcU32, n, qd);
        for step in 0..2 {
            let ge = self.mreg();
            self.valu(Opc::VCmp(0x4e), [r(ge)], [rem, d], 0);
            let q1 = self.v_bin(Opc::VAddNcU32, Opnd::Imm(1), q);
            q = self.v3(Opc::VCndmaskB32, q, q1, r(ge), 0);
            if step == 0 {
                let r1 = self.v_bin(Opc::VSubNcU32, rem, d);
                rem = self.v3(Opc::VCndmaskB32, rem, r1, r(ge), 0);
            }
        }
        q
    }

    // ----- lowering -----

    fn region(&mut self, region: &Region) -> Result<(), CompileError> {
        let mut i = 0;
        while i < region.ops.len() {
            let run = region.ops[i..].iter().take_while(|op| op.kind == OpKind::KernArg).count();
            let outer = self.enter_loc(&region.ops[i]);
            let mark = (self.cur, self.f.blocks[self.cur].insts.len(), self.f.blocks.len());
            if run > 1 {
                self.kernargs(&region.ops[i..i + run]);
                i += run;
            } else {
                let op = &region.ops[i];
                match op.str_attr("dlevers") {
                    None => self.op(op)?,
                    Some(text) => self.scoped_op(op, text)?,
                }
                i += 1;
            }
            self.stamp_since(mark);
            self.cur_loc = outer;
        }
        Ok(())
    }

    /// Loads a run of kernel arguments with as few scalar loads as possible:
    /// each load covers up to 16 dwords starting at an even dword, so 64-bit
    /// arguments stay aligned pairs, and at least half of what it reads is
    /// used. Loads never read past the kernarg segment.
    fn kernargs(&mut self, ops: &[Op]) {
        for op in ops {
            if let Some(val) = self.preloaded(op) {
                self.set(op.results[0], val);
            }
        }
        let mut args: Vec<(u32, u32, ValueId)> = ops
            .iter()
            .filter(|op| !self.is_preloaded(op))
            .map(|op| {
                let v = op.results[0];
                (op.int_attr("offset").unwrap_or(0) as u32, self.k.ty(v).dwords(), v)
            })
            .collect();
        args.sort_by_key(|a| a.0);
        let limit = super::opt::kernarg_layout(self.k).1.next_multiple_of(4);
        let mut i = 0;
        while i < args.len() {
            let start = args[i].0 & !7;
            let mut take = (i + 1, (args[i].0 + 4 * args[i].1 - start).div_ceil(4).next_power_of_two());
            let mut used = args[i].1;
            for j in i + 1..args.len() {
                used += args[j].1;
                let dwords = (args[j].0 + 4 * args[j].1 - start).div_ceil(4).next_power_of_two();
                if dwords > 16 {
                    break;
                }
                if 2 * used >= dwords && start + 4 * dwords <= limit {
                    take = (j + 1, dwords);
                }
            }
            let (end, dwords) = take;
            let opc = match dwords {
                1 => Opc::SLoadB32,
                2 => Opc::SLoadB64,
                4 => Opc::SLoadB128,
                8 => Opc::SLoadB256,
                _ => Opc::SLoadB512,
            };
            let dst = self.sreg(dwords as u8);
            self.emit(MInst::new(opc, [r(dst)], [r(self.kernarg_ptr)]).with_imm(start as i64));
            for &(offset, n, v) in &args[i..end] {
                let at = ((offset - start) / 4) as u8;
                let val = if n == 1 {
                    Val::W(r(sub(dst, at, 1)))
                } else {
                    Val::D(r(sub(dst, at, 1)), r(sub(dst, at + 1, 1)))
                };
                self.set(v, val);
            }
            i = end;
        }
    }

    fn is_preloaded(&self, op: &Op) -> bool {
        op.int_attr("param").is_some_and(|p| p >= 0 && self.preload.contains_key(&(p as usize)))
    }

    /// A preloaded argument (`KernArg` of a parameter in `preload`): copies
    /// of its precolored user SGPRs, so that their fixed registers end there.
    fn preloaded(&mut self, op: &Op) -> Option<Val> {
        let index = op.int_attr("param").filter(|&p| p >= 0)? as usize;
        let fixed = *self.preload.get(&index)?;
        let copy = self.sreg(fixed.n);
        self.copy(copy, r(fixed));
        Some(if fixed.n == 1 { Val::W(r(copy)) } else { Val::D(r(sub(copy, 0, 1)), r(sub(copy, 1, 1))) })
    }

    /// Selects `op` under its lever scope `text` (`dlevers`). Only scoped ops
    /// take this extra frame: `region` recurses through `op` per nesting level.
    #[inline(never)]
    fn scoped_op(&mut self, op: &Op, text: &str) -> Result<(), CompileError> {
        let id = self.intern_scope(text);
        let prev = super::set_scope(Some(self.f.scopes[id as usize].clone()));
        let prev_id = std::mem::replace(&mut self.scope, id);
        let out = self.op(op);
        self.scope = prev_id;
        super::set_scope(prev);
        out
    }

    fn op(&mut self, op: &Op) -> Result<(), CompileError> {
        use OpKind::*;
        let res = op.results.first().copied();
        if res.is_some_and(|v| self.chains.skip.contains(&v)) {
            return Ok(());
        }
        if self.burs.is_some() && burs::select(self, op)? {
            return Ok(());
        }
        // i16 is implemented only as the 16-bit view of a scalar f16. Lever `i16vec` (PLAN decision 18): an
        // element extract or insert of an i16 vector takes the f16 path (the 16-bit half of its dword), as the
        // large-batch MoE's x-scale reads (`zext(extract(bitcast(vec<i8x2> -> vec<i16x1>)))`) need.
        // A 1-lane i16 vector that is only bitcast, splat or ANDed (the keyless-row mask of a 16-bit O store) is that
        // 16-bit view too, whatever the lever.
        let i16_vec = |v: &ValueId| matches!(self.k.ty(*v), Type::Vec(Scalar::I16, _));
        let one_lane = |v: &ValueId| !i16_vec(v) || matches!(self.k.ty(*v), Type::Vec(_, 1));
        let i16_ok = (matches!(op.kind, Extract | Insert) && super::lever("i16vec"))
            || (matches!(op.kind, Bitcast | VecSplat | VecAnd) && op.results.iter().chain(&op.operands).all(one_lane));
        if op.kind != VecBitcast && !i16_ok && (op.results.iter().any(i16_vec) || op.operands.iter().any(i16_vec)) {
            return Err(unsupported(format!("{:?} of i16 vectors", op.kind)));
        }
        match op.kind {
            Constant => {
                let v = res.expect("constant has a result");
                let konst = self.facts.konst.get(v.0 as usize).copied().flatten();
                let val = match (self.k.ty(v), konst) {
                    (Type::Scalar(Scalar::I64 | Scalar::F64), Some(super::opt::Konst::Int(x))) => {
                        Val::D(Opnd::Imm(x as u64 as u32), Opnd::Imm((x as u64 >> 32) as u32))
                    }
                    (Type::Scalar(Scalar::I1), Some(super::opt::Konst::Int(x))) => {
                        Val::M(Opnd::Imm(if x & 1 != 0 { u32::MAX } else { 0 }))
                    }
                    (_, Some(super::opt::Konst::Int(x))) => Val::W(Opnd::Imm(x as u32)),
                    (_, Some(super::opt::Konst::F32(bits))) => Val::W(Opnd::Imm(bits)),
                    _ => return Err(unsupported("constant without a folded value")),
                };
                self.set(v, val);
            }
            KernArg if self.is_preloaded(op) => {
                let v = res.expect("kernarg result");
                let val = self.preloaded(op).expect("a preloaded argument");
                self.set(v, val);
            }
            KernArg => {
                let v = res.expect("kernarg result");
                let offset = op.int_attr("offset").unwrap_or(0);
                let dwords = self.k.ty(v).dwords() as u8;
                let dst = self.sreg(dwords);
                let opc = if dwords == 1 { Opc::SLoadB32 } else { Opc::SLoadB64 };
                self.emit(MInst::new(opc, [r(dst)], [r(self.kernarg_ptr)]).with_imm(offset));
                let val = if dwords == 1 { Val::W(r(dst)) } else { Val::D(r(sub(dst, 0, 1)), r(sub(dst, 1, 1))) };
                self.set(v, val);
            }
            ThreadId => {
                if !matches!(op.str_attr("axis"), None | Some("x")) {
                    return Err(unsupported("only gpu.thread_id x is supported"));
                }
                self.set(res.unwrap(), Val::W(r(self.tid)));
            }
            BlockId => {
                let axis = match op.str_attr("axis") {
                    None | Some("x") => 0,
                    Some("y") => 1,
                    _ => 2,
                };
                let reg = self.bid[axis].expect("block id axis enabled");
                self.set(res.unwrap(), Val::W(r(reg)));
            }
            SmemAlloc => {
                let v = res.unwrap();
                let offset = *self.lds.get(&v).unwrap_or(&0);
                self.set(v, Val::L(offset));
            }
            Or if self.packs.contains_key(&res.unwrap()) => self.pack_op(op)?,
            Add | Sub | Mul | And | Or | Xor | Shl | Lshr | Ashr | Smin | Smax | UmulHi | SmulHi => self.int_op(op)?,
            Div => self.div_op(op)?,
            Mod if *self.k.ty(op.results[0]) == Type::Scalar(Scalar::I64) => self.div64_op(op)?,
            Mod => return Err(unsupported("arith.mod survived the optimizer")),
            Cmp => self.cmp_op(op)?,
            Fcmp if matches!(*self.k.ty(op.operands[0]), Type::Scalar(Scalar::F64 | Scalar::BF16)) => {
                return Err(unsupported(format!("fcmp of {:?}", self.k.ty(op.operands[0]))));
            }
            Fcmp => {
                let pred = match op.str_attr("pred").unwrap_or("olt") {
                    "oeq" => 0x12,
                    "olt" => 0x11,
                    "ole" => 0x13,
                    "ogt" => 0x14,
                    "oge" => 0x16,
                    "one" => 0x15,
                    "une" => 0x1d,
                    // W15 PORT K2-moe: the unordered / ordered predicates (VOPC f32 codes 0x17-0x1e; a NaN test
                    // `fcmp uno x, x` is v_cmp_u_f32, as LLVM selects it). A refusal here was a direct-compiler
                    // defect: ATOM's NaN-propagating max / min (stage_moe nan=prop) uses `uno`.
                    "ord" => 0x17,
                    "uno" => 0x18,
                    "ult" => 0x19,
                    "ueq" => 0x1a,
                    "ule" => 0x1b,
                    "ugt" => 0x1c,
                    "uge" => 0x1e,
                    other => return Err(unsupported(format!("fcmp predicate {other}"))),
                };
                let a = self.w(op.operands[0])?;
                let b = self.w(op.operands[1])?;
                let dst = self.mreg();
                self.valu(Opc::VCmp(pred), [r(dst)], [a, b], 0);
                self.set(res.unwrap(), Val::M(r(dst)));
            }
            Select => self.select_op(op)?,
            Zext | Sext | Trunc | Bitcast => self.convert_op(op)?,
            GlobalPtrAdd => {
                let v = res.unwrap();
                let ptr = self.d(op.operands[0])?;
                let off_ty = self.k.ty(op.operands[1]).clone();
                // An i32 byte offset is unsigned, as in the LLVM lowering.
                let off = if off_ty == Type::Scalar(Scalar::I64) {
                    self.d(op.operands[1])?
                } else {
                    (self.w(op.operands[1])?, Opnd::Imm(0))
                };
                let (lo, hi) = self.add64(ptr, off, self.uni(v), false);
                self.set(v, Val::D(lo, hi));
            }
            Fadd | Fsub | Fmul | Fmax | Fmin | Fma if *self.k.ty(res.unwrap()) == Type::Scalar(Scalar::F64) => self.f64_op(op)?,
            Fadd | Fsub | Fmul | Fma if matches!(self.k.ty(res.unwrap()), Type::Vec(..)) => self.vec_arith(op)?,
            Fadd | Fsub | Fmul if self.t.target == Target::Gfx950 && *self.k.ty(res.unwrap()) == Type::Scalar(Scalar::F16) => {
                self.f16_scalar(op)?
            }
            Fadd | Fsub | Fmul | Fmax | Fma if *self.k.ty(res.unwrap()) != Type::Scalar(Scalar::F32) => {
                return Err(unsupported(format!("{:?} of {:?}", op.kind, self.k.ty(res.unwrap()))));
            }
            Fadd | Fsub | Fmul | Fmax => {
                let (a, b) = if op.kind == Fmax {
                    (self.max_source(op.operands[0])?, self.max_source(op.operands[1])?)
                } else {
                    (self.w(op.operands[0])?, self.w(op.operands[1])?)
                };
                let opc = match op.kind {
                    Fadd => Opc::VAddF32,
                    Fsub => Opc::VSubF32,
                    Fmul => Opc::VMulF32,
                    _ => Opc::VMaxF32,
                };
                let (a, b) = if opc != Opc::VSubF32 && !self.is_v(b) && self.is_v(a) { (b, a) } else { (a, b) };
                let opc = if opc == Opc::VSubF32 && !self.is_v(b) && self.is_v(a) { Opc::VSubrevF32 } else { opc };
                let (a, b) = if opc == Opc::VSubrevF32 { (b, a) } else { (a, b) };
                let out = self.v_bin(opc, a, b);
                self.set(res.unwrap(), Val::W(out));
            }
            Fma => {
                let mut mods = 0;
                let mut srcs = [Opnd::Imm(0); 3];
                for (i, s) in srcs.iter_mut().enumerate() {
                    let v = op.operands[i];
                    *s = match self.fneg_fma.get(&v) {
                        Some(&x) => {
                            mods |= M_NEG0 << i;
                            self.w(x)?
                        }
                        None => self.w(v)?,
                    };
                }
                let out = self.v3(Opc::VFmaF32, srcs[0], srcs[1], srcs[2], mods);
                self.set(res.unwrap(), Val::W(out));
            }
            CastToF32 if self.k.ty(op.operands[0]).elem() == Scalar::BF16 => {
                let (src, hi) = self.half(op.operands[0])?;
                let out = self.bf16_to_f32(src, hi);
                self.set(res.unwrap(), Val::W(out));
            }
            CastF32To | TruncF32ToBf16 if self.k.ty(res.unwrap()).elem() == Scalar::BF16 => {
                let x = self.w(op.operands[0])?;
                let (out, hi) = self.f32_to_bf16(x);
                self.set(res.unwrap(), Val::H(out, hi));
            }
            CastToF32 => {
                let (src, hi) = match self.get(op.operands[0])? {
                    Val::H(o, hi) => (o, hi),
                    Val::W(o) => (o, false),
                    other => return Err(unsupported(format!("cast_to_f32 of {other:?}"))),
                };
                let src = self.to_v(src);
                let dst = self.vgpr(1);
                self.valu(Opc::VCvtF32F16, [r(dst)], [src], if hi { M_OPSEL_SRC0 } else { 0 });
                self.set(res.unwrap(), Val::W(r(dst)));
            }
            CastF32To | TruncF32ToF16 if self.scalar_mix.contains_key(&res.unwrap()) => self.scalar_trunc_mix(op)?,
            CastF32To => {
                if op.str_attr("target") != Some("f16") {
                    return Err(unsupported("cast_f32_to only supports f16"));
                }
                let src = self.w(op.operands[0])?;
                let dst = self.vgpr(1);
                self.valu(Opc::VCvtF16F32, [r(dst)], [src], 0);
                self.set(res.unwrap(), Val::H(r(dst), false));
            }
            Exp2 => {
                let x = self.w(op.operands[0])?;
                let m = self.mreg();
                self.valu(Opc::VCmp(0x14), [r(m)], [Opnd::Imm(0xc2fc_0000), x], 0);
                let t = self.v3(Opc::VCndmaskB32, Opnd::Imm(0), Opnd::Imm(0x4280_0000), r(m), 0);
                let x2 = self.v_bin(Opc::VAddF32, x, t);
                let s = self.v3(Opc::VCndmaskB32, Opnd::Imm(0), Opnd::Imm(0xffff_ffc0), r(m), 0);
                let e = self.vgpr(1);
                self.valu(Opc::VExpF32, [r(e)], [x2], 0);
                let out = self.v_bin(Opc::VLdexpF32, r(e), s);
                self.set(res.unwrap(), Val::W(out));
            }
            Log2 => {
                let x = self.w(op.operands[0])?;
                let m = self.mreg();
                self.valu(Opc::VCmp(0x14), [r(m)], [Opnd::Imm(0x0080_0000), x], 0);
                let s = self.v3(Opc::VCndmaskB32, Opnd::Imm(0), Opnd::Imm(32), r(m), 0);
                let o = self.v3(Opc::VCndmaskB32, Opnd::Imm(0), Opnd::Imm(0x4200_0000), r(m), 0);
                let xs = self.v_bin(Opc::VLdexpF32, x, s);
                let l = self.vgpr(1);
                self.valu(Opc::VLogF32, [r(l)], [xs], 0);
                let out = self.v_bin(Opc::VSubF32, r(l), o);
                self.set(res.unwrap(), Val::W(out));
            }
            Rcp => {
                let x = self.w(op.operands[0])?;
                let x = self.to_v(x);
                let one = Opnd::Imm(0x3f80_0000);
                let den = self.vgpr(1);
                self.valu(Opc::VDivScaleF32, [r(den), NULL], [x, x, one], 0);
                let num = self.vgpr(1);
                let flag = self.mreg();
                self.valu(Opc::VDivScaleF32, [r(num), r(flag)], [one, x, one], 0);
                let rc = self.vgpr(1);
                self.valu(Opc::VRcpF32, [r(rc)], [r(den)], 0);
                let t = self.v3(Opc::VFmaF32, r(den), r(rc), one, M_NEG0);
                let r2 = self.v3(Opc::VFmaF32, t, r(rc), r(rc), 0);
                let q = self.v_bin(Opc::VMulF32, r(num), r2);
                let e = self.v3(Opc::VFmaF32, r(den), q, r(num), M_NEG0);
                let q2 = self.v3(Opc::VFmaF32, e, r2, q, 0);
                let e2 = self.v3(Opc::VFmaF32, r(den), q2, r(num), M_NEG0);
                self.emit(MInst::new(self.lm(Opc::SMovB32), [self.vcc()], [r(flag)]));
                let fm = self.v3(Opc::VDivFmasF32, e2, r2, q2, 0);
                let out = self.v3(Opc::VDivFixupF32, fm, x, one, 0);
                self.set(res.unwrap(), Val::W(out));
            }
            Extract => {
                let v = res.unwrap();
                let index = op.int_attr("index").unwrap_or(0) as u8;
                let src = self.get(op.operands[0])?;
                let elem = self.k.ty(op.operands[0]).elem();
                let val = match (src, elem) {
                    (Val::T(t), e) if e.is_half() => Val::H(r(sub(t, index / 2, 1)), index % 2 == 1),
                    (Val::T(t), e) if e.is_byte() => Val::B(r(sub(t, index / 4, 1)), index % 4),
                    (Val::T(t), Scalar::F64 | Scalar::I64) => Val::D(r(sub(t, 2 * index, 1)), r(sub(t, 2 * index + 1, 1))),
                    // A pair seen as two 32-bit elements (an f64 bitcast to vec<i32x2>).
                    (Val::D(lo, hi), Scalar::I32 | Scalar::F32) if index < 2 => Val::W(if index == 0 { lo } else { hi }),
                    (Val::T(t), _) => Val::W(r(sub(t, index, 1))),
                    (other, _) => {
                        if index == 0 {
                            other
                        } else {
                            return Err(unsupported("extract from a non-tuple"));
                        }
                    }
                };
                self.set(v, val);
            }
            Insert => {
                let v = res.unwrap();
                let index = op.int_attr("index").unwrap_or(0) as u8;
                if self.k.ty(v).elem().is_byte() {
                    let src = self.tuple(op.operands[0])?;
                    let (d, lane) = (index / 4, index % 4);
                    if d >= src.n {
                        return Err(unsupported(format!("insert at {index} into {} bytes", 4 * src.n)));
                    }
                    let elem = self.byte(op.operands[1])?;
                    let dst = self.vgpr(src.n);
                    for i in (0..src.n).filter(|&i| i != d) {
                        self.copy(sub(dst, i, 1), r(sub(src, i, 1)));
                    }
                    let old = r(sub(src, d, 1));
                    let bytes: Vec<(Opnd, u8)> = (0..4).map(|j| if j == lane { elem } else { (old, j) }).collect();
                    self.pack_bytes(sub(dst, d, 1), &bytes);
                    self.set(v, Val::T(dst));
                    return Ok(());
                }
                if self.k.ty(v).elem().is_half() {
                    let dwords = self.k.ty(v).dwords() as u8;
                    if let Some(&(smem, addr, first, align)) = self.chains.lds.get(&v) {
                        let dst = self.vgpr(dwords);
                        let (a, offset) = self.lds_addr(smem, addr, first)?;
                        let mut done = 0u8;
                        while done < dwords {
                            let left = dwords - done;
                            let (opc, n) = match () {
                                _ if align >= 16 && left >= 4 => (Opc::DsLoadB128, 4),
                                _ if align >= 8 && left >= 2 => (Opc::DsLoadB64, 2),
                                _ => (Opc::DsLoadB32, 1),
                            };
                            self.emit(MInst::new(opc, [r(sub(dst, done, n))], [a]).with_imm(offset + 4 * done as i64));
                            done += n;
                        }
                        self.set(v, Val::T(dst));
                        return Ok(());
                    }
                    let src = if self.chains.undef_src.contains(&v) {
                        let t = self.vgpr(dwords);
                        self.emit(MInst::new(Opc::ImplicitDef, [r(t)], []));
                        t
                    } else {
                        self.tuple(op.operands[0])?
                    };
                    let d = index / 2;
                    if let Some(load) = self.deferred.remove(&op.operands[1]) {
                        let (mut uses, mods, offset, d16, mem) = match load {
                            Deferred::Global(uses, mods, offset, mem) => (uses, mods, offset, [Opc::GLoadD16B16, Opc::GLoadD16HiB16], mem),
                            Deferred::Buffer(uses, offset, mem) => (uses, 0, offset, [Opc::BufLoadD16B16, Opc::BufLoadD16HiB16], mem),
                            Deferred::Lds(..) => return Err(unsupported("LDS gather into a vector insert")),
                        };
                        let dst = self.vgpr(src.n);
                        for i in 0..src.n {
                            self.copy(sub(dst, i, 1), r(sub(src, i, 1)));
                        }
                        let part = r(sub(dst, d, 1));
                        let opc = d16[index as usize % 2];
                        uses.push(part);
                        self.emit(MInst::new(opc, [part], uses).with_imm(offset).with_mods(mods).with_mem(mem));
                        self.set(v, Val::T(dst));
                        return Ok(());
                    }
                    let elem = self.half(op.operands[1])?;
                    let dst = self.vgpr(src.n);
                    for i in 0..src.n {
                        if i != d {
                            self.copy(sub(dst, i, 1), r(sub(src, i, 1)));
                        }
                    }
                    let old = r(sub(src, d, 1));
                    if index % 2 == 0 {
                        self.pack_halves(sub(dst, d, 1), elem, (old, true));
                    } else {
                        self.pack_halves(sub(dst, d, 1), (old, false), elem);
                    }
                    self.set(v, Val::T(dst));
                    return Ok(());
                }
                let src = self.tuple(op.operands[0])?;
                let elem = self.w(op.operands[1])?;
                let dst = self.vgpr(src.n);
                for i in 0..src.n {
                    if i != index {
                        self.copy(sub(dst, i, 1), r(sub(src, i, 1)));
                    }
                }
                self.copy(sub(dst, index, 1), elem);
                self.set(v, Val::T(dst));
            }
            Pack if matches!(self.k.ty(res.unwrap()).elem(), Scalar::F64 | Scalar::I64) => {
                let v = res.unwrap();
                let dst = self.vgpr(2 * op.operands.len() as u8);
                for (i, &e) in op.operands.iter().enumerate() {
                    let (lo, hi) = self.d(e)?;
                    self.copy(sub(dst, 2 * i as u8, 1), lo);
                    self.copy(sub(dst, 2 * i as u8 + 1, 1), hi);
                }
                self.set(v, Val::T(dst));
            }
            Pack if self.k.ty(res.unwrap()).elem().is_byte() => {
                let v = res.unwrap();
                let n = op.operands.len();
                let dst = self.vgpr(n.div_ceil(4) as u8);
                for d in 0..n.div_ceil(4) {
                    let mut bytes = Vec::new();
                    for &e in &op.operands[4 * d..n.min(4 * d + 4)] {
                        bytes.push(self.byte(e)?);
                    }
                    self.pack_bytes(sub(dst, d as u8, 1), &bytes);
                }
                self.set(v, Val::T(dst));
            }
            Pack => {
                let v = res.unwrap();
                let ty = self.k.ty(v).clone();
                if ty.elem().is_half() {
                    let n = op.operands.len();
                    let dwords = n.div_ceil(2) as u8;
                    let dst = self.vgpr(dwords);
                    for i in 0..dwords as usize {
                        let lo = self.half(op.operands[2 * i])?;
                        let hi = if 2 * i + 1 < n { self.half(op.operands[2 * i + 1])? } else { (Opnd::Imm(0), false) };
                        self.pack_halves(sub(dst, i as u8, 1), lo, hi);
                    }
                    self.set(v, Val::T(dst));
                } else {
                    let dst = self.vgpr(op.operands.len() as u8);
                    for (i, &e) in op.operands.iter().enumerate() {
                        let o = self.w(e)?;
                        self.copy(sub(dst, i as u8, 1), o);
                    }
                    self.set(v, Val::T(dst));
                }
            }
            Concat => {
                let v = res.unwrap();
                if self.gathers.contains(&op.operands[0]) {
                    let (Some(Deferred::Lds(lo, lo_offset)), Some(Deferred::Lds(hi, hi_offset))) =
                        (self.deferred.remove(&op.operands[0]), self.deferred.remove(&op.operands[1]))
                    else {
                        return Err(unsupported("LDS gather pair without both loads"));
                    };
                    let dst = self.vgpr(1);
                    self.emit(MInst::new(Opc::DsLoadU16, [r(dst)], [lo]).with_imm(lo_offset));
                    self.emit(MInst::new(Opc::DsLoadU16D16Hi, [r(dst)], [hi, r(dst)]).with_imm(hi_offset));
                    self.set(v, Val::T(dst));
                    return Ok(());
                }
                let first_len = match self.k.ty(op.operands[0]) {
                    Type::Vec(_, n) => *n,
                    _ => 1,
                };
                if self.k.ty(v).elem().is_half() && first_len % 2 == 1 {
                    let mut halves = self.f16_elems(op.operands[0])?;
                    halves.extend(self.f16_elems(op.operands[1])?);
                    let dwords = halves.len().div_ceil(2) as u8;
                    let dst = self.vgpr(dwords);
                    for i in 0..dwords as usize {
                        let hi = halves.get(2 * i + 1).copied().unwrap_or((Opnd::Imm(0), false));
                        self.pack_halves(sub(dst, i as u8, 1), halves[2 * i], hi);
                    }
                    self.set(v, Val::T(dst));
                    return Ok(());
                }
                let a = self.tuple(op.operands[0])?;
                let b = self.tuple(op.operands[1])?;
                let dst = self.vgpr(a.n + b.n);
                self.copy(sub(dst, 0, a.n), r(a));
                self.copy(sub(dst, a.n, b.n), r(b));
                self.set(v, Val::T(dst));
            }
            ConstantVec => {
                let v = res.unwrap();
                let ty = self.k.ty(v).clone();
                let fill = op.float_attr("fill").unwrap_or(0.0);
                let bits = match ty.elem() {
                    Scalar::F32 => (fill as f32).to_bits(),
                    Scalar::I32 => fill as i64 as u32,
                    Scalar::F16 => {
                        let h = f32_to_f16_bits(fill as f32) as u32;
                        h | h << 16
                    }
                    Scalar::BF16 => {
                        let h = f32_to_bf16_bits(fill as f32) as u32;
                        h | h << 16
                    }
                    Scalar::I8 => (fill as i64 as u8 as u32) * 0x0101_0101,
                    // fp8 and bf8 zero vectors (the MFMA fragments gfx950 kernels start from).
                    Scalar::FP8E4M3 | Scalar::BF8E5M2 if self.t.target == Target::Gfx950 && fill.to_bits() == 0 => 0,
                    _ => return Err(unsupported("constant_vec element type")),
                };
                let n = ty.dwords() as u8;
                let dst = self.vgpr(n);
                for i in 0..n {
                    self.copy(sub(dst, i, 1), Opnd::Imm(bits));
                }
                if self.k.passes.acc_init_keep {
                    self.const_vecs.insert(dst.reg, (self.cur, self.f.blocks[self.cur].insts.len()));
                }
                self.set(v, Val::T(dst));
            }
            TruncF32To if self.k.ty(res.unwrap()).elem() == Scalar::BF16 => {
                let v = res.unwrap();
                let src = self.tuple(op.operands[0])?;
                let n = src.n;
                let dst = self.vgpr(n.div_ceil(2));
                for i in 0..n.div_ceil(2) {
                    let lo = self.f32_to_bf16(r(sub(src, 2 * i, 1)));
                    let hi = if 2 * i + 1 < n { self.f32_to_bf16(r(sub(src, 2 * i + 1, 1))) } else { (Opnd::Imm(0), false) };
                    self.pack_halves(sub(dst, i, 1), lo, hi);
                }
                self.set(v, Val::T(dst));
            }
            TruncF32To if self.trunc_mul.contains_key(&res.unwrap()) => self.trunc_mix(op)?,
            TruncF32To => {
                let v = res.unwrap();
                let src = self.tuple(op.operands[0])?;
                let n = src.n;
                let dwords = n.div_ceil(2);
                let dst = self.vgpr(dwords);
                for i in 0..dwords {
                    let lo = r(sub(src, 2 * i, 1));
                    let hi = if 2 * i + 1 < n { r(sub(src, 2 * i + 1, 1)) } else { Opnd::Imm(0) };
                    self.emit(MInst::new(Opc::PackF16, [r(sub(dst, i, 1))], [lo, hi]));
                }
                self.set(v, Val::T(dst));
            }
            GLoad => self.gload(op)?,
            GStore => self.gstore(op)?,
            GAtomicAddF32 => {
                let (value, address) = op.operands.split_last().expect("atomic has a value");
                let data = self.w(*value)?;
                let data = self.to_v(data);
                let (vaddr, mods) = self.global_addr(address)?;
                let offset = op.int_attr("offset").unwrap_or(0);
                let mut uses = vaddr;
                uses.push(data);
                let mem = super::alias::op_tag(&self.mem_tags, op);
                self.emit(MInst::new(Opc::GAtomicAddF32, [], uses).with_imm(offset).with_mods(mods).with_mem(mem));
            }
            // gfx950 tags each LDS access with the bytes it may touch, which
            // the waitcnt pass reads against the LDS DMA loads in flight.
            LLoad | LStore | LAtomicAdd if self.t.target == Target::Gfx950 => {
                let (block, from) = (self.cur, self.f.blocks[self.cur].insts.len());
                match op.kind {
                    LLoad => self.lload(op)?,
                    LStore => self.lstore(op)?,
                    _ => self.lds_atomic_add(op)?,
                }
                let tag = self.lds_tag(op.operands[0]);
                crate::target::gfx9::lds_dma::tag_from(&mut self.f, block, from, tag);
                self.mark_manual(op.operands[0], block, from);
            }
            SmemAddrOf | SmemPtrAdd | BufferLoadLds | GlobalLoadLds if self.t.target == Target::Gfx1151 => {
                let name = match op.kind {
                    SmemAddrOf => "tile.smem_addr_of",
                    SmemPtrAdd => "tile.smem_ptr_add",
                    _ => "an LDS DMA load",
                };
                return Err(unsupported(format!("{name} on gfx1151")));
            }
            SmemAddrOf => self.smem_addr_of(op)?,
            SmemPtrAdd => self.smem_ptr_add(op)?,
            BufferLoadLds => self.buffer_load_lds(op)?,
            GlobalLoadLds => self.global_load_lds(op)?,
            LdsReadTr if self.t.target == Target::Gfx950 => {
                let (block, from) = (self.cur, self.f.blocks[self.cur].insts.len());
                self.lds_read_tr(op)?;
                let tag = self.lds_tag(op.operands[0]);
                crate::target::gfx9::lds_dma::tag_from(&mut self.f, block, from, tag);
                self.mark_manual(op.operands[0], block, from);
            }
            LdsReadTr => return Err(unsupported("a transposing LDS read on gfx1151")),
            DsReadTr16 | DsReadTr8 => return Err(unsupported("a transposing LDS read before address legalization")),
            Permlane32Swap | ReadLane if self.t.target == Target::Gfx1151 => {
                let name = if op.kind == ReadLane { "tile.readlane" } else { "tile.permlane32_swap" };
                return Err(unsupported(format!("{name} on gfx1151")));
            }
            Permlane32Swap => {
                let (a, b) = (self.w(op.operands[0])?, self.w(op.operands[1])?);
                let (x, y) = (self.vgpr(1), self.vgpr(1));
                self.copy(x, a);
                self.copy(y, b);
                self.emit(MInst::new(crate::target::gfx9::lanes::permlane32_swap(), [r(x), r(y)], [r(x), r(y)]));
                self.set(op.results[0], Val::W(r(x)));
                self.set(op.results[1], Val::W(r(y)));
            }
            ReadLane => self.readlane(op)?,
            WriteLane => self.writelane(op)?,
            BytePerm => {
                let (a, b) = (self.w(op.operands[0])?, self.w(op.operands[1])?);
                let sel = Opnd::Imm(op.int_attr("sel").unwrap_or(0) as u32);
                let out = self.v3(Opc::VPermB32, a, b, sel, 0);
                self.set(op.results[0], Val::W(out));
            }
            GlobalLoadAtomic | GlobalStoreAtomic if self.t.target == Target::Gfx950 => self.global_atomic(op)?,
            CvtFp8ToF32 | CvtBf8ToF32 | CvtPkF32Fp8 | CvtPkF32Bf8 | CvtF32ToFp8 | CvtF32ToBf8 | CvtPkFp8F32 | CvtPkBf8F32 => {
                use crate::target::gfx9::fp8::{self, Cvt};
                if self.t.target == Target::Gfx1151 {
                    return Err(unsupported("an fp8 or bf8 conversion on gfx1151"));
                }
                let bf8 = matches!(op.kind, CvtBf8ToF32 | CvtPkF32Bf8 | CvtF32ToBf8 | CvtPkBf8F32);
                let (cvt, srcs) = match op.kind {
                    CvtPkFp8F32 | CvtPkBf8F32 => {
                        let t = self.tuple(op.operands[0])?;
                        (Cvt::PkFromF32, (0..4u8).map(|k| r(sub(t, k, 1))).collect::<Vec<_>>())
                    }
                    CvtFp8ToF32 | CvtBf8ToF32 => (Cvt::ToF32, vec![self.w(op.operands[0])?]),
                    CvtPkF32Fp8 | CvtPkF32Bf8 => (Cvt::PkToF32, vec![self.w(op.operands[0])?]),
                    _ => (Cvt::FromF32, vec![self.w(op.operands[0])?]),
                };
                let d = fp8::select(&mut self.f, self.cur, cvt, bf8, &srcs)?;
                let val = match cvt {
                    Cvt::ToF32 => Val::W(r(d)),
                    Cvt::FromF32 => Val::B(r(d), 0),
                    _ => Val::T(d),
                };
                self.set(op.results[0], val);
            }
            LLoad => self.lload(op)?,
            LStore => self.lstore(op)?,
            BufferRsrc => {
                let v = res.unwrap();
                if !self.uni(v) {
                    return Err(unsupported("divergent buffer resource"));
                }
                let (lo, hi) = self.d(op.operands[0])?;
                let size = match self.get(op.operands[1])? {
                    Val::D(lo, _) => lo,
                    _ => self.w(op.operands[1])?,
                };
                let dst = self.sreg(4);
                self.copy(sub(dst, 0, 1), lo);
                self.salu(Opc::SAndB32, [r(sub(dst, 1, 1))], [hi, Opnd::Imm(0xffff)]);
                self.copy(sub(dst, 2, 1), size);
                self.copy(sub(dst, 3, 1), Opnd::Imm(0x3101_4000));
                self.set(v, Val::T(dst));
            }
            BufferLoadVec => {
                let v = res.unwrap();
                let rsrc = self.tuple(op.operands[0])?;
                let voff = self.w(op.operands[1])?;
                let voff = self.to_v(voff);
                let soff = self.soffset(op.operands[2])?;
                let dwords = op.int_attr("dwords").unwrap_or(4) as u8;
                let opc = match dwords {
                    1 => Opc::BufLoadB32,
                    2 => Opc::BufLoadB64,
                    4 => Opc::BufLoadB128,
                    other => return Err(unsupported(format!("buffer load of {other} dwords"))),
                };
                let dst = self.vgpr(dwords);
                let offset = op.int_attr("offset").unwrap_or(0);
                let mem = super::alias::op_tag(&self.mem_tags, op);
                self.emit(MInst::new(opc, [r(dst)], [voff, r(rsrc), soff]).with_imm(offset).with_mem(mem));
                self.set(v, Val::T(dst));
            }
            BufferStoreVecF16 => {
                // a vector of 2 bytes in all (one bf16 / f16 / i16) is a 16-bit store, not a dword one (the tuple
                // of such a value is one register: storing it whole would write 2 bytes past the element)
                let bytes = match self.k.ty(op.operands[3]) {
                    Type::Vec(e, n) => e.bytes() * n,
                    other => other.elem().bytes(),
                };
                if bytes < 4 {
                    if bytes != 2 {
                        return Err(unsupported(format!("buffer store of {bytes} bytes")));
                    }
                    return self.buffer_store(op);
                }
                let rsrc = self.tuple(op.operands[0])?;
                let voff = self.w(op.operands[1])?;
                let voff = self.to_v(voff);
                let soff = self.soffset(op.operands[2])?;
                let data = self.tuple(op.operands[3])?;
                let opc = match data.n {
                    1 => Opc::BufStoreB32,
                    2 => Opc::BufStoreB64,
                    4 => Opc::BufStoreB128,
                    other => return Err(unsupported(format!("buffer store of {other} dwords"))),
                };
                let offset = op.int_attr("offset").unwrap_or(0);
                let mem = super::alias::op_tag(&self.mem_tags, op);
                // the IR's cache policy (rocKE aux: sc0 1, nt 2, sc1 16), as the LLVM lowering passes it
                let mods = cache_policy_mods(op.int_attr("cachepolicy").unwrap_or(0));
                self.emit(MInst::new(opc, [], [r(data), voff, r(rsrc), soff]).with_imm(offset).with_mem(mem).with_mods(mods));
            }
            DsSwizzleXor => {
                let mask = op.int_attr("xor_mask").unwrap_or(0);
                let x = self.w(op.operands[0])?;
                let x = self.to_v(x);
                let dst = self.vgpr(1);
                self.emit(MInst::new(Opc::DsSwizzleB32, [r(dst)], [x]).with_imm((mask << 10) | 0x1f));
                self.set(res.unwrap(), Val::W(r(dst)));
            }
            BufferLoadScalar => self.buffer_load(op)?,
            BufferStoreScalar => self.buffer_store(op)?,
            Mma if self.t.target == Target::Gfx950 => {
                let (a, b, c) = (self.tuple(op.operands[0])?, self.tuple(op.operands[1])?, self.tuple(op.operands[2])?);
                let scales = match op.operands.len() {
                    5 => Some((self.w(op.operands[3])?, self.w(op.operands[4])?)),
                    _ => None,
                };
                // The bytes of the A and B scales a block-scaled MFMA reads.
                let scale_sel = match op.attr("scale_sel") {
                    None => None,
                    Some(super::ast::Attr::List(v)) => match v.as_slice() {
                        [super::ast::Attr::Int(sa), super::ast::Attr::Int(sb)] => Some((*sa, *sb)),
                        _ => return Err(unsupported(format!("tile.mma scale_sel {v:?}: two byte indices"))),
                    },
                    Some(other) => return Err(unsupported(format!("tile.mma scale_sel {other:?}: two byte indices"))),
                };
                use crate::target::gfx9::mfma;
                let op_id = op.str_attr("op_id").unwrap_or("");
                // The MX op names its A and B formats in attributes.
                let atom = match op_id {
                    mfma::MX_16X16X128 => {
                        let format = |key: &str| match op.attr(key) {
                            None => Some(None),
                            Some(super::ast::Attr::Str(f)) => Some(Some(&**f)),
                            Some(_) => None,
                        };
                        let atom = match (format("a_format"), format("b_format")) {
                            (Some(fa), Some(fb)) => mfma::mx_atom(fa, fb),
                            _ => None,
                        };
                        let (fa, fb) = (op.attr("a_format"), op.attr("b_format"));
                        Some(atom.ok_or_else(|| unsupported(format!("tile.mma {op_id}: formats {fa:?} and {fb:?}")))?)
                    }
                    _ => None,
                };
                let op_id = atom.as_deref().unwrap_or(op_id);
                let d = mfma::select(&mut self.f, self.cur, op_id, a, b, c, scales, scale_sel)?;
                self.set(op.results[0], Val::T(d));
            }
            Mma if op.str_attr("op_id") == Some("wmma_f32_16x16x16_bf16") => {
                self.wmma(op, Opc::VWmmaF32Bf16, Opc::VWmmaF32Bf16Early, 0)?;
            }
            // Signed A and B (neg_lo:[1,1,0]), no clamp, as the LLVM lowering
            // calls the intrinsic.
            Mma if op.str_attr("op_id") == Some("wmma_i32_16x16x16_iu8") => {
                self.wmma(op, Opc::VWmmaI32Iu8, Opc::VWmmaI32Iu8Early, M_NEG0 | M_NEG1)?;
            }
            Mma if op.str_attr("op_id") == Some("wmma_i32_16x16x16_iu4") => {
                self.wmma(op, Opc::VWmmaI32Iu4, Opc::VWmmaI32Iu4Early, M_NEG0 | M_NEG1)?;
            }
            CvtF32ToI8Sat => {
                let x = self.w(op.operands[0])?;
                let rounded = self.vgpr(1);
                self.valu(Opc::VRndneF32, [r(rounded)], [x], 0);
                let whole = self.vgpr(1);
                self.valu(Opc::VCvtI32F32, [r(whole)], [r(rounded)], 0);
                let clamped = self.v3(Opc::VMed3I32, r(whole), Opnd::Imm(-128i32 as u32), Opnd::Imm(127), 0);
                self.set(res.unwrap(), Val::B(clamped, 0));
            }
            Mma => {
                if op.str_attr("op_id") != Some("wmma_f32_16x16x16_f16") {
                    return Err(unsupported(format!("tile.mma {:?}", op.str_attr("op_id"))));
                }
                let a = self.tuple(op.operands[0])?;
                let b = self.tuple(op.operands[1])?;
                let c = self.tuple(op.operands[2])?;
                let d = self.vgpr(8);
                // Accumulate in place when this is C's last use, so the copy
                // coalesces away; otherwise write a fresh D, which must not
                // overlap any source.
                if self.uses[op.operands[2].0 as usize] == 1 {
                    self.copy(d, r(c));
                    self.emit(MInst::new(Opc::VWmmaF32F16, [r(d)], [r(a), r(b), r(d)]));
                } else {
                    self.emit(MInst::new(Opc::VWmmaF32F16Early, [r(d)], [r(a), r(b), r(c)]));
                }
                self.set(res.unwrap(), Val::T(d));
            }
            // `tile.sync` waits for every counter, `sync_lds_only` for LDS
            // only and `s_barrier_bare` for nothing; a "workgroup" fence adds
            // the release and acquire fences around the barrier, as the LLVM
            // lowering writes them. One wave needs neither.
            Sync | SyncLdsOnly | BarrierBare => {
                if !self.single_wave {
                    let fenced = op.str_attr("fence") == Some("workgroup");
                    if fenced {
                        self.memory_fence("workgroup", false)?;
                    }
                    let barrier = match op.kind {
                        Sync => Opc::SBarrier,
                        SyncLdsOnly => Opc::SBarrierLds,
                        _ => Opc::SBarrierBare,
                    };
                    self.emit(MInst::new(barrier, [], []));
                    if fenced {
                        self.memory_fence("workgroup", true)?;
                    }
                }
            }
            ReadFirstLane => {
                let v = res.unwrap();
                if matches!(self.k.ty(op.operands[0]), Type::Scalar(Scalar::I64) | Type::Ptr(_)) {
                    let (lo, hi) = self.d(op.operands[0])?;
                    let lo = if self.is_v(lo) { self.to_s(lo) } else { lo };
                    let hi = if self.is_v(hi) { self.to_s(hi) } else { hi };
                    self.set(v, Val::D(lo, hi));
                    return Ok(());
                }
                let x = self.w(op.operands[0])?;
                let out = if self.is_v(x) {
                    let dst = self.sreg(1);
                    self.emit(MInst::new(Opc::VReadfirstlaneB32, [r(dst)], [x]));
                    r(dst)
                } else {
                    x
                };
                self.set(v, Val::W(out));
            }
            InlineAsmIdentity if self.t.target == Target::Gfx950 && crate::target::gfx9::lds_dma::asm_lds_read(op).is_some() => {
                let (opc, dwords, offset) = crate::target::gfx9::lds_dma::asm_lds_read_op(op).expect("an LDS read");
                let a = self.w(op.operands[0])?;
                let addr = self.to_v(a);
                let dst = self.vgpr(dwords);
                self.emit(MInst::new(opc, [r(dst)], [addr]).with_imm(offset));
                self.set(res.unwrap(), if dwords == 1 { Val::W(r(dst)) } else { Val::T(dst) });
            }
            // rustgemm: the AGPR pin is an identity here (the allocator picks the file).
            InlineAsmIdentity if op.asm_pin() == Some('a') => self.agpr_pin(op)?,
            InlineAsmIdentity if op.asm_pin() == Some('s') => {
                // The SGPR pin (`device_ops.fresh_s`): the value in an SGPR, unchanged; a pointer in an SGPR pair.
                if let Type::Ptr(_) = self.k.ty(op.operands[0]) {
                    let (lo, hi) = self.d(op.operands[0])?;
                    if self.is_v(lo) || self.is_v(hi) {
                        return Err(unsupported("an \"=s,0\" pin of a pointer in VGPRs"));
                    }
                    let (lo, hi) = (self.to_s(lo), self.to_s(hi));
                    self.set(res.unwrap(), Val::D(lo, hi));
                    return Ok(());
                }
                let x = self.w(op.operands[0])?;
                if self.is_v(x) {
                    return Err(unsupported("an \"=s,0\" pin of a value in VGPRs"));
                }
                let s = self.to_s(x);
                self.set(res.unwrap(), Val::W(s));
            }
            InlineAsmIdentity if self.t.target == Target::Gfx950 && op.asm_pin().is_none() => self.inline_asm(op)?,
            InlineAsmIdentity => {
                if !matches!(op.asm_pin(), Some('v' | 'a')) {
                    return Err(unsupported("tile.inline_asm other than an empty or comment-only \"=v,0\" / \"=s,0\" pin"));
                }
                // The barrier: the value in VGPRs, unchanged.
                let val = match self.get(op.operands[0])? {
                    Val::D(lo, hi) => {
                        let p = self.pair_v(lo, hi);
                        Val::D(r(sub(p, 0, 1)), r(sub(p, 1, 1)))
                    }
                    Val::H(o, hi) => Val::H(self.to_v(o), hi),
                    Val::B(o, k) => Val::B(self.to_v(o), k),
                    _ => {
                        let x = self.w(op.operands[0])?;
                        Val::W(self.to_v(x))
                    }
                };
                self.set(res.unwrap(), val);
            }
            Fneg | Fabs => self.sign_op(op)?,
            Fmin | Fmax3 | Fmin3 => self.min_max_op(op)?,
            Fdiv if *self.k.ty(res.unwrap()) == Type::Scalar(Scalar::F64) => self.fdiv64_op(op)?,
            Fdiv => {
                if *self.k.ty(res.unwrap()) != Type::Scalar(Scalar::F32) {
                    return Err(unsupported(format!("arith.fdiv of {:?}", self.k.ty(res.unwrap()))));
                }
                let a = self.w(op.operands[0])?;
                let b = self.w(op.operands[1])?;
                let out = self.fdiv32(a, b);
                self.set(res.unwrap(), Val::W(out));
            }
            TruncF32ToF16 => {
                let src = self.w(op.operands[0])?;
                let dst = self.vgpr(1);
                self.valu(Opc::VCvtF16F32, [r(dst)], [src], 0);
                self.set(res.unwrap(), Val::H(r(dst), false));
            }
            SetPrio => {
                let level = op.int_attr("level").ok_or_else(|| unsupported("tile.s_setprio without level"))?;
                self.emit(MInst::new(Opc::SSetprio, [], []).with_imm(level & 0xffff));
            }
            // gfx950 has no asynchronous LDS copy counter: nothing to wait for, as
            // the reference lowering emits nothing there.
            WaitAsyncCnt if self.t.target == Target::Gfx950 => {}
            WaitCnt if self.t.target == Target::Gfx950 => {
                let count = |key: &str| op.int_attr(key).unwrap_or(-1);
                let imm = crate::target::gfx9::waitcnt::explicit_imm(count("vmcnt"), count("expcnt"), count("lgkmcnt"));
                self.emit(MInst::new(Opc::SWaitcntExplicit, [], []).with_imm(imm));
            }
            WaitCnt => {
                self.gfx11_only("tile.wait_cnt")?;
                // gfx11 fields: expcnt 2:0, lgkmcnt 9:4, vmcnt 15:10; -1 is no wait.
                let count = |key: &str, max: i64| match op.int_attr(key).unwrap_or(-1) {
                    c if c < 0 => max,
                    c => c.min(max),
                };
                let imm = count("expcnt", 7) | count("lgkmcnt", 63) << 4 | count("vmcnt", 63) << 10;
                self.emit(MInst::new(Opc::SWaitcntExplicit, [], []).with_imm(imm));
            }
            // LLVM schedules nothing across a sched_barrier of mask 0 and lets
            // the IGroupLP mutation interpret the other masks and the group
            // barriers, which this scheduler does not model.
            SchedBarrier => self.sched_barrier(op),
            SchedGroupBarrier => self.sched_group_barrier(op),
            IglpOpt => self.iglp_opt(op),
            LAtomicAdd => self.lds_atomic_add(op)?,
            DppXor | QuadPerm | DppRowMirror | MovDpp8 => {
                let (opc, ctrl) = match op.kind {
                    DppXor => match op.int_attr("xor_mask") {
                        // As `rocke.core.ir.dpp_xor_ctrl`: a mask outside the register-only set is the kernel's error.
                        Some(mask @ 1..=15) if self.t.target == Target::Gfx950 && !matches!(mask, 1 | 2 | 3 | 7 | 8 | 15) => {
                            return Err(CompileError::new(
                                "ROCKE_DIRECT_INVALID",
                                format!(
                                    "tile.dpp_xor: xor_mask {mask} has no register-only DPP encoding on gfx950 (no row_xmask); \
                                     masks 1, 2, 3, 7, 8 and 15 do. Use warp_shuffle_xor (ds_swizzle) for this mask"
                                ),
                            ));
                        }
                        Some(mask @ 1..=15) if self.t.target == Target::Gfx950 => match isel_hooks::xor_shuffle(mask as u32) {
                            isel_hooks::XorShuffle::QuadPerm(ctrl) => (Opc::VMovB32Dpp, dpp16_ctrl(ctrl, true)),
                            isel_hooks::XorShuffle::Swizzle(offset) => (Opc::DsSwizzleB32, offset),
                        },
                        Some(mask @ 1..=15) => (Opc::VMovB32Dpp, dpp16_ctrl(0x160 | mask as u32, true)),
                        _ => return Err(unsupported("tile.dpp_xor xor_mask outside 1..15")),
                    },
                    QuadPerm => match op.int_attr("ctrl") {
                        Some(ctrl @ 0..=255) => (Opc::VMovB32Dpp, dpp16_ctrl(ctrl as u32, true)),
                        _ => return Err(unsupported("tile.quad_perm ctrl outside 0..255")),
                    },
                    DppRowMirror => match op.int_attr("ctrl") {
                        Some(ctrl @ 0x140..=0x141) => (Opc::VMovB32Dpp, dpp16_ctrl(ctrl as u32, true)),
                        _ => return Err(unsupported("tile.dpp_row_mirror ctrl is not 0x140 or 0x141")),
                    },
                    _ => match op.int_attr("sel") {
                        Some(sel) => {
                            self.gfx11_only("tile.mov_dpp8")?;
                            (Opc::VMovB32Dpp8, sel as u32 & 0xff_ffff)
                        }
                        None => return Err(unsupported("tile.mov_dpp8 without sel")),
                    },
                };
                if !matches!(self.k.ty(op.operands[0]), Type::Scalar(Scalar::I32 | Scalar::F32)) {
                    return Err(unsupported(format!("{:?} of {:?}", op.kind, self.k.ty(op.operands[0]))));
                }
                let x = self.w(op.operands[0])?;
                let x = self.to_v(x);
                let dst = self.vgpr(1);
                self.emit(MInst::new(opc, [r(dst)], [x]).with_imm(ctrl as i64));
                self.set(res.unwrap(), Val::W(r(dst)));
            }
            Exp2Fast | RcpFast | Rsqrt | SitofpF32 | Rint => {
                let opc = match op.kind {
                    Exp2Fast => Opc::VExpF32,
                    RcpFast => Opc::VRcpF32,
                    Rsqrt => Opc::VRsqF32,
                    Rint => Opc::VRndneF32,
                    _ => Opc::VCvtF32I32,
                };
                let x = self.w(op.operands[0])?;
                let dst = self.vgpr(1);
                self.valu(opc, [r(dst)], [x], 0);
                // A uniform conversion's result is an SGPR (`analysis::classify`).
                let out = if op.kind == SitofpF32 && self.uni(res.unwrap()) { self.to_s(r(dst)) } else { r(dst) };
                self.set(res.unwrap(), Val::W(out));
            }
            Tanh => return Err(unsupported("math.tanh survived the optimizer")),
            Fdot2 => self.fdot2_op(op)?,
            Not => self.not_op(op)?,
            GlobalPtrToI64 => {
                let (lo, hi) = self.d(op.operands[0])?;
                self.set(res.unwrap(), Val::D(lo, hi));
            }
            VecAdd | VecSub | VecMul | VecFma | VecAnd | VecLshr => self.vec_arith(op)?,
            VecSplat => self.splat_op(op)?,
            VecBitcast => {
                let t = self.same_class_tuple(op.operands[0])?;
                self.set(res.unwrap(), Val::T(t));
            }
            VecUndef => {
                let t = self.vgpr(self.k.ty(res.unwrap()).dwords() as u8);
                self.emit(MInst::new(Opc::ImplicitDef, [r(t)], []));
                self.set(res.unwrap(), Val::T(t));
            }
            VecSelect => {
                if *self.k.ty(op.operands[0]) != Type::Scalar(Scalar::I1) {
                    return Err(unsupported("vector.select with a per-element mask"));
                }
                self.select_op(op)?;
            }
            VecSum => self.vec_sum(op)?,
            PermB32 => {
                let a = self.w(op.operands[0])?;
                let b = self.w(op.operands[1])?;
                let sel = self.w(op.operands[2])?;
                let out = self.v3(Opc::VPermB32, a, b, sel, 0);
                self.set(res.unwrap(), Val::W(out));
            }
            Permlanex16 | Permlane16 => {
                self.gfx11_only("tile.permlane16 / tile.permlanex16")?;
                self.permlane_op(op)?
            }
            // A wave32 has no other half to swap with: the source itself.
            Permlane64 => {
                self.gfx11_only("tile.permlane64")?;
                let x = self.get(op.operands[0])?;
                self.set(res.unwrap(), x);
            }
            DsBpermute => {
                let addr = self.w(op.operands[0])?;
                let addr = self.to_v(addr);
                let data = self.w(op.operands[1])?;
                let data = self.to_v(data);
                let dst = self.vgpr(1);
                self.emit(MInst::new(Opc::DsBpermuteB32, [r(dst)], [addr, data]));
                self.set(res.unwrap(), Val::W(r(dst)));
            }
            WaveAny | WaveAll => self.vote_op(op)?,
            WaveBallot => self.ballot_op(op)?,
            LaneId => {
                let dst = self.vgpr(1);
                self.valu(Opc::VMbcntLoU32B32, [r(dst)], [Opnd::Imm(u32::MAX), Opnd::Imm(0)], 0);
                if self.t.wave == 64 {
                    let lo = dst;
                    let dst = self.vgpr(1);
                    self.valu(Opc::VMbcntHiU32B32, [r(dst)], [Opnd::Imm(u32::MAX), r(lo)], 0);
                    self.set(res.unwrap(), Val::W(r(dst)));
                } else {
                    self.set(res.unwrap(), Val::W(r(dst)));
                }
            }
            GAtomicAdd => self.atomic_add_op(op)?,
            Fence => {
                let scope = op.str_attr("scope").unwrap_or("agent");
                let ordering = op.str_attr("ordering").unwrap_or("acq_rel");
                let acquire = match ordering {
                    "release" => false,
                    "acquire" | "acq_rel" | "seq_cst" => true,
                    other => return Err(unsupported(format!("memref.fence ordering {other}"))),
                };
                // Lever `acqfence`: an acquire-only fence as LLVM's gfx940 cache control writes it (wait, then
                // invalidate), without the write-back a release adds.
                if ordering == "acquire" && self.t.target == Target::Gfx950 && super::lever("acqfence") {
                    for inst in isel_hooks::acquire_fence(scope)? {
                        self.emit(inst);
                    }
                } else {
                    self.memory_fence(scope, acquire)?;
                }
            }
            FlagWaitEq if self.t.target == Target::Gfx950 => self.flag_wait_eq(op)?,
            FlagStore if self.t.target == Target::Gfx950 => self.flag_store(op)?,
            // The device / memory ops below select in their own frame: `region`
            // recurses through `op` once per nesting level, so the arms stay out of it.
            IntToPtr | BufferLoadCp | BufferStoreCp | TaggedPoll | CvtScalePkBf16Fp4 | Permlane16Swap | SGetreg | SSleep | MemRealtime
            | AtomicAddScoped | L2TouchLoad | L2TouchDrain | Exp | CvtScalePkFp8F32 | CvtScalePkBf8F32 | MfmaScaleMx | Maximum3
            | DppOp | MovDpp | CvtF32ToF64 | CvtF64ToF32 | Sqrt | GlobalStoreCp | GlobalLoadCp | Bcnt | SFf1 | MemTime | SNop
            | CompilerFence | DsOrRaw | DsWriteRaw | DsReadRaw
                => self.device_op(op, res)?,
            GlobalAtomicAdd => return Err(unsupported("memref.global_atomic_add survived legalization")),
            For => self.for_op(op)?,
            If | IfElse => self.if_op(op)?,
            IndexSwitch => self.index_switch_op(op)?,
            Yield => {}
            Return => self.return_op(),
            other => return Err(unsupported(format!("op {other:?} has no direct lowering"))),
        }
        Ok(())
    }

    /// The selection of the device and memory ops (cache-policy loads and
    /// stores, scoped atomics, DPP, scaled conversions, MX MFMA, raw LDS
    /// access, timers, ...): `op`'s arms for them, out of line so `op`'s
    /// frame, taken once per region nesting level, stays small.
    #[inline(never)]
    fn device_op(&mut self, op: &Op, res: Option<ValueId>) -> Result<(), CompileError> {
        use OpKind::*;
        match op.kind {
            IntToPtr | BufferLoadCp | BufferStoreCp | TaggedPoll | CvtScalePkBf16Fp4 | Permlane16Swap | SGetreg | SSleep | MemRealtime
            | AtomicAddScoped | L2TouchLoad | L2TouchDrain | Exp | CvtScalePkFp8F32 | CvtScalePkBf8F32 | MfmaScaleMx | Maximum3
            | DppOp | MovDpp | CvtF32ToF64 | CvtF64ToF32 | Sqrt | GlobalStoreCp | GlobalLoadCp | Bcnt | SFf1 | MemTime | SNop
            | CompilerFence | DsOrRaw | DsWriteRaw | DsReadRaw
                if self.t.target == Target::Gfx1151 =>
            {
                return Err(unsupported(format!("{:?} on gfx1151", op.kind)));
            }
            IntToPtr => {
                let (lo, hi) = self.d(op.operands[0])?;
                self.set(res.unwrap(), Val::D(lo, hi));
            }
            BufferLoadCp => {
                let v = res.unwrap();
                let rsrc = self.tuple(op.operands[0])?;
                let voff = self.w(op.operands[1])?;
                let voff = self.to_v(voff);
                let soff = self.soffset(op.operands[2])?;
                let dwords = op.int_attr("dwords").unwrap_or(4) as u8;
                let opc = match dwords {
                    1 => Opc::BufLoadB32,
                    2 => Opc::BufLoadB64,
                    _ => Opc::BufLoadB128,
                };
                let dst = self.vgpr(dwords);
                let offset = op.int_attr("offset").unwrap_or(0);
                let mem = super::alias::op_tag(&self.mem_tags, op);
                let mods = cache_policy_mods(op.int_attr("aux").unwrap_or(0));
                self.emit(MInst::new(opc, [r(dst)], [voff, r(rsrc), soff]).with_imm(offset).with_mods(mods).with_mem(mem));
                self.set(v, if dwords == 1 { Val::W(r(dst)) } else { Val::T(dst) });
            }
            BufferStoreCp => {
                let data = match self.get(op.operands[0])? {
                    Val::T(t) => t,
                    _ => {
                        let x = self.w(op.operands[0])?;
                        let d = self.vgpr(1);
                        self.copy(d, x);
                        d
                    }
                };
                let rsrc = self.tuple(op.operands[1])?;
                let voff = self.w(op.operands[2])?;
                let voff = self.to_v(voff);
                let soff = self.soffset(op.operands[3])?;
                let opc = match data.n {
                    1 => Opc::BufStoreB32,
                    2 => Opc::BufStoreB64,
                    4 => Opc::BufStoreB128,
                    other => return Err(unsupported(format!("buffer store of {other} dwords"))),
                };
                let offset = op.int_attr("offset").unwrap_or(0);
                let mem = super::alias::op_tag(&self.mem_tags, op);
                let mods = cache_policy_mods(op.int_attr("aux").unwrap_or(0));
                self.emit(MInst::new(opc, [], [r(data), voff, r(rsrc), soff]).with_imm(offset).with_mods(mods).with_mem(mem));
            }
            TaggedPoll => self.tagged_poll(op)?,
            CvtScalePkBf16Fp4 => {
                let src = self.w(op.operands[0])?;
                let scale = self.w(op.operands[1])?;
                let byte = op.int_attr("byte").unwrap_or(0) as u32;
                let mods = if byte & 1 != 0 { M_OPSEL_SRC0 } else { 0 } | if byte & 2 != 0 { M_OPSEL_SRC1 } else { 0 };
                let dst = self.vgpr(1);
                let opc = Opc::Gfx9(crate::target::gfx9::gen_isa::Gfx9Op::VCvtScalef32PkBf16Fp4);
                self.valu(opc, [r(dst)], [src, scale], mods);
                self.set(res.unwrap(), Val::T(dst));
            }
            Permlane16Swap => {
                let (a, b) = (self.w(op.operands[0])?, self.w(op.operands[1])?);
                let (x, y) = (self.vgpr(1), self.vgpr(1));
                self.copy(x, a);
                self.copy(y, b);
                self.emit(MInst::new(crate::target::gfx9::lanes::permlane16_swap(), [r(x), r(y)], [r(x), r(y)]));
                self.set(op.results[0], Val::W(r(x)));
                self.set(op.results[1], Val::W(r(y)));
            }
            SGetreg => {
                // hwreg(id, offset 0, size 32): id | 31 << 11 (gfx9 XCC_ID 20, HW_ID 4).
                let id = match op.str_attr("hwreg") {
                    Some("XCC_ID") => 20,
                    Some("HW_ID") => 4,
                    other => return Err(unsupported(format!("tile.s_getreg of {other:?}"))),
                };
                let dst = self.sreg(1);
                let opc = Opc::Gfx9(crate::target::gfx9::gen_isa::Gfx9Op::SGetregB32);
                self.emit(MInst::new(opc, [r(dst)], []).with_imm(id | 31 << 11));
                self.set(res.unwrap(), Val::W(r(dst)));
            }
            SSleep => {
                let mut units = op.int_attr("units").unwrap_or(0);
                while units > 0 {
                    let step = units.min(127);
                    self.emit(MInst::new(Opc::Gfx9(crate::target::gfx9::gen_isa::Gfx9Op::SSleep), [], []).with_imm(step));
                    units -= step;
                }
            }
            MemRealtime => {
                let dst = self.sreg(2);
                self.emit(MInst::new(Opc::Gfx9(crate::target::gfx9::gen_isa::Gfx9Op::SMemrealtime), [r(dst)], []));
                self.set(res.unwrap(), Val::D(r(sub(dst, 0, 1)), r(sub(dst, 1, 1))));
            }
            AtomicAddScoped => self.atomic_add_scoped(op)?,
            L2TouchLoad => {
                let voff = self.w(op.operands[0])?;
                let voff = self.to_v(voff);
                let (lo, hi) = self.d(op.operands[1])?;
                let base = self.pair_s(lo, hi);
                let dst = self.vgpr(4);
                self.emit(MInst::new(Opc::GLoadB128, [r(dst)], [voff, r(base)]).with_mods(M_SADDR));
                self.set(res.unwrap(), Val::T(dst));
            }
            L2TouchDrain => {
                // Hold the destinations to here (`KEEP_ALIVE`, a fence, dropped
                // after allocation), then wait for every load: the asm form's
                // `s_waitcnt vmcnt(0)`.
                let mut held = Vec::new();
                for &v in op.operands.iter() {
                    held.push(r(self.tuple(v)?));
                }
                for chunk in held.chunks(4) {
                    self.emit(MInst::new(Opc::Gfx9(crate::target::gfx9::gen_isa::Gfx9Op::KeepAlive), [], Uses::from(chunk)));
                }
                let vmcnt0 = crate::target::gfx9::waitcnt::explicit_imm(0, -1, -1);
                self.emit(MInst::new(Opc::SWaitcntExplicit, [], []).with_imm(vmcnt0));
            }
            Exp => {
                // LLVM's llvm.exp.f32 with fast FMA: x log2e = ph + pl exactly to
                // 49 bits, 2^ph = 2^round(ph) * 2^(ph - round(ph) + pl).
                use crate::target::gfx9::q38::exp_consts as k;
                let x = self.w(op.operands[0])?;
                let x = self.to_v(x);
                let ph = self.v_bin(Opc::VMulF32, x, Opnd::Imm(k::LOG2E));
                let fma0 = self.v3(Opc::VFmaF32, x, Opnd::Imm(k::LOG2E), ph, M_NEG2);
                let pl = self.v3(Opc::VFmaF32, x, Opnd::Imm(k::LOG2E_LO), fma0, 0);
                let e = self.vgpr(1);
                self.valu(Opc::VRndneF32, [r(e)], [ph], 0);
                let frac = self.v_bin(Opc::VSubF32, ph, r(e));
                let a = self.v_bin(Opc::VAddF32, frac, pl);
                let ie = self.vgpr(1);
                self.valu(Opc::VCvtI32F32, [r(ie)], [r(e)], 0);
                let ex = self.vgpr(1);
                self.valu(Opc::VExpF32, [r(ex)], [a], 0);
                let scaled = self.v_bin(Opc::VLdexpF32, r(ex), r(ie));
                // 0 below ln(the least denormal), +inf above ln(FLT_MAX).
                let under = self.mreg();
                self.valu(Opc::VCmp(0x14), [r(under)], [Opnd::Imm(k::UNDERFLOW), x], 0);
                let low = self.v3(Opc::VCndmaskB32, scaled, Opnd::Imm(0), r(under), 0);
                let over = self.mreg();
                self.valu(Opc::VCmp(0x11), [r(over)], [Opnd::Imm(k::OVERFLOW), x], 0);
                let out = self.v3(Opc::VCndmaskB32, low, Opnd::Imm(0x7f80_0000), r(over), 0);
                self.set(res.unwrap(), Val::W(out));
            }
            CvtScalePkFp8F32 | CvtScalePkBf8F32 => {
                use crate::target::gfx9::gen_isa::Gfx9Op;
                let old = self.w(op.operands[0])?;
                let (s0, s1, scale) = (self.w(op.operands[1])?, self.w(op.operands[2])?, self.w(op.operands[3])?);
                let d = self.vgpr(1);
                self.copy(d, old);
                let opc = Opc::Gfx9(if op.kind == CvtScalePkFp8F32 { Gfx9Op::VCvtScalef32PkFp8F32 } else { Gfx9Op::VCvtScalef32PkBf8F32 });
                let mods = if op.bool_attr("hi") == Some(true) { M_OPSEL_DST } else { 0 };
                self.valu(opc, [r(d)], [s0, s1, scale, r(d)], mods);
                self.set(res.unwrap(), Val::W(r(d)));
            }
            MfmaScaleMx => {
                let (a, b, c) = (self.tuple(op.operands[0])?, self.tuple(op.operands[1])?, self.tuple(op.operands[2])?);
                let scales = (self.w(op.operands[3])?, self.w(op.operands[4])?);
                let wide = op.str_attr("shape") == Some("32x32x64");
                let int = |key: &str| op.int_attr(key).unwrap_or(0) as u8;
                let d = crate::target::gfx9::mfma::select_mx(
                    &mut self.f,
                    self.cur,
                    wide,
                    (int("fmt_a"), int("fmt_b")),
                    (int("opsel_a"), int("opsel_b")),
                    a,
                    b,
                    c,
                    scales,
                )?;
                self.set(op.results[0], Val::T(d));
            }
            Maximum3 => {
                let (a, b, c) = (self.w(op.operands[0])?, self.w(op.operands[1])?, self.w(op.operands[2])?);
                let abs = (op.int_attr("abs").unwrap_or(0) as u32 & 7) * crate::target::gfx9::q38::M_ABS0;
                let opc = Opc::Gfx9(crate::target::gfx9::gen_isa::Gfx9Op::VMaximum3F32);
                let out = self.v3(opc, a, b, c, abs);
                self.set(res.unwrap(), Val::W(out));
            }
            DppOp => {
                use crate::target::gfx9::gen_isa::Gfx9Op;
                let max = op.str_attr("op") == Some("max_u32");
                let (row_mask, bank_mask) = (op.int_attr("row_mask").unwrap_or(15), op.int_attr("bank_mask").unwrap_or(15));
                let bound = op.bool_attr("bound_ctrl").unwrap_or(false);
                let imm = crate::target::gfx9::q38::dpp_imm(op.int_attr("ctrl").unwrap_or(0), row_mask, bank_mask, bound);
                let src0 = self.w(op.operands[1])?;
                let src0 = self.to_v(src0);
                if !max && row_mask == 15 && bank_mask == 15 && bound {
                    // Every lane is written (an out-of-row source reads 0).
                    let dst = self.vgpr(1);
                    self.emit(MInst::new(Opc::VMovB32Dpp, [r(dst)], [src0]).with_imm(imm));
                    self.set(res.unwrap(), Val::W(r(dst)));
                } else {
                    let old = self.w(op.operands[0])?;
                    let d = self.vgpr(1);
                    self.copy(d, old);
                    // A source that is `old` reads the copy: then `old` can end at the copy and the
                    // copy coalesce away (an in-place step, as the asm scans write it).
                    let src0 = if op.operands[1] == op.operands[0] { r(d) } else { src0 };
                    if max {
                        let src1 = if op.operands[2] == op.operands[0] { r(d) } else { self.w(op.operands[2])? };
                        let src1 = self.to_v(src1);
                        self.emit(MInst::new(Opc::Gfx9(Gfx9Op::VMaxU32DppOld), [r(d)], [src0, src1, r(d)]).with_imm(imm));
                    } else {
                        self.emit(MInst::new(Opc::Gfx9(Gfx9Op::VMovB32DppOld), [r(d)], [src0, r(d)]).with_imm(imm));
                    }
                    self.set(res.unwrap(), Val::W(r(d)));
                }
            }
            MovDpp => {
                use crate::target::gfx9::gen_isa::Gfx9Op;
                // update.dpp(old = src, src): row_shl:k is 0x100 + k, row_shr:k 0x110 + k.
                let ctrl = match (op.int_attr("row_shl"), op.int_attr("row_shr")) {
                    (Some(k), None) => 0x100 + k,
                    (None, Some(k)) => 0x110 + k,
                    _ => return Err(unsupported("tile.mov_dpp without one row shift")),
                };
                let bound = op.bool_attr("bound_ctrl").unwrap_or(false);
                let imm = crate::target::gfx9::q38::dpp_imm(ctrl, 15, 15, bound);
                let x = self.w(op.operands[0])?;
                let x = self.to_v(x);
                if bound {
                    let dst = self.vgpr(1);
                    self.emit(MInst::new(Opc::VMovB32Dpp, [r(dst)], [x]).with_imm(imm));
                    self.set(res.unwrap(), Val::W(r(dst)));
                } else {
                    let d = self.vgpr(1);
                    self.copy(d, x);
                    self.emit(MInst::new(Opc::Gfx9(Gfx9Op::VMovB32DppOld), [r(d)], [r(d), r(d)]).with_imm(imm));
                    self.set(res.unwrap(), Val::W(r(d)));
                }
            }
            CvtF32ToF64 => {
                let x = self.w(op.operands[0])?;
                let out = self.v64(Opc::Gfx9(crate::target::gfx9::gen_isa::Gfx9Op::VCvtF64F32), [x], 0);
                let v = res.unwrap();
                self.canon64.insert(v);
                self.set(v, Val::D(r(sub(out, 0, 1)), r(sub(out, 1, 1))));
            }
            CvtF64ToF32 => {
                let (lo, hi) = self.d(op.operands[0])?;
                let x = self.f64_operand(lo, hi);
                let dst = self.vgpr(1);
                self.valu(Opc::Gfx9(crate::target::gfx9::gen_isa::Gfx9Op::VCvtF32F64), [r(dst)], [x], 0);
                self.set(res.unwrap(), Val::W(r(dst)));
            }
            Sqrt if *self.k.ty(op.results[0]) == Type::Scalar(Scalar::F32) => self.sqrt32_op(op)?,
            Sqrt => self.sqrt64_op(op)?,
            GlobalStoreCp => {
                let data = match self.get(op.operands[0])? {
                    Val::T(t) => t,
                    _ => {
                        let x = self.w(op.operands[0])?;
                        let d = self.vgpr(1);
                        self.copy(d, x);
                        d
                    }
                };
                let opc = match data.n {
                    1 => Opc::GStoreB32,
                    2 => Opc::GStoreB64,
                    4 => Opc::GStoreB128,
                    other => return Err(unsupported(format!("tile.global_store_cp of {other} dwords"))),
                };
                let (addr, saddr) = self.cp_address(&op.operands[1..])?;
                let mods = cache_policy_mods(op.int_attr("aux").unwrap_or(0)) | saddr;
                let mut uses = addr;
                uses.push(r(data));
                self.emit(MInst::new(opc, [], uses).with_imm(op.int_attr("offset").unwrap_or(0)).with_mods(mods));
            }
            GlobalLoadCp => {
                let v = res.unwrap();
                let words = self.k.ty(v).dwords() as u8;
                let opc = match words {
                    1 => Opc::GLoadB32,
                    2 => Opc::GLoadB64,
                    _ => Opc::GLoadB128,
                };
                let (addr, saddr) = self.cp_address(&op.operands)?;
                let mods = cache_policy_mods(op.int_attr("aux").unwrap_or(0)) | saddr;
                let dst = self.vgpr(words);
                self.emit(MInst::new(opc, [r(dst)], addr).with_imm(op.int_attr("offset").unwrap_or(0)).with_mods(mods));
                let val = match self.k.ty(v) {
                    Type::Scalar(Scalar::I64) => Val::D(r(sub(dst, 0, 1)), r(sub(dst, 1, 1))),
                    Type::Scalar(_) => Val::W(r(dst)),
                    _ => Val::T(dst),
                };
                self.set(v, val);
            }
            Bcnt => {
                let x = self.w(op.operands[0])?;
                let dst = self.vgpr(1);
                self.valu(Opc::Gfx9(crate::target::gfx9::gen_isa::Gfx9Op::VBcntU32B32), [r(dst)], [x, Opnd::Imm(0)], 0);
                self.set(res.unwrap(), Val::W(r(dst)));
            }
            SFf1 => {
                use crate::target::gfx9::gen_isa::Gfx9Op;
                let dst = self.sreg(1);
                if *self.k.ty(op.operands[0]) == Type::Scalar(Scalar::I64) {
                    let (lo, hi) = self.d(op.operands[0])?;
                    let pair = self.pair_s(lo, hi);
                    self.salu(Opc::Gfx9(Gfx9Op::SFf1I32B64), [r(dst)], [r(pair)]);
                } else {
                    let x = self.w(op.operands[0])?;
                    self.salu(Opc::Gfx9(Gfx9Op::SFf1I32B32), [r(dst)], [x]);
                }
                self.set(res.unwrap(), Val::W(r(dst)));
            }
            MemTime => {
                let dst = self.sreg(2);
                self.emit(MInst::new(Opc::Gfx9(crate::target::gfx9::gen_isa::Gfx9Op::SMemtime), [r(dst)], []));
                self.set(res.unwrap(), Val::D(r(sub(dst, 0, 1)), r(sub(dst, 1, 1))));
            }
            SNop => {
                self.emit(MInst::new(Opc::SNop, [], []).with_imm(op.int_attr("n").unwrap_or(0)));
            }
            // No instruction: the IR passes keep memory accesses on their side
            // (`writes_global`, not pure), the scheduler moves nothing across.
            CompilerFence => self.emit(MInst::new(Opc::SchedBarrier, [], [])),
            DsOrRaw | DsWriteRaw => {
                use crate::target::gfx9::gen_isa::Gfx9Op;
                let a = self.w(op.operands[0])?;
                let a = self.to_v(a);
                let x = self.w(op.operands[1])?;
                let x = self.to_v(x);
                let opc = Opc::Gfx9(if op.kind == DsOrRaw { Gfx9Op::DsOrB32Raw } else { Gfx9Op::DsWriteB32Raw });
                self.emit(MInst::new(opc, [], [a, x]));
            }
            DsReadRaw => {
                let a = self.w(op.operands[0])?;
                let a = self.to_v(a);
                let dst = self.vgpr(1);
                self.emit(MInst::new(Opc::Gfx9(crate::target::gfx9::gen_isa::Gfx9Op::DsReadB32Raw), [r(dst)], [a]));
                self.set(res.unwrap(), Val::W(r(dst)));
            }
            other => return Err(unsupported(format!("op {other:?} has no direct lowering"))),
        }
        Ok(())
    }

    /// `v` as a source of `v_max_f32`. In IEEE mode the instruction returns a
    /// quiet NaN for a signaling NaN source, where `llvm.maxnum`, the
    /// reference lowering, returns the other operand; so a source that may
    /// be signaling is quieted first, as LLVM does: with `v_max_f32 x, x, x`
    /// or, for a constant, at compile time.
    fn max_source(&mut self, v: ValueId) -> Result<Opnd, CompileError> {
        let o = self.w(v)?;
        if self.canonical.is_empty() {
            self.canonical = super::analysis::canonical_f32(self.k, self.facts);
        }
        match o {
            _ if self.canonical[v.0 as usize] => Ok(o),
            Opnd::Imm(bits) if super::analysis::is_snan_f32(bits) => Ok(Opnd::Imm(0x7fc0_0000)),
            Opnd::Imm(_) => Ok(o),
            _ => {
                let dst = self.vgpr(1);
                self.valu(Opc::VMaxF32, [r(dst)], [o, o], 0);
                Ok(r(dst))
            }
        }
    }

    /// `arith.fneg` / `arith.fabs`: the sign bit flipped or cleared, of an
    /// f32 or f16 scalar or vector, or of an f64 (its high half).
    fn sign_op(&mut self, op: &Op) -> Result<(), CompileError> {
        let v = op.results[0];
        if self.fneg_fma.contains_key(&v) {
            return Ok(());
        }
        let neg = op.kind == OpKind::Fneg;
        let apply = |s: &mut Self, x: Opnd, bits: u32| match x {
            Opnd::Imm(b) => Opnd::Imm(if neg { b ^ bits } else { b & !bits }),
            _ if neg => s.v_bin(Opc::VXorB32, Opnd::Imm(bits), x),
            _ => s.v_bin(Opc::VAndB32, Opnd::Imm(!bits), x),
        };
        let val = match self.k.ty(v).clone() {
            Type::Scalar(Scalar::F32) => {
                let x = self.w(op.operands[0])?;
                Val::W(apply(self, x, 0x8000_0000))
            }
            Type::Scalar(Scalar::F16) => {
                let (x, hi) = self.half(op.operands[0])?;
                Val::H(apply(self, x, if hi { 0x8000_0000 } else { 0x8000 }), hi)
            }
            Type::Scalar(Scalar::F64) => {
                let (lo, hi) = self.d(op.operands[0])?;
                if self.canon64.contains(&op.operands[0]) {
                    self.canon64.insert(v);
                }
                Val::D(lo, apply(self, hi, 0x8000_0000))
            }
            Type::Vec(elem @ (Scalar::F32 | Scalar::F16), _) => {
                let t = self.tuple(op.operands[0])?;
                let bits = if elem == Scalar::F32 { 0x8000_0000 } else { 0x8000_8000 };
                let dst = self.vgpr(t.n);
                for i in 0..t.n {
                    let o = apply(self, r(sub(t, i, 1)), bits);
                    self.copy(sub(dst, i, 1), o);
                }
                Val::T(dst)
            }
            other => return Err(unsupported(format!("{:?} of {other:?}", op.kind))),
        };
        self.set(v, val);
        Ok(())
    }

    /// `arith.fmin`, `arith.fmax3`, `arith.fmin3` on f32, with the sources
    /// quieted like `arith.fmax`'s.
    fn min_max_op(&mut self, op: &Op) -> Result<(), CompileError> {
        let v = op.results[0];
        if *self.k.ty(v) != Type::Scalar(Scalar::F32) {
            return Err(unsupported(format!("{:?} of {:?}", op.kind, self.k.ty(v))));
        }
        let mut srcs = Vec::with_capacity(3);
        for &o in &op.operands {
            srcs.push(self.max_source(o)?);
        }
        let out = match op.kind {
            OpKind::Fmin => {
                let (a, b) = if !self.is_v(srcs[1]) && self.is_v(srcs[0]) { (srcs[1], srcs[0]) } else { (srcs[0], srcs[1]) };
                self.v_bin(Opc::VMinF32, a, b)
            }
            OpKind::Fmax3 => self.v3(Opc::VMax3F32, srcs[0], srcs[1], srcs[2], 0),
            _ => self.v3(Opc::VMin3F32, srcs[0], srcs[1], srcs[2], 0),
        };
        self.set(v, Val::W(out));
        Ok(())
    }

    /// IEEE f32 `a / b` with f32 denormals on: LLVM's sequence, as `math.rcp`
    /// (`1 / x`) uses with `a = 1`.
    fn fdiv32(&mut self, a: Opnd, b: Opnd) -> Opnd {
        let b = self.to_v(b);
        let one = Opnd::Imm(0x3f80_0000);
        let den = self.vgpr(1);
        self.valu(Opc::VDivScaleF32, [r(den), NULL], [b, b, a], 0);
        let num = self.vgpr(1);
        let flag = self.mreg();
        self.valu(Opc::VDivScaleF32, [r(num), r(flag)], [a, b, a], 0);
        let rc = self.vgpr(1);
        self.valu(Opc::VRcpF32, [r(rc)], [r(den)], 0);
        let t = self.v3(Opc::VFmaF32, r(den), r(rc), one, M_NEG0);
        let r2 = self.v3(Opc::VFmaF32, t, r(rc), r(rc), 0);
        let q = self.v_bin(Opc::VMulF32, r(num), r2);
        let e = self.v3(Opc::VFmaF32, r(den), q, r(num), M_NEG0);
        let q2 = self.v3(Opc::VFmaF32, e, r2, q, 0);
        let e2 = self.v3(Opc::VFmaF32, r(den), q2, r(num), M_NEG0);
        self.emit(MInst::new(self.lm(Opc::SMovB32), [self.vcc()], [r(flag)]));
        let fm = self.v3(Opc::VDivFmasF32, e2, r2, q2, 0);
        self.v3(Opc::VDivFixupF32, fm, b, a, 0)
    }

    /// IEEE f64 `a / b`, as LLVM lowers it. A constant divisor with an exact
    /// normal reciprocal `r = ±2^k` is a multiply by `r`, which LLVM then
    /// simplifies: `a`, `-a` and `a + a` for `r` = 1, -1 and 2, `v_mul_f64` for
    /// the other inline constants, `v_ldexp_f64 ±a, k` otherwise. Any other
    /// divisor takes div_scale, rcp, two Newton steps, div_fmas and div_fixup.
    /// The address operands of `tile.global_store_cp` / `global_load_cp`:
    /// `[voff, base]` (saddr) or `[addr]` (a per-lane 64-bit address).
    fn cp_address(&mut self, operands: &[ValueId]) -> Result<(Uses, u32), CompileError> {
        if let [voff, base] = *operands {
            let off = self.w(voff)?;
            let off = self.to_v(off);
            let (lo, hi) = self.d(base)?;
            let base = self.pair_s(lo, hi);
            return Ok(([off, r(base)].into(), M_SADDR));
        }
        let (lo, hi) = self.d(operands[0])?;
        let pair = self.pair_v(lo, hi);
        Ok(([r(pair)].into(), 0))
    }

    /// `math.sqrt` of an f32 on gfx950, as LLVM expands it with IEEE denormals (`lowerFSQRTF32`, the
    /// correctly rounded form): an input below 2^-96 scaled up by 2^32, s = v_sqrt_f32, s's two neighbours
    /// tested by fma(-s', s, x) (s - 1 ulp if that is <= 0, s + 1 ulp if it is > 0), scaled back by 2^-16,
    /// and the (scaled) input itself for +-0 and +inf. W15 PORT K2-moe: V4.1 route's sqrtsoftplus.
    fn sqrt32_op(&mut self, op: &Op) -> Result<(), CompileError> {
        use crate::target::gfx9::gen_isa::Gfx9Op;
        if self.t.target != crate::target::Target::Gfx950 {
            return Err(unsupported("math.sqrt of an f32 off gfx950"));
        }
        let x = self.w(op.operands[0])?;
        let x = self.to_v(x);
        let small = self.mreg();
        self.valu(Opc::VCmp(0x14), [r(small)], [Opnd::Imm(0x0f80_0000), x], 0); // 2^-96 > x (olt)
        let scaled = self.v_bin(Opc::VMulF32, Opnd::Imm(0x4f80_0000), x);
        let sx = self.v3(Opc::VCndmaskB32, x, scaled, r(small), 0);
        let s = self.v1(Opc::Gfx9(Gfx9Op::VSqrtF32), sx);
        let down = self.v_bin(Opc::VAddNcU32, Opnd::Imm(u32::MAX), s);
        let vp = self.v3(Opc::VFmaF32, down, s, sx, M_NEG0);
        let le0 = self.mreg();
        self.valu(Opc::VCmp(0x16), [r(le0)], [Opnd::Imm(0), vp], 0); // 0 >= vp (ole)
        let s1 = self.v3(Opc::VCndmaskB32, s, down, r(le0), 0);
        let up = self.v_bin(Opc::VAddNcU32, Opnd::Imm(1), s);
        let vs = self.v3(Opc::VFmaF32, up, s, sx, M_NEG0);
        let gt0 = self.mreg();
        self.valu(Opc::VCmp(0x11), [r(gt0)], [Opnd::Imm(0), vs], 0); // 0 < vs (ogt)
        let s2 = self.v3(Opc::VCndmaskB32, s1, up, r(gt0), 0);
        let sd = self.v_bin(Opc::VMulF32, Opnd::Imm(0x3780_0000), s2);
        let s3 = self.v3(Opc::VCndmaskB32, s2, sd, r(small), 0);
        let keep = self.mreg();
        self.valu(Opc::VCmp(VCMP_CLASS_F32), [r(keep)], [sx, Opnd::Imm(0x260)], 0); // +-0, +inf
        let out = self.v3(Opc::VCndmaskB32, s3, sx, r(keep), 0);
        self.set(op.results[0], Val::W(out));
        Ok(())
    }

    /// `math.sqrt` of an f64, as LLVM expands it (`lowerFSQRTF64`): scale an
    /// input below 2^-767 up by 2^256, y = rsq(x), Goldschmidt refinement,
    /// scale back by 2^-128, and x itself for +-0 and +inf.
    fn sqrt64_op(&mut self, op: &Op) -> Result<(), CompileError> {
        use crate::target::gfx9::gen_isa::Gfx9Op;
        let v = op.results[0];
        if *self.k.ty(v) != Type::Scalar(Scalar::F64) {
            return Err(unsupported(format!("math.sqrt of {:?}", self.k.ty(v))));
        }
        let (lo, hi) = self.d(op.operands[0])?;
        let x = self.f64_operand(lo, hi);
        // x < 2^-767 (olt) is, for every x but a negative NaN (a NaN result
        // either way), the signed 64-bit compare of its bits with
        // 0x1000_0000_0000_0000, i.e. its high word below 0x1000_0000.
        let hi_v = self.to_v(hi);
        let small = self.mreg();
        self.valu(Opc::VCmp(0x44), [r(small)], [Opnd::Imm(0x1000_0000), hi_v], 0);
        let up = self.v3(Opc::VCndmaskB32, Opnd::Imm(0), Opnd::Imm(256), r(small), 0);
        let sx = self.v64(Opc::VLdexpF64, [x, up], 0);
        let y = self.v64(Opc::Gfx9(Gfx9Op::VRsqF64), [r(sx)], 0);
        let half = Opnd::Imm(0x3fe0_0000);
        let s0 = self.v64(Opc::VMulF64, [r(sx), r(y)], 0);
        let h0 = self.v64(Opc::VMulF64, [r(y), half], 0);
        let r0 = self.v64(Opc::VFmaF64, [r(h0), r(s0), half], M_NEG0);
        let h1 = self.v64(Opc::VFmaF64, [r(h0), r(r0), r(h0)], 0);
        let s1 = self.v64(Opc::VFmaF64, [r(s0), r(r0), r(s0)], 0);
        let d0 = self.v64(Opc::VFmaF64, [r(s1), r(s1), r(sx)], M_NEG0);
        let s2 = self.v64(Opc::VFmaF64, [r(d0), r(h1), r(s1)], 0);
        let d1 = self.v64(Opc::VFmaF64, [r(s2), r(s2), r(sx)], M_NEG0);
        let ret = self.v64(Opc::VFmaF64, [r(d1), r(h1), r(s2)], 0);
        let down = self.v3(Opc::VCndmaskB32, Opnd::Imm(0), Opnd::Imm(-128i32 as u32), r(small), 0);
        let ret = self.v64(Opc::VLdexpF64, [r(ret), down], 0);
        // class(sx, zero | +inf): low word 0 and (|high| 0 or high 0x7ff00000).
        let (sl, sh) = (r(sub(sx, 0, 1)), r(sub(sx, 1, 1)));
        let mag = self.v_bin(Opc::VAndB32, Opnd::Imm(0x7fff_ffff), sh);
        let zero_hi = self.mreg();
        self.valu(Opc::VCmp(0x4a), [r(zero_hi)], [Opnd::Imm(0), mag], 0);
        let inf_hi = self.mreg();
        self.valu(Opc::VCmp(0x4a), [r(inf_hi)], [Opnd::Imm(0x7ff0_0000), sh], 0);
        let lo0 = self.mreg();
        self.valu(Opc::VCmp(0x4a), [r(lo0)], [Opnd::Imm(0), sl], 0);
        let either = self.mreg();
        let (or, and) = (self.lm(Opc::SOrB32), self.lm(Opc::SAndB32));
        self.salu(or, [r(either)], [r(zero_hi), r(inf_hi)]);
        let keep = self.mreg();
        self.salu(and, [r(keep)], [r(either), r(lo0)]);
        let out_lo = self.v3(Opc::VCndmaskB32, r(sub(ret, 0, 1)), sl, r(keep), 0);
        let out_hi = self.v3(Opc::VCndmaskB32, r(sub(ret, 1, 1)), sh, r(keep), 0);
        self.canon64.insert(v);
        self.set(v, Val::D(out_lo, out_hi));
        Ok(())
    }

    fn fdiv64_op(&mut self, op: &Op) -> Result<(), CompileError> {
        let v = op.results[0];
        let (alo, ahi) = self.d(op.operands[0])?;
        let (blo, bhi) = self.d(op.operands[1])?;
        if let (Opnd::Imm(l), Opnd::Imm(h)) = (blo, bhi) {
            let bits = (h as u64) << 32 | l as u64;
            let exp = (bits >> 52 & 0x7ff) as i32;
            if bits & 0x000f_ffff_ffff_ffff == 0 && (1..=2045).contains(&exp) {
                let (k, neg) = (1023 - exp, bits >> 63 != 0);
                if k == 0 {
                    let hi = match ahi {
                        Opnd::Imm(x) if neg => Opnd::Imm(x ^ 0x8000_0000),
                        _ if neg => self.v_bin(Opc::VXorB32, Opnd::Imm(0x8000_0000), ahi),
                        _ => ahi,
                    };
                    if self.canon64.contains(&op.operands[0]) {
                        self.canon64.insert(v);
                    }
                    self.set(v, Val::D(alo, hi));
                    return Ok(());
                }
                let a = self.f64_operand(alo, ahi);
                let out = match (k, neg) {
                    (1, false) => self.v64(Opc::VAddF64, [a, a], 0),
                    (-1..=2, _) => {
                        let rbits = ((1023 + k) as u64) << 52 | (neg as u64) << 63;
                        let rc = self.f64_operand(Opnd::Imm(0), Opnd::Imm((rbits >> 32) as u32));
                        self.v64(Opc::VMulF64, [a, rc], 0)
                    }
                    _ => self.v64(Opc::VLdexpF64, [a, Opnd::Imm(k as u32)], if neg { M_NEG0 } else { 0 }),
                };
                self.canon64.insert(v);
                self.set(v, Val::D(r(sub(out, 0, 1)), r(sub(out, 1, 1))));
                return Ok(());
            }
        }
        let a = self.f64_operand(alo, ahi);
        let b = self.f64_operand(blo, bhi);
        let one = self.f64_operand(Opnd::Imm(0), Opnd::Imm(0x3ff0_0000));
        let den = self.vgpr(2);
        self.valu(Opc::VDivScaleF64, [r(den), NULL], [b, b, a], 0);
        let num = self.vgpr(2);
        let flag = self.mreg();
        self.valu(Opc::VDivScaleF64, [r(num), r(flag)], [a, b, a], 0);
        let rc = self.v64(Opc::VRcpF64, [r(den)], 0);
        let e0 = self.v64(Opc::VFmaF64, [r(den), r(rc), one], M_NEG0);
        let r1 = self.v64(Opc::VFmaF64, [r(rc), r(e0), r(rc)], 0);
        let e1 = self.v64(Opc::VFmaF64, [r(den), r(r1), one], M_NEG0);
        let r2 = self.v64(Opc::VFmaF64, [r(r1), r(e1), r(r1)], 0);
        let q = self.v64(Opc::VMulF64, [r(num), r(r2)], 0);
        let e2 = self.v64(Opc::VFmaF64, [r(den), r(q), r(num)], M_NEG0);
        self.emit(MInst::new(self.lm(Opc::SMovB32), [self.vcc()], [r(flag)]));
        let fm = self.v64(Opc::VDivFmasF64, [r(e2), r(r2), r(q)], 0);
        let out = self.v64(Opc::VDivFixupF64, [r(fm), b, a], 0);
        self.canon64.insert(v);
        self.set(v, Val::D(r(sub(out, 0, 1)), r(sub(out, 1, 1))));
        Ok(())
    }

    /// `arith.fdot2(a, b: f16x2 or bf16x2, c: f32)`, clamp off:
    /// `v_dot2_f32_f16` / `v_dot2_f32_bf16`.
    fn fdot2_op(&mut self, op: &Op) -> Result<(), CompileError> {
        // gfx950's DOT hazards are the MFMA-family rules M2 and M8 (target/gfx9/hazards.rs).
        let opc = match self.k.ty(op.operands[0]).elem() {
            Scalar::F16 => Opc::VDot2F32F16,
            Scalar::BF16 => Opc::VDot2F32Bf16,
            _ => return Err(unsupported("arith.fdot2 of pairs other than f16 or bf16")),
        };
        let a = self.tuple(op.operands[0])?;
        let b = self.tuple(op.operands[1])?;
        let c = self.w(op.operands[2])?;
        // VOP3P takes no literal.
        let c = match c {
            Opnd::Imm(x) if !(is_inline_int(x) || is_inline_f32(x)) => self.to_v(c),
            _ => c,
        };
        let dst = self.vgpr(1);
        self.valu(opc, [r(dst)], [r(a), r(b), c], 0);
        self.set(op.results[0], Val::W(r(dst)));
        Ok(())
    }

    /// `arith.not`: all bits flipped; a uniform compare flips its predicate.
    fn not_op(&mut self, op: &Op) -> Result<(), CompileError> {
        let v = op.results[0];
        let x = op.operands[0];
        let val = match self.k.ty(v).clone() {
            Type::Scalar(Scalar::I1) => match self.get(x)? {
                Val::C(c) if inverse_scmp(c.op).is_some() => {
                    Val::C(SCmp { op: inverse_scmp(c.op).expect("checked"), a: c.a, b: c.b })
                }
                _ => match self.mask(x)? {
                    Opnd::Imm(m) => Val::M(Opnd::Imm(!m)),
                    m => {
                        let dst = self.mreg();
                        self.salu(self.lm(Opc::SNotB32), [r(dst)], [m]);
                        Val::M(r(dst))
                    }
                },
            },
            Type::Scalar(Scalar::I32) => {
                let o = self.w(x)?;
                Val::W(self.not32(o, self.uni(v)))
            }
            Type::Scalar(Scalar::I64) => {
                let (lo, hi) = self.d(x)?;
                let uniform = self.uni(v);
                Val::D(self.not32(lo, uniform), self.not32(hi, uniform))
            }
            other => return Err(unsupported(format!("arith.not of {other:?}"))),
        };
        self.set(v, val);
        Ok(())
    }

    fn not32(&mut self, o: Opnd, uniform: bool) -> Opnd {
        if let Opnd::Imm(x) = o {
            return Opnd::Imm(!x);
        }
        let dst = if uniform { self.sreg(1) } else { self.vgpr(1) };
        if uniform {
            self.salu(Opc::SNotB32, [r(dst)], [o]);
        } else {
            self.valu(Opc::VNotB32, [r(dst)], [o], 0);
        }
        r(dst)
    }

    /// Element-wise `vector.add/sub/mul/fma`, and `arith.fadd/fsub/fmul/fma`
    /// on vectors: one VALU op per f32 or i32 element, one packed op per pair
    /// of f16 elements. A `vector.splat` operand is read as its scalar.
    fn vec_arith(&mut self, op: &Op) -> Result<(), CompileError> {
        #[derive(Clone, Copy)]
        enum Src {
            Tuple(VRef),
            Scalar(Opnd),
        }
        let v = op.results[0];
        let Type::Vec(elem, n) = *self.k.ty(v) else {
            return Err(unsupported(format!("{:?} of a scalar", op.kind)));
        };
        let kind = match op.kind {
            OpKind::VecAdd | OpKind::Fadd => OpKind::Fadd,
            OpKind::VecSub | OpKind::Fsub => OpKind::Fsub,
            OpKind::VecMul | OpKind::Fmul => OpKind::Fmul,
            OpKind::VecAnd => OpKind::And,
            OpKind::VecLshr => OpKind::Lshr,
            _ => OpKind::Fma,
        };
        if kind == OpKind::And && elem == Scalar::I16 {
            return self.and_i16x1(op);
        }
        let mut srcs = Vec::with_capacity(3);
        for &o in &op.operands {
            srcs.push(match self.splats.get(&o) {
                Some(&s) if elem.bytes() == 4 => Src::Scalar(s),
                _ if matches!(self.k.ty(o), Type::Vec(..)) => Src::Tuple(self.tuple(o)?),
                _ if elem.bytes() == 4 => Src::Scalar(self.w(o)?),
                _ => return Err(unsupported(format!("{:?} of an f16 vector and a scalar", op.kind))),
            });
        }
        let float = elem.is_float();
        let (dwords, opc) = match (elem, kind) {
            (Scalar::F32 | Scalar::I32, _) => (n as u8, None),
            (Scalar::F16, OpKind::Fadd) => (n.div_ceil(2) as u8, Some(Opc::VPkAddF16)),
            (Scalar::F16, OpKind::Fmul) => (n.div_ceil(2) as u8, Some(Opc::VPkMulF16)),
            (Scalar::F16, OpKind::Fma) => (n.div_ceil(2) as u8, Some(Opc::VPkFmaF16)),
            _ => return Err(unsupported(format!("{kind:?} of vectors of {elem:?}"))),
        };
        let dst = self.vgpr(dwords);
        for i in 0..dwords {
            let x: Vec<Opnd> = srcs
                .iter()
                .map(|s| match *s {
                    Src::Tuple(t) => r(sub(t, i, 1)),
                    Src::Scalar(o) => o,
                })
                .collect();
            let d = [r(sub(dst, i, 1))];
            if let Some(opc) = opc {
                self.valu(opc, d, &x[..], 0);
                continue;
            }
            // `v_lshrrev_b32` shifts its src1 (a VGPR) by its src0.
            if kind == OpKind::Lshr {
                let value = if self.is_v(x[0]) { x[0] } else { self.to_v(x[0]) };
                self.valu(Opc::VLshrrevB32, d, [x[1], value], 0);
                continue;
            }
            // VOP2 wants the VGPR in src1.
            let swap = !self.is_v(x[1]) && self.is_v(x[0]);
            match (kind, float) {
                (OpKind::Fma, true) => self.valu(Opc::VFmaF32, d, [x[0], x[1], x[2]], 0),
                (OpKind::Fma, false) => return Err(unsupported("integer vector.fma")),
                (OpKind::Fsub, _) => {
                    let (fwd, rev) = if float { (Opc::VSubF32, Opc::VSubrevF32) } else { (Opc::VSubNcU32, Opc::VSubrevNcU32) };
                    if swap {
                        self.valu(rev, d, [x[1], x[0]], 0);
                    } else {
                        self.valu(fwd, d, [x[0], x[1]], 0);
                    }
                }
                _ => {
                    let opc = match (kind, float) {
                        (OpKind::Fadd, true) => Opc::VAddF32,
                        (OpKind::Fmul, true) => Opc::VMulF32,
                        (OpKind::Fadd, false) => Opc::VAddNcU32,
                        (OpKind::And, _) => Opc::VAndB32,
                        _ => Opc::VMulLoU32,
                    };
                    let (a, b) = if swap { (x[1], x[0]) } else { (x[0], x[1]) };
                    self.valu(opc, d, [a, b], 0);
                }
            }
        }
        self.set(v, Val::T(dst));
        Ok(())
    }

    /// `vector.and` of two 1-lane i16 vectors (the keyless-row mask of a 16-bit
    /// O store): the AND of the zero-extended halves, whose high half is zero.
    fn and_i16x1(&mut self, op: &Op) -> Result<(), CompileError> {
        let uni = self.uni(op.results[0]);
        let mut x = [Opnd::Imm(0); 2];
        for (x, &o) in x.iter_mut().zip(&op.operands) {
            let (h, hi) = self.half(o)?;
            *x = self.widen16(h, hi, false, uni);
        }
        let out = match x {
            [Opnd::Imm(a), Opnd::Imm(b)] => Opnd::Imm(a & b),
            _ => self.int_bin(OpKind::And, x[0], x[1], !self.is_v(x[0]) && !self.is_v(x[1]), false)?,
        };
        self.set(op.results[0], Val::H(out, false));
        Ok(())
    }

    /// `vector.splat`: the scalar copied into every element.
    fn splat_op(&mut self, op: &Op) -> Result<(), CompileError> {
        let v = op.results[0];
        let Type::Vec(elem, n) = *self.k.ty(v) else {
            return Err(unsupported("vector.splat to a scalar"));
        };
        match elem.bytes() {
            2 if elem == Scalar::I16 && n == 1 => {
                let (o, hi) = self.half(op.operands[0])?;
                self.set(v, Val::H(o, hi));
            }
            4 => {
                let o = self.w(op.operands[0])?;
                let dst = self.vgpr(n as u8);
                for i in 0..n as u8 {
                    self.copy(sub(dst, i, 1), o);
                }
                self.splats.insert(v, o);
                self.set(v, Val::T(dst));
            }
            2 if elem == Scalar::F16 => {
                let h = self.half(op.operands[0])?;
                let dwords = n.div_ceil(2) as u8;
                let dst = self.vgpr(dwords);
                self.pack_halves(sub(dst, 0, 1), h, h);
                for i in 1..dwords {
                    self.copy(sub(dst, i, 1), r(sub(dst, 0, 1)));
                }
                self.set(v, Val::T(dst));
            }
            _ => return Err(unsupported(format!("vector.splat of {elem:?}"))),
        }
        Ok(())
    }

    /// `v`'s registers as one tuple in the class `v` lives in, for a
    /// reinterpretation that keeps uniform values in SGPRs.
    fn same_class_tuple(&mut self, v: ValueId) -> Result<VRef, CompileError> {
        match self.get(v)? {
            Val::T(t) | Val::W(Opnd::R(t)) | Val::H(Opnd::R(t), false) => Ok(t),
            Val::D(lo, hi) => {
                let class = if self.is_v(lo) || self.is_v(hi) || !self.uni(v) { Class::V } else { Class::S };
                Ok(self.pair(lo, hi, class))
            }
            Val::W(o @ Opnd::Imm(_)) | Val::H(o @ Opnd::Imm(_), false) => {
                let dst = if self.uni(v) { self.sreg(1) } else { self.vgpr(1) };
                self.copy(dst, o);
                Ok(dst)
            }
            _ => self.tuple(v),
        }
    }

    /// `vector.sum` of f32 elements: `((0 + e0) + e1) + ...`, in the order
    /// and from the +0 start the LLVM lowering uses.
    fn vec_sum(&mut self, op: &Op) -> Result<(), CompileError> {
        let v = op.results[0];
        let Type::Vec(Scalar::F32, n) = *self.k.ty(op.operands[0]) else {
            return Err(unsupported(format!("vector.sum of {:?}", self.k.ty(op.operands[0]))));
        };
        let t = self.tuple(op.operands[0])?;
        let mut acc = Opnd::Imm(0);
        for i in 0..n as u8 {
            acc = self.v_bin(Opc::VAddF32, acc, r(sub(t, i, 1)));
        }
        self.set(v, Val::W(acc));
        Ok(())
    }

    /// A `v_permlane*` lane select: an SGPR or an inline constant.
    fn lane_select(&mut self, v: ValueId) -> Result<Opnd, CompileError> {
        let o = self.w(v)?;
        Ok(match o {
            Opnd::Imm(x) if is_inline_int(x) => o,
            _ => self.to_s(o),
        })
    }

    /// `tile.permlanex16` (every lane reads lane `L ^ 16`) and
    /// `tile.permlane16(old, src, sel_lo, sel_hi) {fi, bound_ctrl}`.
    fn permlane_op(&mut self, op: &Op) -> Result<(), CompileError> {
        let v = op.results[0];
        let dst = self.vgpr(1);
        if op.kind == OpKind::Permlanex16 {
            let x = self.w(op.operands[0])?;
            let x = self.to_v(x);
            let sel = match self.lane_sel {
                Some(s) => s,
                None => {
                    let s = self.sreg(1);
                    self.lane_sel = Some(s);
                    s
                }
            };
            // bound_ctrl: a lane whose partner is inactive reads 0, so the
            // destination's old value is never used.
            let uses = [x, r(sel), Opnd::Imm(PERMLANEX16_SEL.1)];
            self.emit(MInst::new(Opc::VPermlanex16B32, [r(dst)], uses).with_mods(M_OPSEL_SRC1));
        } else {
            let old = self.w(op.operands[0])?;
            let src = self.w(op.operands[1])?;
            let src = self.to_v(src);
            let lo = self.lane_select(op.operands[2])?;
            let hi = self.lane_select(op.operands[3])?;
            let mut mods = 0;
            if op.bool_attr("fi") == Some(true) {
                mods |= M_OPSEL_SRC0;
            }
            if op.bool_attr("bound_ctrl") == Some(true) {
                mods |= M_OPSEL_SRC1;
            }
            // Lanes reading an inactive lane keep `old`: the destination is
            // also read (the fourth use, not encoded).
            self.copy(dst, old);
            self.emit(MInst::new(Opc::VPermlane16B32, [r(dst)], [src, lo, hi, r(dst)]).with_mods(mods));
        }
        self.set(v, Val::W(r(dst)));
        Ok(())
    }

    /// A packed f16 pair (`find_f16_packs`) built in the two halves of one
    /// register: two conversions as `PACK_F16`, two products as
    /// `v_fma_mixlo/mixhi_f16` (as LLVM selects them), else the halves
    /// joined with `v_perm_b32`.
    fn pack_op(&mut self, op: &Op) -> Result<(), CompileError> {
        let v = op.results[0];
        let parts = self.packs[&v];
        let dst = self.vgpr(1);
        match parts {
            [PackPart::Cvt(a), PackPart::Cvt(b)] => {
                let (a, b) = (self.w(a)?, self.w(b)?);
                self.emit(MInst::new(Opc::PackF16, [r(dst)], [a, b]));
            }
            [PackPart::Mix(a, b), PackPart::Mix(c, d)] => {
                let (a, b) = (self.vop3p_src(a)?, self.vop3p_src(b)?);
                self.valu(Opc::VFmaMixloF16, [r(dst)], [a, b, Opnd::Imm(0)], 0);
                let (c, d) = (self.vop3p_src(c)?, self.vop3p_src(d)?);
                self.valu(Opc::VFmaMixhiF16, [r(dst)], [c, d, Opnd::Imm(0), r(dst)], 0);
            }
            _ => {
                let lo = self.pack_half(parts[0])?;
                let hi = self.pack_half(parts[1])?;
                self.pack_halves(dst, lo, hi);
            }
        }
        self.set(v, Val::W(r(dst)));
        Ok(())
    }

    fn pack_half(&mut self, part: PackPart) -> Result<(Opnd, bool), CompileError> {
        Ok(match part {
            PackPart::Half(h) => self.half(h)?,
            PackPart::Cvt(f) => {
                let x = self.w(f)?;
                let t = self.vgpr(1);
                self.valu(Opc::VCvtF16F32, [r(t)], [x], 0);
                (r(t), false)
            }
            PackPart::Mix(a, b) => {
                let (a, b) = (self.vop3p_src(a)?, self.vop3p_src(b)?);
                let t = self.vgpr(1);
                self.valu(Opc::VFmaMixloF16, [r(t)], [a, b, Opnd::Imm(0)], 0);
                (r(t), false)
            }
        })
    }

    /// `v` as a VOP3P source, which takes no literal.
    fn vop3p_src(&mut self, v: ValueId) -> Result<Opnd, CompileError> {
        let o = self.w(v)?;
        Ok(self.vop3p_opnd(o))
    }

    fn vop3p_opnd(&mut self, o: Opnd) -> Opnd {
        match o {
            Opnd::Imm(x) if !(is_inline_int(x) || is_inline_f32(x)) => self.to_v(o),
            _ => o,
        }
    }

    /// `vector.trunc_f32_to` f16 of an f32 vector product (`find_trunc_products`):
    /// every element rounded once, by `v_fma_mixlo/mixhi_f16(a, b, 0)` as LLVM
    /// selects it.
    fn trunc_mix(&mut self, op: &Op) -> Result<(), CompileError> {
        let v = op.results[0];
        let (a, b) = self.trunc_mul[&v];
        let Type::Vec(_, n) = *self.k.ty(a) else { unreachable!("find_trunc_products takes vectors") };
        let n = n as u8;
        let mut elems = Vec::with_capacity(2);
        for x in [a, b] {
            elems.push(match self.splats.get(&x) {
                Some(&o) => vec![o; n as usize],
                None => {
                    let t = self.tuple(x)?;
                    (0..n).map(|i| r(sub(t, i, 1))).collect()
                }
            });
        }
        let dst = self.vgpr(n / 2);
        for i in 0..n {
            let d = sub(dst, i / 2, 1);
            let (p, q) = (self.vop3p_opnd(elems[0][i as usize]), self.vop3p_opnd(elems[1][i as usize]));
            if i % 2 == 0 {
                self.valu(Opc::VFmaMixloF16, [r(d)], [p, q, Opnd::Imm(0)], 0);
            } else {
                self.valu(Opc::VFmaMixhiF16, [r(d)], [p, q, Opnd::Imm(0), r(d)], 0);
            }
        }
        self.set(v, Val::T(dst));
        Ok(())
    }

    /// A scalar f16 conversion of an f32 product or FMA (`find_scalar_trunc_mix`): one `v_fma_mixlo_f16` of the
    /// factors and the addend (-0.0 for a product, so that a negative zero product stays one), which rounds the
    /// exact result to f16 once, as LLVM selects `fptrunc (fma a, b, c)` and `fptrunc (fmul a, b)`.
    fn scalar_trunc_mix(&mut self, op: &Op) -> Result<(), CompileError> {
        let v = op.results[0];
        let (a, b, c) = self.scalar_mix[&v];
        let mut mods = 0;
        let mut src = |this: &mut Self, i: u32, x: ValueId| -> Result<Opnd, CompileError> {
            // An `arith.fneg` read by FMAs only is never emitted: its operand comes with a negation modifier.
            let o = match this.fneg_fma.get(&x) {
                Some(&y) => {
                    mods |= M_NEG0 << i;
                    this.w(y)?
                }
                None => this.w(x)?,
            };
            Ok(this.vop3p_opnd(o))
        };
        let (a, b) = (src(self, 0, a)?, src(self, 1, b)?);
        let c = match c {
            Some(c) => src(self, 2, c)?,
            None => {
                mods |= M_NEG2;
                Opnd::Imm(0)
            }
        };
        let dst = self.vgpr(1);
        self.valu(Opc::VFmaMixloF16, [r(dst)], [a, b, c], mods);
        self.set(v, Val::H(r(dst), false));
        Ok(())
    }

    /// `tile.wave_any(p)` / `tile.wave_all(p)`: whether some / every lane of
    /// the wave has `p != 0`; all of them must be active for `wave_all`, as
    /// in the LLVM lowering (ballot == full wave mask).
    fn vote_op(&mut self, op: &Op) -> Result<(), CompileError> {
        let lanes = self.vote_lanes(op.operands[0])?;
        let (test, against) = if op.kind == OpKind::WaveAny {
            (Opc::SCmpLgU32, Opnd::Imm(0))
        } else {
            (Opc::SCmpEqU32, Opnd::Imm(u32::MAX))
        };
        self.salu(self.lm(test), [], [lanes, against]);
        let dst = self.sreg(1);
        self.salu(Opc::SCselectB32, [r(dst)], [Opnd::Imm(1), Opnd::Imm(0)]);
        self.set(op.results[0], Val::W(r(dst)));
        Ok(())
    }

    /// `tile.wave_ballot(p)`: the lanes with `p != 0` as an i64 mask (inactive lanes 0), as
    /// `llvm.amdgcn.ballot.i64` selects it; a wave32 target's high half is 0.
    fn ballot_op(&mut self, op: &Op) -> Result<(), CompileError> {
        let lanes = self.vote_lanes(op.operands[0])?;
        let dst = self.sreg(2);
        if self.t.lane_mask_dwords == 2 {
            self.salu(self.lm(Opc::SMovB32), [r(dst)], [lanes]);
        } else {
            self.salu(Opc::SMovB32, [r(sub(dst, 0, 1))], [lanes]);
            self.salu(Opc::SMovB32, [r(sub(dst, 1, 1))], [Opnd::Imm(0)]);
        }
        self.set(op.results[0], Val::D(r(sub(dst, 0, 1)), r(sub(dst, 1, 1))));
        Ok(())
    }

    /// The lane mask of `p != 0` over the active lanes (a vote's or a ballot's operand).
    fn vote_lanes(&mut self, p: ValueId) -> Result<Opnd, CompileError> {
        let lanes = if let Some(&(c, t, f)) = self.vote_sel.get(&p) {
            // p = select(c, t, f): the lanes where p != 0 are c's or its complement's.
            match (t, f) {
                (true, true) => self.exec(),
                (false, false) => Opnd::Imm(0),
                (true, false) => {
                    let m = self.mask(c)?;
                    self.m_bin(Opc::SAndB32, m, self.exec())
                }
                (false, true) => {
                    let m = self.mask(c)?;
                    self.m_bin(Opc::SAndNot1B32, self.exec(), m)
                }
            }
        } else if *self.k.ty(p) == Type::Scalar(Scalar::I1) {
            let m = self.mask(p)?;
            self.m_bin(Opc::SAndB32, m, self.exec())
        } else {
            let x = self.w(p)?;
            let m = self.mreg();
            self.valu(Opc::VCmp(0x4d), [r(m)], [Opnd::Imm(0), x], 0);
            r(m)
        };
        Ok(lanes)
    }

    /// Legalized `memref.global_atomic_add` of an i32 or f32: the returning
    /// form (GLC) only when the old value is used, and fences around it for
    /// the orderings above monotonic.
    fn atomic_add_op(&mut self, op: &Op) -> Result<(), CompileError> {
        let v = op.results[0];
        let (&value, address) = op.operands.split_last().expect("atomic has a value");
        let (plain, returning) = match self.k.ty(value).elem() {
            Scalar::I32 => (Opc::GAtomicAddU32, Opc::GAtomicAddU32Rtn),
            Scalar::F32 => (Opc::GAtomicAddF32, Opc::GAtomicAddF32Rtn),
            Scalar::F16 if self.t.target == Target::Gfx950 && *self.k.ty(value) == Type::Vec(Scalar::F16, 2) => {
                crate::target::gfx9::conv_ops::pk_add_f16()
            }
            Scalar::BF16 if self.t.target == Target::Gfx950 && *self.k.ty(value) == Type::Vec(Scalar::BF16, 2) => {
                crate::target::gfx9::conv_ops::pk_add_bf16()
            }
            other => return Err(unsupported(format!("memref.global_atomic_add of {other:?}"))),
        };
        let (release, acquire) = match op.str_attr("ordering").unwrap_or("monotonic") {
            "monotonic" => (false, false),
            "release" => (true, false),
            "acquire" => (false, true),
            "acq_rel" | "seq_cst" => (true, true),
            other => return Err(unsupported(format!("memref.global_atomic_add ordering {other}"))),
        };
        let data = self.w(value)?;
        if self.t.target == Target::Gfx950 && plain == Opc::GAtomicAddU32 && address.iter().all(|&a| self.uni(a)) {
            return self.reduced_atomic_add(op, data, (release, acquire));
        }
        let data = self.to_v(data);
        let (mut uses, mods) = self.global_addr(address)?;
        uses.push(data);
        let offset = op.int_attr("offset").unwrap_or(0);
        let mem = super::alias::op_tag(&self.mem_tags, op);
        if release {
            self.memory_fence("system", false)?;
        }
        if self.uses[v.0 as usize] > 0 {
            let dst = self.vgpr(1);
            self.emit(MInst::new(returning, [r(dst)], uses).with_imm(offset).with_mods(mods | M_GLC).with_mem(mem));
            self.set(v, Val::W(r(dst)));
        } else {
            self.emit(MInst::new(plain, [], uses).with_imm(offset).with_mods(mods).with_mem(mem));
        }
        if acquire {
            self.memory_fence("system", true)?;
        }
        Ok(())
    }

    /// `atomic_add_op` of an i32 at a uniform address on gfx950: one atomic per
    /// wave (`gfx9::atomics`), its blocks appended after the current one.
    fn reduced_atomic_add(&mut self, op: &Op, data: Opnd, (release, acquire): (bool, bool)) -> Result<(), CompileError> {
        let v = op.results[0];
        let address = &op.operands[..op.operands.len() - 1];
        let (uses, mods) = self.global_addr(address)?;
        let offset = op.int_attr("offset").unwrap_or(0);
        let mem = super::alias::op_tag(&self.mem_tags, op);
        if release {
            self.memory_fence("system", false)?;
        }
        let result = (self.uses[v.0 as usize] > 0).then(|| self.vgpr(1));
        let uniform = !self.is_v(data);
        let atomic = |data: Opnd, dst: Option<VRef>| {
            let mut operands = uses.clone();
            operands.push(data);
            match dst {
                Some(dst) => MInst::new(Opc::GAtomicAddU32Rtn, [r(dst)], operands).with_mods(mods | M_GLC),
                None => MInst::new(Opc::GAtomicAddU32, [], operands).with_mods(mods),
            }
            .with_imm(offset)
            .with_mem(mem)
        };
        let lowered = crate::target::gfx9::atomics::reduced_add(data, uniform, result, |class, n| self.vreg(class, n, n.min(2)), atomic);
        let mut at = vec![self.cur];
        for &in_loop in &lowered.in_loop[1..] {
            self.depth += u32::from(in_loop);
            at.push(self.new_block());
            self.depth -= u32::from(in_loop);
        }
        for (block, insts) in lowered.blocks.into_iter().enumerate() {
            for mut inst in insts {
                if inst.op.flags() & F_BRANCH != 0 {
                    inst.imm = at[inst.imm as usize] as i64;
                }
                inst.loc = self.cur_loc;
                self.f.blocks[at[block]].insts.push(inst);
            }
        }
        if let Some(res) = result {
            self.set(v, Val::W(r(res)));
        }
        if acquire {
            self.memory_fence("system", true)?;
        }
        Ok(())
    }

    /// A gfx11 memory fence at `scope`: every earlier load and store completes
    /// (`insert_waitcnt` drains the loads before the store wait); an acquire
    /// then invalidates the caches below the scope (L0 is per CU, and a
    /// workgroup spans both CUs of a WGP).
    fn memory_fence(&mut self, scope: &str, acquire: bool) -> Result<(), CompileError> {
        if self.t.target == Target::Gfx950 {
            for inst in isel_hooks::fence(scope, acquire)? {
                self.emit(inst);
            }
            return Ok(());
        }
        self.gfx11_only("memory fences")?;
        let l1 = match scope {
            "agent" | "system" => true,
            "workgroup" => false,
            other => return Err(unsupported(format!("memory fence scope {other}"))),
        };
        self.emit(MInst::new(Opc::SWaitcntVscnt, [NULL], []));
        if acquire {
            if l1 {
                self.emit(MInst::new(Opc::BufferGl1Inv, [], []));
            }
            self.emit(MInst::new(Opc::BufferGl0Inv, [], []));
        }
        Ok(())
    }

    fn half(&mut self, v: ValueId) -> Result<(Opnd, bool), CompileError> {
        match self.get(v)? {
            Val::H(o, hi) => Ok((o, hi)),
            Val::W(o) => Ok((o, false)),
            Val::T(t) if t.n == 1 => Ok((r(t), false)),
            other => Err(unsupported(format!("{other:?} is not an f16 value"))),
        }
    }

    /// Every element of an f16 scalar or vector as (dword, high half).
    fn f16_elems(&mut self, v: ValueId) -> Result<Vec<(Opnd, bool)>, CompileError> {
        let n = match self.k.ty(v) {
            Type::Vec(_, n) => *n as u8,
            _ => 1,
        };
        if n == 1 {
            return Ok(vec![self.half(v)?]);
        }
        let t = self.tuple(v)?;
        Ok((0..n).map(|i| (r(sub(t, i / 2, 1)), i % 2 == 1)).collect())
    }

    /// `dst = {lo half, hi half}` with v_perm_b32.
    fn pack_halves(&mut self, dst: VRef, lo: (Opnd, bool), hi: (Opnd, bool)) {
        if let (Opnd::R(a), Opnd::R(b)) = (lo.0, hi.0) {
            if a == b && !lo.1 && hi.1 {
                self.copy(dst, lo.0);
                return;
            }
        }
        let lo_src = self.to_v(lo.0);
        let hi_src = self.to_v(hi.0);
        let lo_byte = if lo.1 { 2 } else { 0 };
        let hi_byte = if hi.1 { 6 } else { 4 };
        let sel = lo_byte | (lo_byte + 1) << 8 | hi_byte << 16 | (hi_byte + 1) << 24;
        self.valu(Opc::VPermB32, [r(dst)], [hi_src, lo_src, Opnd::Imm(sel)], 0);
    }

    /// f64 add, subtract (an add of the negated second source), multiply,
    /// maxnum, minnum and fma on register pairs. As for f32, a maxnum or
    /// minnum source that may be a signaling NaN is quieted first
    /// (`v_max_f64 x, x`), as LLVM does; f64 arithmetic results are already quiet.
    fn f64_op(&mut self, op: &Op) -> Result<(), CompileError> {
        let v = op.results[0];
        let mut srcs = Uses::new();
        for &x in &op.operands {
            let (lo, hi) = self.d(x)?;
            let mut s = self.f64_operand(lo, hi);
            if matches!(op.kind, OpKind::Fmax | OpKind::Fmin) && !self.canon64.contains(&x) {
                s = match (lo, hi) {
                    (Opnd::Imm(l), Opnd::Imm(h)) => {
                        let bits = (h as u64) << 32 | l as u64;
                        let snan = bits & 0x7ff8_0000_0000_0000 == 0x7ff0_0000_0000_0000 && bits & 0x000f_ffff_ffff_ffff != 0;
                        let q = if snan { bits | 0x0008_0000_0000_0000 } else { bits };
                        self.f64_operand(Opnd::Imm(q as u32), Opnd::Imm((q >> 32) as u32))
                    }
                    _ => {
                        let dst = self.vgpr(2);
                        self.valu(Opc::VMaxF64, [r(dst)], [s, s], 0);
                        r(dst)
                    }
                };
            }
            srcs.push(s);
        }
        let (opc, mods) = match op.kind {
            OpKind::Fadd => (Opc::VAddF64, 0),
            OpKind::Fsub => (Opc::VAddF64, M_NEG1),
            OpKind::Fmul => (Opc::VMulF64, 0),
            OpKind::Fmax => (Opc::VMaxF64, 0),
            OpKind::Fmin => (Opc::VMinF64, 0),
            _ => (Opc::VFmaF64, 0),
        };
        let dst = self.vgpr(2);
        self.valu(opc, [r(dst)], srcs, mods);
        self.canon64.insert(v);
        self.set(v, Val::D(r(sub(dst, 0, 1)), r(sub(dst, 1, 1))));
        Ok(())
    }

    /// The 16-bit integer in one half of `o`, zero- or sign-extended to 32
    /// bits; the other half may hold anything.
    fn widen16(&mut self, o: Opnd, hi: bool, signed: bool, uniform: bool) -> Opnd {
        if let Opnd::Imm(c) = o {
            let h = if hi { c >> 16 } else { c & 0xffff };
            return Opnd::Imm(if signed { h as u16 as i16 as i32 as u32 } else { h });
        }
        if uniform && !self.is_v(o) {
            return match (hi, signed) {
                (false, false) => self.s_bin(Opc::SAndB32, o, Opnd::Imm(0xffff)),
                (true, false) => self.s_bin(Opc::SLshrB32, o, Opnd::Imm(16)),
                (true, true) => self.s_bin(Opc::SAshrI32, o, Opnd::Imm(16)),
                (false, true) => {
                    let up = self.s_bin(Opc::SLshlB32, o, Opnd::Imm(16));
                    self.s_bin(Opc::SAshrI32, up, Opnd::Imm(16))
                }
            };
        }
        if let (false, false, Opnd::R(x)) = (hi, signed, o) {
            if x.off == 0 && x.n == 1 && self.zero_hi16.contains(&x.reg) {
                return o;
            }
        }
        match (hi, signed) {
            (false, false) => self.v_bin(Opc::VAndB32, Opnd::Imm(0xffff), o),
            (true, false) => self.v_bin(Opc::VLshrrevB32, Opnd::Imm(16), o),
            (true, true) => self.v_bin(Opc::VAshrrevI32, Opnd::Imm(16), o),
            (false, true) => self.v3(Opc::VBfeI32, o, Opnd::Imm(0), Opnd::Imm(16), 0),
        }
    }

    /// An i8 as (operand, byte index).
    fn byte(&mut self, v: ValueId) -> Result<(Opnd, u8), CompileError> {
        match self.get(v)? {
            Val::B(o, k) => Ok((o, k)),
            Val::W(o) => Ok((o, 0)),
            Val::T(t) if t.n == 1 => Ok((r(t), 0)),
            other => Err(unsupported(format!("{other:?} is not an i8 value"))),
        }
    }

    /// Bit 0 of `x` as a boolean: a uniform compare of an SGPR, else a lane mask.
    fn low_bit_mask(&mut self, x: Opnd, uniform: bool) -> Val {
        if let Opnd::Imm(c) = x {
            return Val::M(Opnd::Imm(if c & 1 != 0 { u32::MAX } else { 0 }));
        }
        if uniform && !self.is_v(x) {
            let bit = self.s_bin(Opc::SAndB32, x, Opnd::Imm(1));
            return Val::C(SCmp { op: Opc::SCmpLgU32, a: bit, b: Opnd::Imm(0) });
        }
        let bit = self.v_bin(Opc::VAndB32, Opnd::Imm(1), x);
        let dst = self.mreg();
        self.valu(Opc::VCmp(0x4d), [r(dst)], [bit, Opnd::Imm(0)], 0);
        Val::M(r(dst))
    }

    /// The data operand and opcode storing byte `k` of `o`: `plain` stores
    /// bits 7:0, `hi` (the d16_hi form) bits 23:16.
    fn byte_store(&mut self, o: Opnd, k: u8, plain: Opc, hi: Opc) -> (Opnd, Opc) {
        let o = self.to_v(o);
        match k {
            0 => (o, plain),
            2 => (o, hi),
            1 => (self.v_bin(Opc::VLshrrevB32, Opnd::Imm(8), o), plain),
            _ => (self.v_bin(Opc::VLshrrevB32, Opnd::Imm(8), o), hi),
        }
    }

    /// Byte `k` of `o` zero- or sign-extended to 32 bits.
    fn widen8(&mut self, o: Opnd, k: u8, signed: bool, uniform: bool) -> Opnd {
        let shift = 8 * k as u32;
        if let Opnd::Imm(c) = o {
            let b = (c >> shift) & 0xff;
            return Opnd::Imm(if signed { b as u8 as i8 as i32 as u32 } else { b });
        }
        if uniform && !self.is_v(o) {
            return match (signed, k) {
                (false, 0) => self.s_bin(Opc::SAndB32, o, Opnd::Imm(0xff)),
                (false, 3) => self.s_bin(Opc::SLshrB32, o, Opnd::Imm(24)),
                (false, _) => self.s_bin(Opc::SBfeU32, o, Opnd::Imm(8 << 16 | shift)),
                (true, _) => {
                    let up = if k == 3 { o } else { self.s_bin(Opc::SLshlB32, o, Opnd::Imm(24 - shift)) };
                    self.s_bin(Opc::SAshrI32, up, Opnd::Imm(24))
                }
            };
        }
        match (signed, k) {
            (false, 0) => self.v_bin(Opc::VAndB32, Opnd::Imm(0xff), o),
            (false, 3) => self.v_bin(Opc::VLshrrevB32, Opnd::Imm(24), o),
            (true, 3) => self.v_bin(Opc::VAshrrevI32, Opnd::Imm(24), o),
            (false, _) => self.v3(Opc::VBfeU32, o, Opnd::Imm(shift), Opnd::Imm(8), 0),
            (true, _) => self.v3(Opc::VBfeI32, o, Opnd::Imm(shift), Opnd::Imm(8), 0),
        }
    }

    /// `dst = bytes[0] | bytes[1] << 8 | ...` (missing bytes are zero), each
    /// byte an (operand, byte index): one v_perm_b32 when the bytes come from
    /// at most two registers, else two pairs and their merge.
    fn pack_bytes(&mut self, dst: VRef, bytes: &[(Opnd, u8)]) {
        let bytes: Vec<(Opnd, u8)> = bytes.iter().map(|&(o, k)| (self.to_v(o), k)).collect();
        let mut srcs: Vec<Opnd> = Vec::new();
        for &(o, _) in &bytes {
            if !srcs.contains(&o) {
                srcs.push(o);
            }
        }
        if srcs.len() > 2 {
            let (lo, hi) = (self.vgpr(1), self.vgpr(1));
            self.pack_bytes(lo, &bytes[..2]);
            self.pack_bytes(hi, &bytes[2..]);
            self.valu(Opc::VPermB32, [r(dst)], [r(hi), r(lo), Opnd::Imm(0x0504_0100)], 0);
            return;
        }
        if bytes.len() == 4 && srcs.len() == 1 && bytes.iter().enumerate().all(|(i, &(_, k))| k as usize == i) {
            self.copy(dst, srcs[0]);
            return;
        }
        // v_perm_b32 numbers src1's bytes 0-3 and src0's bytes 4-7; 0x0c is zero.
        let (hi_src, lo_src) = (srcs[0], *srcs.last().expect("at least one byte"));
        let mut sel = 0x0c0c_0c0cu32;
        for (i, &(o, k)) in bytes.iter().enumerate() {
            let at = if o == lo_src { k as u32 } else { 4 + k as u32 };
            sel = sel & !(0xff << (8 * i)) | at << (8 * i);
        }
        self.valu(Opc::VPermB32, [r(dst)], [hi_src, lo_src, Opnd::Imm(sel)], 0);
    }

    /// `fpext bfloat to float` of the bf16 in one half of `src`: its bits
    /// become the f32's high half; a signaling NaN stays signaling.
    fn bf16_to_f32(&mut self, src: Opnd, hi: bool) -> Opnd {
        if hi {
            self.v_bin(Opc::VAndB32, Opnd::Imm(0xffff_0000), src)
        } else {
            self.v_bin(Opc::VLshlrevB32, Opnd::Imm(16), src)
        }
    }

    /// `fptrunc float to bfloat` as LLVM selects it for gfx11, which has no
    /// bf16 convert: `x + 0x7fff + bit 16 of x` rounds to nearest even, and a
    /// NaN becomes `x | 0x400000`. The bf16 is the high half of the result.
    fn f32_to_bf16(&mut self, x: Opnd) -> (Opnd, bool) {
        if let Opnd::Imm(bits) = x {
            return (Opnd::Imm(f32_to_bf16_bits(f32::from_bits(bits)) as u32), false);
        }
        let x = self.to_v(x);
        let lsb = self.v3(Opc::VBfeU32, x, Opnd::Imm(16), Opnd::Imm(1), 0);
        let quiet = self.v_bin(Opc::VOrB32, Opnd::Imm(0x40_0000), x);
        let nan = self.mreg();
        self.valu(Opc::VCmp(0x18), [r(nan)], [x, x], 0);
        let rounded = self.v3(Opc::VAdd3U32, lsb, x, Opnd::Imm(0x7fff), 0);
        (self.v3(Opc::VCndmaskB32, rounded, quiet, r(nan), 0), true)
    }

    /// A scalar f16 add, subtract or multiply on gfx950, which has no scalar
    /// f16 VALU rows: the packed instruction, whose low half is the f16
    /// result; an operand in a high half moves to the low one first.
    fn f16_scalar(&mut self, op: &Op) -> Result<(), CompileError> {
        let mut low = |v: ValueId| -> Result<Opnd, CompileError> {
            let (o, hi) = self.half(v)?;
            Ok(if hi { self.v_bin(Opc::VLshrrevB32, Opnd::Imm(16), o) } else { self.to_v(o) })
        };
        let (a, b) = (low(op.operands[0])?, low(op.operands[1])?);
        let (opc, mods) = match op.kind {
            OpKind::Fmul => (Opc::VPkMulF16, 0),
            OpKind::Fsub => (Opc::VPkAddF16, M_NEG1),
            _ => (Opc::VPkAddF16, 0),
        };
        let dst = self.vgpr(1);
        self.valu(opc, [r(dst)], [a, b], mods);
        self.set(op.results[0], Val::H(r(dst), false));
        Ok(())
    }

    /// `tile.mma` as one WMMA: `accumulate` writes D over C when this is C's
    /// last use (the copy coalesces away), `early` a fresh D otherwise.
    fn wmma(&mut self, op: &Op, accumulate: Opc, early: Opc, mods: u32) -> Result<(), CompileError> {
        self.gfx11_only("tile.mma")?;
        let a = self.tuple(op.operands[0])?;
        let b = self.tuple(op.operands[1])?;
        let c = self.tuple(op.operands[2])?;
        let d = self.vgpr(8);
        if self.uses[op.operands[2].0 as usize] == 1 {
            self.copy(d, r(c));
            self.emit(MInst::new(accumulate, [r(d)], [r(a), r(b), r(d)]).with_mods(mods));
        } else {
            self.emit(MInst::new(early, [r(d)], [r(a), r(b), r(c)]).with_mods(mods));
        }
        self.set(op.results[0], Val::T(d));
        Ok(())
    }

    fn soffset(&mut self, v: ValueId) -> Result<Opnd, CompileError> {
        let o = self.w(v)?;
        Ok(match o {
            Opnd::Imm(x) if is_inline_int(x) => o,
            _ => self.to_s(o),
        })
    }

    /// `(voffset, rsrc, soffset)` of a buffer access.
    fn buffer_operands(&mut self, op: &Op) -> Result<Uses, CompileError> {
        let rsrc = self.tuple(op.operands[0])?;
        let voff = self.w(op.operands[1])?;
        let voff = self.to_v(voff);
        let soff = self.soffset(op.operands[2])?;
        Ok([voff, r(rsrc), soff].into())
    }

    /// One element through a bounds-checked buffer: a 16-bit element with
    /// `buffer_load_u16` (or a d16 load into the half a vector insert takes
    /// it to), a 32-bit one with `buffer_load_b32`. An access past the
    /// buffer reads zero element by element, as the reference's i16/i32
    /// intrinsics do.
    fn buffer_load(&mut self, op: &Op) -> Result<(), CompileError> {
        let v = op.results[0];
        let uses = self.buffer_operands(op)?;
        let offset = op.int_attr("offset").unwrap_or(0);
        let mem = super::alias::op_tag(&self.mem_tags, op);
        let (opc, val): (Opc, fn(VRef) -> Val) = match self.k.ty(v) {
            Type::Scalar(s) if s.bytes() == 2 => {
                if self.gathers.contains(&v) {
                    self.deferred.insert(v, Deferred::Buffer(uses, offset, mem));
                    return Ok(());
                }
                (Opc::BufLoadU16, |d| Val::H(r(d), false))
            }
            Type::Scalar(s) if s.bytes() == 4 => (Opc::BufLoadB32, |d| Val::W(r(d))),
            other => return Err(unsupported(format!("scalar buffer load of {other:?}"))),
        };
        let dst = self.vgpr(1);
        self.emit(MInst::new(opc, [r(dst)], uses).with_imm(offset).with_mem(mem));
        if opc == Opc::BufLoadU16 && super::lever("u16zext") {
            self.zero_hi16.insert(dst.reg);
        }
        self.set(v, val(dst));
        Ok(())
    }

    fn buffer_store(&mut self, op: &Op) -> Result<(), CompileError> {
        let value = op.operands[3];
        let ty = self.k.ty(value).clone();
        let bytes = match &ty {
            Type::Vec(e, n) => e.bytes() * n,
            other => other.elem().bytes(),
        };
        let (opc, data) = match bytes {
            2 => {
                let (o, hi) = self.half(value)?;
                (if hi { Opc::BufStoreD16HiB16 } else { Opc::BufStoreB16 }, o)
            }
            4 => (Opc::BufStoreB32, self.w(value)?),
            _ => return Err(unsupported(format!("scalar buffer store of {ty:?}"))),
        };
        let data = self.to_v(data);
        let at = self.buffer_operands(op)?;
        let mem = super::alias::op_tag(&self.mem_tags, op);
        self.emit(MInst::new(opc, [], [data, at[0], at[1], at[2]]).with_imm(op.int_attr("offset").unwrap_or(0)).with_mem(mem));
        Ok(())
    }

    /// `ds_add_u32` / `ds_add_f32`, the returning form when the old value is used.
    fn lds_atomic_add(&mut self, op: &Op) -> Result<(), CompileError> {
        let v = op.results[0];
        let float = match self.k.ty(v) {
            Type::Scalar(Scalar::I32) => false,
            Type::Scalar(Scalar::F32) => true,
            other => return Err(unsupported(format!("LDS atomic add of {other:?}"))),
        };
        let (addr, offset) = self.lds_addr(op.operands[0], op.operands[1], op.int_attr("offset").unwrap_or(0))?;
        let data = self.w(op.operands[2])?;
        let data = self.to_v(data);
        if self.uses[v.0 as usize] == 0 {
            let opc = if float { Opc::DsAddF32 } else { Opc::DsAddU32 };
            self.emit(MInst::new(opc, [], [addr, data]).with_imm(offset));
        } else {
            let opc = if float { Opc::DsAddRtnF32 } else { Opc::DsAddRtnU32 };
            let dst = self.vgpr(1);
            self.emit(MInst::new(opc, [r(dst)], [addr, data]).with_imm(offset));
            self.set(v, Val::W(r(dst)));
        }
        Ok(())
    }

    fn sign_hi(&mut self, lo: Opnd, v: ValueId) -> Opnd {
        if self.facts.nonneg(v) {
            return Opnd::Imm(0);
        }
        match lo {
            Opnd::Imm(x) => Opnd::Imm(((x as i32) >> 31) as u32),
            _ if self.is_v(lo) => self.v_bin(Opc::VAshrrevI32, Opnd::Imm(31), lo),
            _ => self.s_bin(Opc::SAshrI32, lo, Opnd::Imm(31)),
        }
    }

    fn int_op(&mut self, op: &Op) -> Result<(), CompileError> {
        let v = op.results[0];
        let ty = self.k.ty(v).clone();
        let uniform = self.uni(v);
        if let Some(&(lo, hi)) = self.chains.packs.get(&v) {
            let (lo, hi) = (self.half(lo)?, self.half(hi)?);
            let dst = self.vgpr(1);
            self.pack_halves(dst, lo, hi);
            self.set(v, Val::W(r(dst)));
            return Ok(());
        }
        if matches!(ty, Type::Scalar(s) if s == Scalar::I16 || s.is_byte()) {
            return Err(unsupported(format!("{ty:?} {:?}", op.kind)));
        }
        match ty {
            Type::Scalar(Scalar::I1) if self.chains.finite.contains_key(&v) => {
                let x = self.w(self.chains.finite[&v])?;
                let dst = self.mreg();
                // Negative and positive normals, denormals and zeros.
                self.valu(Opc::VCmp(VCMP_CLASS_F32), [r(dst)], [x, Opnd::Imm(0x1f8)], 0);
                self.set(v, Val::M(r(dst)));
            }
            Type::Scalar(Scalar::I1) => {
                let a = self.mask(op.operands[0])?;
                let b = self.mask(op.operands[1])?;
                let opc = match op.kind {
                    OpKind::And => Opc::SAndB32,
                    OpKind::Or => Opc::SOrB32,
                    OpKind::Xor => Opc::SXorB32,
                    other => return Err(unsupported(format!("i1 {other:?}"))),
                };
                let out = self.m_bin(opc, a, b);
                self.set(v, Val::M(out));
            }
            // Only the low dword is read (`low_i64`): a 32-bit op, the high dword 0 which no use reads.
            Type::Scalar(Scalar::I64) if self.lds_dma.low_int.contains(&v) => {
                let a = self.lo_dword(op.operands[0])?;
                let b = self.lo_dword(op.operands[1])?;
                let lo = self.int_bin(op.kind, a, b, uniform, false)?;
                self.set(v, Val::D(lo, Opnd::Imm(0)));
            }
            Type::Scalar(Scalar::I64) => {
                let a = self.d(op.operands[0])?;
                let out = match op.kind {
                    OpKind::Add => {
                        let b = self.d(op.operands[1])?;
                        self.add64(a, b, uniform, false)
                    }
                    OpKind::Sub => {
                        let b = self.d(op.operands[1])?;
                        self.add64(a, b, uniform, true)
                    }
                    OpKind::Mul => {
                        let b = self.d(op.operands[1])?;
                        self.mul64(a, b, uniform)
                    }
                    OpKind::Shl => {
                        let k = self
                            .facts
                            .int(op.operands[1])
                            .ok_or_else(|| unsupported("64-bit shift by a runtime amount"))?;
                        self.shl64(op.operands[0], a, (k & 63) as u32, uniform, v)
                    }
                    OpKind::And | OpKind::Or | OpKind::Xor => {
                        let b = self.d(op.operands[1])?;
                        let lo = self.int_bin(op.kind, a.0, b.0, uniform, false)?;
                        let hi = self.int_bin(op.kind, a.1, b.1, uniform, false)?;
                        (lo, hi)
                    }
                    // A logical right shift by a constant, on the halves (the CCL tag words: `x >> 32`).
                    OpKind::Lshr => {
                        let k = self
                            .facts
                            .int(op.operands[1])
                            .ok_or_else(|| unsupported("64-bit shift by a runtime amount"))?
                            & 63;
                        match k {
                            0 => a,
                            32 => (a.1, Opnd::Imm(0)),
                            k if k > 32 => (self.int_bin(OpKind::Lshr, a.1, Opnd::Imm((k - 32) as u32), uniform, false)?, Opnd::Imm(0)),
                            k => {
                                let low = self.int_bin(OpKind::Lshr, a.0, Opnd::Imm(k as u32), uniform, false)?;
                                let carry = self.int_bin(OpKind::Shl, a.1, Opnd::Imm(32 - k as u32), uniform, false)?;
                                let lo = self.int_bin(OpKind::Or, low, carry, uniform, false)?;
                                let hi = self.int_bin(OpKind::Lshr, a.1, Opnd::Imm(k as u32), uniform, false)?;
                                (lo, hi)
                            }
                        }
                    }
                    other => return Err(unsupported(format!("i64 {other:?}"))),
                };
                self.set(v, Val::D(out.0, out.1));
            }
            _ => {
                let a = self.w(op.operands[0])?;
                let b = self.w(op.operands[1])?;
                let small = self.range_lt(op.operands[0], 1 << 24) && self.range_lt(op.operands[1], 1 << 24);
                let out = self.int_bin(op.kind, a, b, uniform, small)?;
                self.set(v, Val::W(out));
            }
        }
        Ok(())
    }

    fn div_op(&mut self, op: &Op) -> Result<(), CompileError> {
        let v = op.results[0];
        if *self.k.ty(v) == Type::Scalar(Scalar::I64) {
            return self.div64_op(op);
        }
        if *self.k.ty(v) != Type::Scalar(Scalar::I32) {
            return Err(unsupported("non-i32 division"));
        }
        let x = self.w(op.operands[0])?;
        let y = self.w(op.operands[1])?;
        let q = self.sdiv32(x, y, self.facts.nonneg(op.operands[0]), self.facts.nonneg(op.operands[1]));
        let out = if self.uni(v) { self.to_s(q) } else { q };
        self.set(v, Val::W(out));
        Ok(())
    }

    /// 64-bit signed `arith.div` / `arith.mod`, as LLVM lowers them: one
    /// 32-bit division when both operands fit in 32 bits, shifts or a magic
    /// multiply for a constant divisor, and otherwise the absolute values
    /// through `AMDGPUTargetLowering::LowerUDIVREM64` (a float reciprocal
    /// estimate, two Newton steps, up to two corrections) with the signs
    /// applied after. Uniform operands keep the integer work on the SALU and
    /// read the estimate back from the VALU, which has the only reciprocal.
    fn div64_op(&mut self, op: &Op) -> Result<(), CompileError> {
        let v = op.results[0];
        let (x, y) = (op.operands[0], op.operands[1]);
        let rem = op.kind == OpKind::Mod;
        let uniform = self.uni(v);
        let (mut a, mut b) = (self.d(x)?, self.d(y)?);
        if uniform {
            a = (self.first_lane(a.0), self.first_lane(a.1));
            b = (self.first_lane(b.0), self.first_lane(b.1));
        }
        // i32::MIN / -1 does not fit in 32 bits; everything else in range does.
        let range = |v: ValueId| self.facts.range_of(v).filter(|r| r.hi <= i32::MAX as i64);
        if range(x).is_some_and(|r| r.lo > i32::MIN as i64) && range(y).is_some_and(|r| r.lo >= i32::MIN as i64) {
            let q = self.sdiv32(a.0, b.0, self.facts.nonneg(x), self.facts.nonneg(y));
            let out = if rem {
                let p = self.v_bin(Opc::VMulLoU32, q, b.0);
                self.v_bin(Opc::VSubNcU32, a.0, p)
            } else {
                q
            };
            let out = if uniform { self.to_s(out) } else { out };
            let hi = self.sign_hi(out, v);
            self.set(v, Val::D(out, hi));
            return Ok(());
        }
        let nonneg = self.facts.nonneg(x);
        if let Some(out) = self.facts.int(y).and_then(|d| self.div64_by_const(a, d, nonneg, uniform, rem)) {
            self.set(v, Val::D(out.0, out.1));
            return Ok(());
        }
        let bypass = self.bypass64_open(a, b, uniform);
        let (ua, sa) = self.abs64(a, nonneg, uniform);
        let (ub, sb) = self.abs64(b, self.facts.nonneg(y), uniform);
        let mag = self.udivrem64(ua, ub, uniform, rem);
        // The remainder takes the dividend's sign, the quotient the product's.
        let sign = match (sa, sb, rem) {
            (s, _, true) => s,
            (Some(p), Some(q), false) => Some(if uniform { self.s_bin(Opc::SXorB32, p, q) } else { self.v_bin(Opc::VXorB32, p, q) }),
            (s, t, false) => s.or(t),
        };
        let out = match sign {
            Some(s) => self.negate_if64(mag, s, uniform),
            None => mag,
        };
        let out = self.bypass64_close(bypass, out, rem);
        self.set(v, Val::D(out.0, out.1));
        Ok(())
    }

    /// `(|x|, sign word)` of a 64-bit value; no sign word when `x >= 0` is known.
    fn abs64(&mut self, x: (Opnd, Opnd), nonneg: bool, uniform: bool) -> ((Opnd, Opnd), Option<Opnd>) {
        if nonneg {
            return (x, None);
        }
        let s = self.sign_word(x.1, uniform);
        (self.negate_if64(x, s, uniform), Some(s))
    }

    /// `(x ^ s) - s` per 64 bits for a sign word `s` (0 or -1): `-x` when `s` is -1.
    fn negate_if64(&mut self, x: (Opnd, Opnd), s: Opnd, uniform: bool) -> (Opnd, Opnd) {
        let lo = self.int_bin(OpKind::Xor, x.0, s, uniform, false).expect("xor has a lowering");
        let hi = self.int_bin(OpKind::Xor, x.1, s, uniform, false).expect("xor has a lowering");
        self.add64((lo, hi), (s, s), uniform, true)
    }

    /// 0 or -1: the sign of the 32-bit `hi`.
    fn sign_word(&mut self, hi: Opnd, uniform: bool) -> Opnd {
        match hi {
            Opnd::Imm(c) => Opnd::Imm(((c as i32) >> 31) as u32),
            _ if uniform => self.s_bin(Opc::SAshrI32, hi, Opnd::Imm(31)),
            _ => self.v_bin(Opc::VAshrrevI32, Opnd::Imm(31), hi),
        }
    }

    /// Unsigned `n / d` (or `n % d` with `rem`) of 64-bit values, as
    /// `AMDGPUTargetLowering::LowerUDIVREM64` expands it (Rodeheffer, "Software
    /// Integer Division"): the estimate is a lower bound within two of the
    /// quotient, and each correction step subtracts `d` once more.
    fn udivrem64(&mut self, n: (Opnd, Opnd), d: (Opnd, Opnd), uniform: bool, rem: bool) -> (Opnd, Opnd) {
        let fl = self.v1(Opc::VCvtF32U32, d.0);
        let fh = self.v1(Opc::VCvtF32U32, d.1);
        let mad1 = self.v3(Opc::VFmaF32, fh, Opnd::Imm(0x4f80_0000), fl, 0);
        let rcp = self.v1(Opc::VRcpF32, mad1);
        let mul1 = self.v_bin(Opc::VMulF32, Opnd::Imm(0x5f7f_fffc), rcp);
        let mul2 = self.v_bin(Opc::VMulF32, Opnd::Imm(0x2f80_0000), mul1);
        let trunc = self.v1(Opc::VTruncF32, mul2);
        let mad2 = self.v3(Opc::VFmaF32, trunc, Opnd::Imm(0xcf80_0000), mul1, 0);
        let mut est = (self.v1(Opc::VCvtU32F32, mad2), self.v1(Opc::VCvtU32F32, trunc));
        if uniform {
            est = (self.first_lane(est.0), self.first_lane(est.1));
        }
        let zero = (Opnd::Imm(0), Opnd::Imm(0));
        let neg_d = self.add64(zero, d, uniform, true);
        let lo1 = self.mul64(neg_d, est, uniform);
        let hi1 = self.mulhu64(est, lo1, uniform);
        let add1 = self.add64(est, hi1, uniform, false);
        let lo2 = self.mul64(neg_d, add1, uniform);
        let hi2 = self.mulhu64(add1, lo2, uniform);
        let add2 = self.add64(add1, hi2, uniform, false);
        let q0 = self.mulhu64(n, add2, uniform);
        let p = self.mul64(d, q0, uniform);
        let r1 = self.add64(n, p, uniform, true);
        let (r2, r1_below) = self.sub64_borrow(r1, d, uniform);
        let (r3, r2_below) = self.sub64_borrow(r2, d, uniform);
        if rem {
            let inner = self.select64(r2_below, r2, r3, uniform);
            return self.select64(r1_below, r1, inner, uniform);
        }
        let one = (Opnd::Imm(1), Opnd::Imm(0));
        let q1 = self.add64(q0, one, uniform, false);
        let q2 = self.add64(q1, one, uniform, false);
        let inner = self.select64(r2_below, q1, q2, uniform);
        self.select64(r1_below, q0, inner, uniform)
    }

    /// High 64 bits of the 128-bit product of two 64-bit values.
    fn mulhu64(&mut self, a: (Opnd, Opnd), b: (Opnd, Opnd), uniform: bool) -> (Opnd, Opnd) {
        let zero = Opnd::Imm(0);
        // t = hi(a0 b0) + a0 b1, u = lo(t) + a1 b0, result = a1 b1 + hi(t) + hi(u).
        if uniform {
            let hi00 = self.s_bin(Opc::SMulHiU32, a.0, b.0);
            let p01 = (self.s_bin(Opc::SMulI32, a.0, b.1), self.s_bin(Opc::SMulHiU32, a.0, b.1));
            let p10 = (self.s_bin(Opc::SMulI32, a.1, b.0), self.s_bin(Opc::SMulHiU32, a.1, b.0));
            let p11 = (self.s_bin(Opc::SMulI32, a.1, b.1), self.s_bin(Opc::SMulHiU32, a.1, b.1));
            let t = self.add64((hi00, zero), p01, true, false);
            let u = self.add64((t.0, zero), p10, true, false);
            let w = self.add64(p11, (t.1, zero), true, false);
            return self.add64(w, (u.1, zero), true, false);
        }
        let hi00 = self.v_bin(Opc::VMulHiU32, a.0, b.0);
        let t = self.mad64(a.0, b.1, (hi00, zero));
        let u = self.mad64(a.1, b.0, (t.0, zero));
        let w = self.mad64(a.1, b.1, (t.1, zero));
        self.add64(w, (u.1, zero), false, false)
    }

    /// `a * b + c` with 32-bit `a`, `b` and 64-bit `c` (`v_mad_u64_u32`).
    fn mad64(&mut self, a: Opnd, b: Opnd, c: (Opnd, Opnd)) -> (Opnd, Opnd) {
        let c = self.wide_operand(c.0, c.1);
        let dst = self.vgpr(2);
        self.valu(Opc::VMadU64U32, [r(dst), NULL], [a, b, c], 0);
        (r(sub(dst, 0, 1)), r(sub(dst, 1, 1)))
    }

    /// `a - b` and whether it borrowed (`a < b` unsigned): 0 or 1 in an SGPR
    /// for uniform operands, a lane mask otherwise.
    fn sub64_borrow(&mut self, a: (Opnd, Opnd), b: (Opnd, Opnd), uniform: bool) -> ((Opnd, Opnd), Opnd) {
        let borrow = if uniform { self.sreg(1) } else { self.mreg() };
        if uniform {
            let dst = self.sreg(2);
            self.salu(Opc::SSubU32, [r(sub(dst, 0, 1))], [a.0, b.0]);
            self.salu(Opc::SSubbU32, [r(sub(dst, 1, 1))], [a.1, b.1]);
            self.salu(Opc::SCselectB32, [r(borrow)], [Opnd::Imm(1), Opnd::Imm(0)]);
            return ((r(sub(dst, 0, 1)), r(sub(dst, 1, 1))), r(borrow));
        }
        let dst = self.vgpr(2);
        let carry = self.mreg();
        self.valu(Opc::VSubCoU32, [r(sub(dst, 0, 1)), r(carry)], [a.0, b.0], 0);
        self.valu(Opc::VSubCoCiU32, [r(sub(dst, 1, 1)), r(borrow)], [a.1, b.1, r(carry)], 0);
        ((r(sub(dst, 0, 1)), r(sub(dst, 1, 1))), r(borrow))
    }

    /// `cond ? t : f` for 64-bit values, `cond` as `sub64_borrow` gives it.
    fn select64(&mut self, cond: Opnd, t: (Opnd, Opnd), f: (Opnd, Opnd), uniform: bool) -> (Opnd, Opnd) {
        if uniform {
            let (x, y) = (self.wide_operand(t.0, t.1), self.wide_operand(f.0, f.1));
            self.salu(Opc::SCmpLgU32, [], [cond, Opnd::Imm(0)]);
            let dst = self.sreg(2);
            self.salu(Opc::SCselectB64, [r(dst)], [x, y]);
            return (r(sub(dst, 0, 1)), r(sub(dst, 1, 1)));
        }
        (self.v3(Opc::VCndmaskB32, f.0, t.0, cond, 0), self.v3(Opc::VCndmaskB32, f.1, t.1, cond, 0))
    }

    /// `x >> k` for a 64-bit value and a constant `k < 64`, arithmetic or logical.
    fn shr64(&mut self, x: (Opnd, Opnd), k: u32, arith: bool, uniform: bool) -> (Opnd, Opnd) {
        if k == 0 {
            return x;
        }
        if k >= 32 {
            let lo = match (k, uniform, arith) {
                (32, _, _) => x.1,
                (_, true, true) => self.s_bin(Opc::SAshrI32, x.1, Opnd::Imm(k - 32)),
                (_, true, false) => self.s_bin(Opc::SLshrB32, x.1, Opnd::Imm(k - 32)),
                (_, false, true) => self.v_bin(Opc::VAshrrevI32, Opnd::Imm(k - 32), x.1),
                (_, false, false) => self.v_bin(Opc::VLshrrevB32, Opnd::Imm(k - 32), x.1),
            };
            let hi = if arith { self.sign_word(x.1, uniform) } else { Opnd::Imm(0) };
            return (lo, hi);
        }
        let dst;
        if uniform {
            let src = self.pair_s(x.0, x.1);
            dst = self.sreg(2);
            self.salu(if arith { Opc::SAshrI64 } else { Opc::SLshrB64 }, [r(dst)], [r(src), Opnd::Imm(k)]);
        } else {
            let src = self.wide_operand(x.0, x.1);
            dst = self.vgpr(2);
            self.valu(if arith { Opc::VAshrrevI64 } else { Opc::VLshrrevB64 }, [r(dst)], [Opnd::Imm(k), src], 0);
        }
        (r(sub(dst, 0, 1)), r(sub(dst, 1, 1)))
    }

    /// `x / d` or `x % d` (`x` 64-bit, `d` a constant) as shifts or a multiply
    /// by a magic number (Hacker's Delight 10-1); `None` leaves `d` to the
    /// general expansion.
    fn div64_by_const(&mut self, a: (Opnd, Opnd), d: i64, nonneg: bool, uniform: bool, rem: bool) -> Option<(Opnd, Opnd)> {
        let zero = (Opnd::Imm(0), Opnd::Imm(0));
        let split = |c: u64| (Opnd::Imm(c as u32), Opnd::Imm((c >> 32) as u32));
        if d == 1 || d == -1 {
            return Some(match (rem, d) {
                (true, _) => zero,
                (false, 1) => a,
                _ => self.add64(zero, a, uniform, true),
            });
        }
        if d < 2 {
            return None;
        }
        let and64 = |s: &mut Self, x: (Opnd, Opnd), m: u64| {
            let lo = s.int_bin(OpKind::And, x.0, Opnd::Imm(m as u32), uniform, false).expect("and has a lowering");
            let hi = s.int_bin(OpKind::And, x.1, Opnd::Imm((m >> 32) as u32), uniform, false).expect("and has a lowering");
            (lo, hi)
        };
        let q = if (d as u64).is_power_of_two() {
            let k = d.trailing_zeros();
            if nonneg && rem {
                return Some(and64(self, a, d as u64 - 1));
            }
            if nonneg {
                self.shr64(a, k, false, uniform)
            } else {
                // Round toward zero: a negative dividend gets d - 1 added first.
                let s = self.sign_word(a.1, uniform);
                let bias = and64(self, (s, s), d as u64 - 1);
                let t = self.add64(a, bias, uniform, false);
                self.shr64(t, k, true, uniform)
            }
        } else {
            let (m, shift) = signed_magic64(d);
            let mut q = self.mulhu64(a, split(m), uniform);
            if !nonneg {
                // mulhs(x, M), plus x when M reads as negative, is this.
                let s = self.sign_word(a.1, uniform);
                let fix = and64(self, (s, s), m);
                q = self.add64(q, fix, uniform, true);
            }
            q = self.shr64(q, shift, true, uniform);
            if !nonneg {
                // Round toward zero: add one to a negative quotient.
                let up = match q.1 {
                    Opnd::Imm(c) => Opnd::Imm(c >> 31),
                    hi if uniform => self.s_bin(Opc::SLshrB32, hi, Opnd::Imm(31)),
                    hi => self.v_bin(Opc::VLshrrevB32, Opnd::Imm(31), hi),
                };
                q = self.add64(q, (up, Opnd::Imm(0)), uniform, false);
            }
            q
        };
        if !rem {
            return Some(q);
        }
        let p = self.mul64(q, split(d as u64), uniform);
        Some(self.add64(a, p, uniform, true))
    }

    fn v1(&mut self, op: Opc, a: Opnd) -> Opnd {
        let dst = self.vgpr(1);
        self.valu(op, [r(dst)], [a], 0);
        r(dst)
    }

    fn cmp_op(&mut self, op: &Op) -> Result<(), CompileError> {
        let v = op.results[0];
        let pred = op.str_attr("pred").unwrap_or("lt");
        let ty = self.k.ty(op.operands[0]).clone();
        if ty == Type::Scalar(Scalar::I8) && self.t.target == Target::Gfx950 {
            return self.byte_cmp(op);
        }
        if matches!(ty, Type::Scalar(s) if s == Scalar::I16 || s.is_byte()) {
            return Err(unsupported(format!("{ty:?} compare")));
        }
        let uniform = self.uni(v);
        let wide = ty == Type::Scalar(Scalar::I64);
        if uniform && !wide {
            let opc = match pred {
                "eq" => Opc::SCmpEqI32,
                "ne" => Opc::SCmpLgI32,
                "lt" => Opc::SCmpLtI32,
                "le" => Opc::SCmpLeI32,
                "gt" => Opc::SCmpGtI32,
                "ge" => Opc::SCmpGeI32,
                "ult" => Opc::SCmpLtU32,
                other => return Err(unsupported(format!("cmp predicate {other}"))),
            };
            let a = self.w(op.operands[0])?;
            let b = self.w(op.operands[1])?;
            self.set(v, Val::C(SCmp { op: opc, a, b }));
            return Ok(());
        }
        if uniform && wide && matches!(pred, "eq" | "ne") {
            let (al, ah) = self.d(op.operands[0])?;
            let (bl, bh) = self.d(op.operands[1])?;
            let a = self.wide_operand(al, ah);
            let b = self.wide_operand(bl, bh);
            let opc = if pred == "eq" { Opc::SCmpEqU64 } else { Opc::SCmpLgU64 };
            self.set(v, Val::C(SCmp { op: opc, a, b }));
            return Ok(());
        }
        // The sign of a 64-bit value is the sign of its high word.
        if uniform && wide && matches!(pred, "lt" | "ge") && self.facts.int(op.operands[1]) == Some(0) {
            let (_, ah) = self.d(op.operands[0])?;
            if !self.is_v(ah) {
                let opc = if pred == "lt" { Opc::SCmpLtI32 } else { Opc::SCmpGeI32 };
                self.set(v, Val::C(SCmp { op: opc, a: ah, b: Opnd::Imm(0) }));
                return Ok(());
            }
        }
        let code = match (pred, wide) {
            ("lt", false) => 0x41,
            ("eq", false) => 0x42,
            ("le", false) => 0x43,
            ("gt", false) => 0x44,
            ("ne", false) => 0x45,
            ("ge", false) => 0x46,
            ("ult", false) => 0x49,
            ("lt", true) => 0x51,
            ("eq", true) => 0x52,
            ("le", true) => 0x53,
            ("gt", true) => 0x54,
            ("ne", true) => 0x55,
            ("ge", true) => 0x56,
            ("ult", true) => 0x59,
            (other, _) => return Err(unsupported(format!("cmp predicate {other}"))),
        };
        let (a, b) = if wide {
            let (al, ah) = self.d(op.operands[0])?;
            let (bl, bh) = self.d(op.operands[1])?;
            (self.wide_operand(al, ah), self.wide_operand(bl, bh))
        } else {
            (self.w(op.operands[0])?, self.w(op.operands[1])?)
        };
        let dst = self.mreg();
        self.valu(Opc::VCmp(code), [r(dst)], [a, b], 0);
        self.set(v, Val::M(r(dst)));
        Ok(())
    }

    /// A compare of two i8 values (gfx950): each widened to 32 bits,
    /// sign-extended for the signed predicates and zero-extended for the
    /// others (an i8 is a byte whose word's other bytes hold anything), then
    /// compared as i32.
    fn byte_cmp(&mut self, op: &Op) -> Result<(), CompileError> {
        let v = op.results[0];
        let pred = op.str_attr("pred").unwrap_or("lt");
        let signed = matches!(pred, "lt" | "le" | "gt" | "ge");
        let uniform = self.uni(v);
        let mut wide = [Opnd::Imm(0); 2];
        for (k, slot) in wide.iter_mut().enumerate() {
            let o = self.w(op.operands[k])?;
            *slot = match o {
                Opnd::Imm(c) => Opnd::Imm(if signed { c as u8 as i8 as i32 as u32 } else { c & 0xff }),
                _ if uniform => {
                    let s = self.to_s(o);
                    if signed {
                        let high = self.s_bin(Opc::SLshlB32, s, Opnd::Imm(24));
                        self.s_bin(Opc::SAshrI32, high, Opnd::Imm(24))
                    } else {
                        self.s_bin(Opc::SAndB32, s, Opnd::Imm(0xff))
                    }
                }
                _ if signed => self.v3(Opc::VBfeI32, o, Opnd::Imm(0), Opnd::Imm(8), 0),
                _ => self.v_bin(Opc::VAndB32, Opnd::Imm(0xff), o),
            };
        }
        let [a, b] = wide;
        if uniform {
            let opc = match pred {
                "eq" => Opc::SCmpEqI32,
                "ne" => Opc::SCmpLgI32,
                "lt" => Opc::SCmpLtI32,
                "le" => Opc::SCmpLeI32,
                "gt" => Opc::SCmpGtI32,
                "ge" => Opc::SCmpGeI32,
                "ult" => Opc::SCmpLtU32,
                other => return Err(unsupported(format!("cmp predicate {other}"))),
            };
            self.set(v, Val::C(SCmp { op: opc, a, b }));
            return Ok(());
        }
        let code = match pred {
            "lt" => 0x41,
            "eq" => 0x42,
            "le" => 0x43,
            "gt" => 0x44,
            "ne" => 0x45,
            "ge" => 0x46,
            "ult" => 0x49,
            other => return Err(unsupported(format!("cmp predicate {other}"))),
        };
        let dst = self.mreg();
        self.valu(Opc::VCmp(code), [r(dst)], [a, b], 0);
        self.set(v, Val::M(r(dst)));
        Ok(())
    }

    /// The address of the i32 `flags[index]` as global access operands:
    /// the index sign-extended and scaled, as the reference's GEP takes it.
    fn flag_addr(&mut self, flags: ValueId, index: ValueId) -> Result<(Uses, u32), CompileError> {
        self.element_addr(flags, index, 2)
    }

    /// The address of element `index` of `ptr`, elements of `1 << shift` bytes.
    fn element_addr(&mut self, flags: ValueId, index: ValueId, shift: u32) -> Result<(Uses, u32), CompileError> {
        let base = self.d(flags)?;
        let i = self.w(index)?;
        let uniform = self.uni(flags) && self.uni(index);
        let off = match i {
            Opnd::Imm(c) => {
                let bytes = (c as i32 as i64) << shift;
                (Opnd::Imm(bytes as u32), Opnd::Imm((bytes >> 32) as u32))
            }
            _ if uniform => {
                let s = self.to_s(i);
                (self.s_bin(Opc::SLshlB32, s, Opnd::Imm(shift)), self.s_bin(Opc::SAshrI32, s, Opnd::Imm(32 - shift)))
            }
            _ => {
                let v = self.to_v(i);
                (self.v_bin(Opc::VLshlrevB32, Opnd::Imm(shift), v), self.v_bin(Opc::VAshrrevI32, Opnd::Imm(32 - shift), v))
            }
        };
        let (lo, hi) = self.add64(base, off, uniform, false);
        Ok(self.vmem_addr(lo, hi))
    }

    /// The flag ops are selected at agent scope only (see `target::gfx9::cpol`).
    fn flag_scope(op: &Op) -> Result<(), CompileError> {
        match op.str_attr("scope") {
            Some("agent") => Ok(()),
            other => Err(unsupported(format!("{:?} at scope {}", op.kind, other.unwrap_or("none")))),
        }
    }

    /// `memref.global_flag_wait_eq` on gfx950 (`target::gfx9::cpol`).
    fn flag_wait_eq(&mut self, op: &Op) -> Result<(), CompileError> {
        Self::flag_scope(op)?;
        let (addr, mods) = self.flag_addr(op.operands[0], op.operands[1])?;
        let want = self.w(op.operands[2])?;
        let saved = self.mreg();
        self.emit(MInst::new(self.lm(Opc::SMovB32), [r(saved)], [self.exec()]));
        self.depth += 1;
        let head = self.new_block();
        let got = self.vgpr(1);
        let sc1 = crate::target::gfx9::cpol::M_SC1;
        self.emit(MInst::new(Opc::GLoadB32, [r(got)], addr).with_mods(mods | sc1));
        let vmcnt0 = crate::target::gfx9::waitcnt::explicit_imm(0, -1, -1);
        self.emit(MInst::new(Opc::SWaitcntExplicit, [], []).with_imm(vmcnt0));
        self.emit(MInst::new(Opc::Gfx9(crate::target::gfx9::gen_isa::Gfx9Op::BufferInv), [], []).with_imm(2));
        let waiting = self.mreg();
        self.valu(Opc::VCmp(0x45), [r(waiting)], [want, r(got)], 0);
        self.salu(self.lm(Opc::SAndB32), [self.exec()], [self.exec(), r(waiting)]);
        self.emit(MInst::new(Opc::SCbranchExecnz, [], []).with_imm(head as i64));
        self.depth -= 1;
        self.new_block();
        self.emit(MInst::new(self.lm(Opc::SMovB32), [self.exec()], [r(saved)]));
        Ok(())
    }

    /// `tile.tagged_poll` on gfx950: each lane reloads its `(payload, tag)`
    /// pairs until every tag word equals `tag`, then keeps them. The lanes
    /// still waiting stay in EXEC: a try issues the buffer loads (cache bits
    /// `aux`), compares each odd word with the tag, and narrows EXEC to the
    /// lanes with a mismatch; none left ends the poll, otherwise the pause
    /// (`s_nop 0` / `s_sleep 1` / nothing) and the next try. A lane that left
    /// keeps the values of its last try in the result registers, which only
    /// instructions under the narrowed EXEC write until EXEC is restored.
    /// The LLVM lowering's loop, with the asm pause in its retry block.
    fn tagged_poll(&mut self, op: &Op) -> Result<(), CompileError> {
        use crate::target::gfx9::gen_isa::Gfx9Op;
        let Some(super::ast::Attr::List(widths)) = op.attr("dwords") else {
            return Err(unsupported("tile.tagged_poll without dwords"));
        };
        let widths: Vec<u8> = widths.iter().map(|w| if let super::ast::Attr::Int(w) = w { *w as u8 } else { 0 }).collect();
        let mods = cache_policy_mods(op.int_attr("aux").unwrap_or(16));
        let tag = self.w(op.operands[0])?;
        let mut specs = Vec::with_capacity(widths.len());
        for (k, &w) in widths.iter().enumerate() {
            let rsrc = self.tuple(op.operands[1 + 2 * k])?;
            let voff = self.w(op.operands[2 + 2 * k])?;
            let voff = self.to_v(voff);
            let dst = self.vgpr(w);
            specs.push((rsrc, voff, dst, w));
        }
        let saved = self.mreg();
        self.emit(MInst::new(self.lm(Opc::SMovB32), [r(saved)], [self.exec()]));
        self.depth += 1;
        let head = self.new_block();
        for &(rsrc, voff, dst, w) in &specs {
            let opc = if w == 4 { Opc::BufLoadB128 } else { Opc::BufLoadB64 };
            self.emit(MInst::new(opc, [r(dst)], [voff, r(rsrc), Opnd::Imm(0)]).with_mods(mods));
        }
        let mut waiting: Option<Opnd> = None;
        for &(_, _, dst, w) in &specs {
            for lane in (1..w).step_by(2) {
                let ne = self.mreg();
                self.valu(Opc::VCmp(0x45), [r(ne)], [tag, r(sub(dst, lane, 1))], 0);
                waiting = Some(match waiting {
                    None => r(ne),
                    Some(acc) => self.m_bin(Opc::SOrB32, acc, r(ne)),
                });
            }
        }
        let waiting = waiting.ok_or_else(|| unsupported("tile.tagged_poll without a tag word"))?;
        self.salu(self.lm(Opc::SAndB32), [self.exec()], [self.exec(), waiting]);
        self.emit(MInst::new(Opc::SCbranchExecz, [], []));
        let leave = (self.cur, self.f.blocks[self.cur].insts.len() - 1);
        self.new_block();
        match op.str_attr("pause").unwrap_or("s_nop 0") {
            _ if super::lever("nopause") => {}
            "" => {}
            "s_sleep 1" => self.emit(MInst::new(Opc::Gfx9(Gfx9Op::SSleep), [], []).with_imm(1)),
            "s_nop 0" => self.emit(MInst::new(Opc::SNop, [], []).with_imm(0)),
            other => return Err(unsupported(format!("tile.tagged_poll pause {other:?}"))),
        }
        self.emit(MInst::new(Opc::SBranch, [], []).with_imm(head as i64));
        self.depth -= 1;
        let done = self.new_block();
        self.f.blocks[leave.0].insts[leave.1].imm = done as i64;
        self.emit(MInst::new(self.lm(Opc::SMovB32), [self.exec()], [r(saved)]));
        for (k, &(_, _, dst, _)) in specs.iter().enumerate() {
            self.set(op.results[k], Val::T(dst));
        }
        Ok(())
    }

    /// `tile.global_atomic_add_scoped` on gfx950: `global_atomic_add[_x2]`
    /// through `saddr` (the uniform base) and the voffset, `sc1` at system
    /// scope, `sc0` with the old value when it returns (the asm form of
    /// `device_ops.atomic_add_scoped` waits for it, here the first read
    /// does). Scheduling fences around it stand for the asm's memory clobber.
    fn atomic_add_scoped(&mut self, op: &Op) -> Result<(), CompileError> {
        use crate::target::gfx9::gen_isa::Gfx9Op;
        let wide = *self.k.ty(op.operands[1]) == Type::Scalar(Scalar::I64);
        let voff = self.w(op.operands[0])?;
        let voff = self.to_v(voff);
        let data = if wide {
            let (lo, hi) = self.d(op.operands[1])?;
            r(self.pair_v(lo, hi))
        } else {
            let x = self.w(op.operands[1])?;
            self.to_v(x)
        };
        let (lo, hi) = self.d(op.operands[2])?;
        let base = self.pair_s(lo, hi);
        let returns = op.bool_attr("returns") == Some(true);
        let mut mods = M_SADDR;
        if op.str_attr("scope") == Some("system") {
            mods |= crate::target::gfx9::cpol::M_SC1;
        }
        let (plain, returning) = if wide {
            (Opc::Gfx9(Gfx9Op::GAtomicAddX2), Opc::Gfx9(Gfx9Op::GAtomicAddX2Rtn))
        } else {
            (Opc::GAtomicAddU32, Opc::GAtomicAddU32Rtn)
        };
        self.emit(MInst::new(Opc::SchedBarrier, [], []));
        if returns {
            let dst = self.vgpr(if wide { 2 } else { 1 });
            self.emit(MInst::new(returning, [r(dst)], [voff, r(base), data]).with_mods(mods | M_GLC));
            let v = op.results[0];
            self.set(v, if wide { Val::D(r(sub(dst, 0, 1)), r(sub(dst, 1, 1))) } else { Val::W(r(dst)) });
        } else {
            self.emit(MInst::new(plain, [], [voff, r(base), data]).with_mods(mods));
        }
        self.emit(MInst::new(Opc::SchedBarrier, [], []));
        Ok(())
    }

    /// `tile.global_load_atomic` / `tile.global_store_atomic` on gfx950: monotonic only, as the memory
    /// model of gfx950 spells them, a plain access with the scope's cache bits (agent: sc1, system:
    /// sc0 and sc1, workgroup: none). The ordered forms need fences and cache invalidates: refused.
    fn global_atomic(&mut self, op: &Op) -> Result<(), CompileError> {
        use crate::target::gfx9::cpol::M_SC1;
        let store = op.kind == OpKind::GlobalStoreAtomic;
        let name = if store { "tile.global_store_atomic" } else { "tile.global_load_atomic" };
        if op.str_attr("ordering") != Some("monotonic") {
            return Err(unsupported(format!("{name} with ordering {:?}", op.str_attr("ordering"))));
        }
        let mods = match op.str_attr("scope") {
            Some("agent") => M_SC1,
            Some("system") => M_GLC | M_SC1,
            Some("workgroup") => 0,
            other => return Err(unsupported(format!("{name} at scope {other:?}"))),
        };
        let data_ty = self.k.ty(if store { op.operands[2] } else { op.results[0] }).clone();
        let wide = data_ty == Type::Scalar(Scalar::I64);
        let (mut uses, saddr) = self.element_addr(op.operands[0], op.operands[1], if wide { 3 } else { 2 })?;
        if store {
            if wide {
                let (lo, hi) = self.d(op.operands[2])?;
                let pair = self.pair_v(lo, hi);
                uses.push(r(pair));
            } else {
                let value = self.w(op.operands[2])?;
                uses.push(self.to_v(value));
            }
            self.emit(MInst::new(if wide { Opc::GStoreB64 } else { Opc::GStoreB32 }, [], uses).with_mods(mods | saddr));
            return Ok(());
        }
        let dst = self.vgpr(if wide { 2 } else { 1 });
        self.emit(MInst::new(if wide { Opc::GLoadB64 } else { Opc::GLoadB32 }, [r(dst)], uses).with_mods(mods | saddr));
        let val = if wide { Val::D(r(sub(dst, 0, 1)), r(sub(dst, 1, 1))) } else { Val::W(r(dst)) };
        self.set(op.results[0], val);
        Ok(())
    }

    /// `memref.global_flag_store` on gfx950 (`target::gfx9::cpol`).
    fn flag_store(&mut self, op: &Op) -> Result<(), CompileError> {
        Self::flag_scope(op)?;
        let release = match op.str_attr("ordering") {
            Some("release" | "seq_cst") => true,
            Some("monotonic") => false,
            other => return Err(unsupported(format!("memref.global_flag_store ordering {other:?}"))),
        };
        let (mut uses, mods) = self.flag_addr(op.operands[0], op.operands[1])?;
        let value = self.w(op.operands[2])?;
        uses.push(self.to_v(value));
        if release {
            self.memory_fence("agent", false)?;
        }
        self.emit(MInst::new(Opc::GStoreB32, [], uses).with_mods(mods | crate::target::gfx9::cpol::M_SC1));
        Ok(())
    }

    fn select_op(&mut self, op: &Op) -> Result<(), CompileError> {
        let v = op.results[0];
        let ty = self.k.ty(v).clone();
        let (c, a, b) = (op.operands[0], op.operands[1], op.operands[2]);
        if ty == Type::Scalar(Scalar::I1) {
            let mc = self.mask(c)?;
            let ma = self.mask(a)?;
            let mb = self.mask(b)?;
            let t = self.m_bin(Opc::SAndB32, mc, ma);
            let f = self.m_bin(Opc::SAndNot1B32, mb, mc);
            let out = self.m_bin(Opc::SOrB32, t, f);
            self.set(v, Val::M(out));
            return Ok(());
        }
        let uniform = self.uni(v);
        let pieces: Vec<(Opnd, Opnd)>;
        let shape: u8;
        match self.get(a)? {
            Val::D(..) => {
                let (al, ah) = self.d(a)?;
                let (bl, bh) = self.d(b)?;
                pieces = vec![(al, bl), (ah, bh)];
                shape = 2;
            }
            Val::T(_) => {
                let ta = self.tuple(a)?;
                let tb = self.tuple(b)?;
                pieces = (0..ta.n).map(|i| (r(sub(ta, i, 1)), r(sub(tb, i, 1)))).collect();
                shape = 3;
            }
            Val::H(..) => {
                let (oa, ha) = self.half(a)?;
                let (ob, hb) = self.half(b)?;
                if ha == hb {
                    pieces = vec![(oa, ob)];
                    shape = if ha { 5 } else { 4 };
                } else {
                    let la = self.w(a)?;
                    let lb = self.w(b)?;
                    pieces = vec![(la, lb)];
                    shape = 4;
                }
            }
            _ => {
                pieces = vec![(self.w(a)?, self.w(b)?)];
                shape = 1;
            }
        }
        let mut outs = Vec::new();
        if uniform && shape == 2 && pieces.iter().all(|&(x, y)| !self.is_v(x) && !self.is_v(y)) {
            let x = self.wide_operand(pieces[0].0, pieces[1].0);
            let y = self.wide_operand(pieces[0].1, pieces[1].1);
            self.scc(c)?;
            let dst = self.sreg(2);
            self.salu(Opc::SCselectB64, [r(dst)], [x, y]);
            self.set(v, Val::D(r(sub(dst, 0, 1)), r(sub(dst, 1, 1))));
            return Ok(());
        }
        if uniform {
            self.scc(c)?;
            for &(x, y) in &pieces {
                outs.push(self.s_bin(Opc::SCselectB32, x, y));
            }
        } else {
            let m = self.mask(c)?;
            for &(x, y) in &pieces {
                outs.push(self.select_lanes(y, x, m));
            }
        }
        let val = match shape {
            1 => Val::W(outs[0]),
            2 => {
                let lo = outs[0];
                let hi = outs[1];
                Val::D(lo, hi)
            }
            3 => {
                let dst = self.vgpr(outs.len() as u8);
                for (i, o) in outs.iter().enumerate() {
                    self.copy(sub(dst, i as u8, 1), *o);
                }
                Val::T(dst)
            }
            4 => Val::H(outs[0], false),
            _ => Val::H(outs[0], true),
        };
        self.set(v, val);
        Ok(())
    }

    /// `m ? t : f` in each lane. v_cndmask_b32 reads its lane mask from a
    /// scalar register only: an inline constant there is no mask, and the
    /// hardware selects garbage. A condition known for every lane (`mask`
    /// gives it as 0 or all ones) takes the operand it selects.
    fn select_lanes(&mut self, f: Opnd, t: Opnd, m: Opnd) -> Opnd {
        match m {
            Opnd::Imm(0) => f,
            Opnd::Imm(u32::MAX) => t,
            _ => self.v3(Opc::VCndmaskB32, f, t, m, 0),
        }
    }

    fn convert_op(&mut self, op: &Op) -> Result<(), CompileError> {
        let v = op.results[0];
        let src = op.operands[0];
        let from = self.k.ty(src).clone();
        let to = self.k.ty(v).clone();
        let val = match op.kind {
            OpKind::Zext | OpKind::Sext if from == Type::Scalar(Scalar::I1) => {
                let m = self.mask(src)?;
                let lo = self.bool_to_int(m, self.uni(v));
                let lo = if op.kind == OpKind::Sext {
                    if self.uni(v) {
                        self.s_bin(Opc::SSubI32, Opnd::Imm(0), lo)
                    } else {
                        self.v_bin(Opc::VSubNcU32, Opnd::Imm(0), lo)
                    }
                } else {
                    lo
                };
                if to == Type::Scalar(Scalar::I64) {
                    let hi = if op.kind == OpKind::Sext { lo } else { Opnd::Imm(0) };
                    Val::D(lo, hi)
                } else {
                    Val::W(lo)
                }
            }
            OpKind::Zext | OpKind::Sext if from == Type::Scalar(Scalar::I16) => {
                let (o, hi) = self.half(src)?;
                let signed = op.kind == OpKind::Sext;
                let lo = self.widen16(o, hi, signed, self.uni(v));
                if to == Type::Scalar(Scalar::I64) {
                    let hi_word = if signed { self.sign_hi(lo, v) } else { Opnd::Imm(0) };
                    Val::D(lo, hi_word)
                } else {
                    Val::W(lo)
                }
            }
            OpKind::Trunc if to == Type::Scalar(Scalar::I16) => match self.get(src)? {
                Val::D(lo, _) => Val::H(lo, false),
                _ => Val::H(self.w(src)?, false),
            },
            OpKind::Zext | OpKind::Sext if matches!(from, Type::Scalar(s) if s.is_byte()) => {
                let (o, k) = self.byte(src)?;
                let signed = op.kind == OpKind::Sext;
                let lo = self.widen8(o, k, signed, self.uni(v));
                if to == Type::Scalar(Scalar::I64) {
                    let hi_word = if signed { self.sign_hi(lo, v) } else { Opnd::Imm(0) };
                    Val::D(lo, hi_word)
                } else {
                    Val::W(lo)
                }
            }
            OpKind::Trunc if to == Type::Scalar(Scalar::I1) => {
                let x = match self.get(src)? {
                    Val::D(lo, _) => lo,
                    _ => self.w(src)?,
                };
                self.low_bit_mask(x, self.uni(v))
            }
            OpKind::Trunc if to == Type::Scalar(Scalar::I8) => match self.get(src)? {
                Val::D(lo, _) => Val::B(lo, 0),
                Val::H(o, hi) => Val::B(o, if hi { 2 } else { 0 }),
                _ => Val::B(self.w(src)?, 0),
            },
            OpKind::Zext => {
                let lo = self.w(src)?;
                Val::D(lo, Opnd::Imm(0))
            }
            OpKind::Sext => {
                let lo = self.w(src)?;
                let hi = self.sign_hi(lo, src);
                Val::D(lo, hi)
            }
            OpKind::Trunc => {
                let (lo, _) = self.d(src)?;
                Val::W(lo)
            }
            _ => {
                // bitcast between same-width scalars
                match self.get(src)? {
                    Val::H(o, hi) => Val::H(o, hi),
                    Val::W(o) => Val::W(o),
                    other => other,
                }
            }
        };
        self.set(v, val);
        Ok(())
    }

    /// Address operands for a global access: a VGPR pair, or (zero VGPR
    /// offset, SGPR base) in saddr form.
    fn vmem_addr(&mut self, lo: Opnd, hi: Opnd) -> (Uses, u32) {
        if !self.is_v(lo) && !self.is_v(hi) {
            let base = self.pair_s(lo, hi);
            let zero = match self.zero_v {
                Some(z) => z,
                None => {
                    let z = self.vgpr(1);
                    self.zero_v = Some(z);
                    z
                }
            };
            return ([r(zero), r(base)].into(), M_SADDR);
        }
        let pair = self.pair_v(lo, hi);
        ([r(pair)].into(), 0)
    }

    /// Address operands of a legalized global access: `[addr]` or
    /// `[sbase, voffset]` (see `opt::Legalizer::global_address`).
    fn global_addr(&mut self, operands: &[ValueId]) -> Result<(Uses, u32), CompileError> {
        let (lo, hi) = self.d(operands[0])?;
        let [_, voffset] = operands else {
            return Ok(self.vmem_addr(lo, hi));
        };
        let off = self.w(*voffset)?;
        if self.is_v(lo) || self.is_v(hi) {
            let (lo, hi) = self.add64((lo, hi), (off, Opnd::Imm(0)), false, false);
            return Ok(self.vmem_addr(lo, hi));
        }
        let base = self.pair_s(lo, hi);
        let off = self.to_v(off);
        Ok(([off, r(base)].into(), M_SADDR))
    }

    fn gload(&mut self, op: &Op) -> Result<(), CompileError> {
        let v = op.results[0];
        let ty = self.k.ty(v).clone();
        let mut offset = op.int_attr("offset").unwrap_or(0);
        let align = op.int_attr("align").unwrap_or(1);
        let bytes = match &ty {
            Type::Vec(e, n) => e.bytes() * n,
            other => other.elem().bytes(),
        };
        if self.uni(v) {
            let (lo, hi) = self.d(op.operands[0])?;
            let dwords = bytes.div_ceil(4) as u8;
            let (opc, n) = match dwords {
                1 => (Opc::SLoadB32, 1),
                2 => (Opc::SLoadB64, 2),
                3 | 4 => (Opc::SLoadB128, 4),
                5..=8 => (Opc::SLoadB256, 8),
                _ => (Opc::SLoadB512, 16),
            };
            let mut base = (lo, hi);
            // The `[sbase, voffset]` form (see `global_addr`): the offset is
            // unsigned.
            if let [_, voffset] = op.operands[..] {
                let off = self.w(voffset)?;
                let off = if self.is_v(off) { self.to_s(off) } else { off };
                base = self.add64(base, (off, Opnd::Imm(0)), true, false);
            }
            // gfx950 takes no negative offset here, as LLVM selects it.
            if !(-(1 << 20)..(1 << 20)).contains(&offset) || (offset < 0 && self.t.target == Target::Gfx950) {
                base = self.add64(base, (Opnd::Imm(offset as u32), Opnd::Imm((offset >> 32) as u32)), true, false);
                offset = 0;
            }
            let sbase = self.pair_s(base.0, base.1);
            let dst = self.sreg(n);
            self.emit(MInst::new(opc, [r(dst)], [r(sbase)]).with_imm(offset));
            let val = match ty {
                Type::Scalar(Scalar::I64) => Val::D(r(sub(dst, 0, 1)), r(sub(dst, 1, 1))),
                Type::Scalar(_) => Val::W(r(sub(dst, 0, 1))),
                _ => Val::T(sub(dst, 0, dwords)),
            };
            self.set(v, val);
            return Ok(());
        }
        let (addr, mods) = self.global_addr(&op.operands)?;
        let mods = mods | nontemporal(op);
        let mem = super::alias::op_tag(&self.mem_tags, op);
        if self.gathers.contains(&v) {
            self.deferred.insert(v, Deferred::Global(addr, mods, offset, mem));
            return Ok(());
        }
        let dwords = bytes.div_ceil(4) as u8;
        let dst = self.vgpr(dwords.max(1));
        if bytes == 1 {
            self.emit(MInst::new(Opc::GLoadU8, [r(dst)], addr).with_imm(offset).with_mods(mods).with_mem(mem));
            if ty == Type::Scalar(Scalar::I1) {
                // An i1 in memory is a byte whose low bit is the value.
                let mask = self.low_bit_mask(r(dst), false);
                self.set(v, mask);
            } else {
                self.set(v, Val::B(r(dst), 0));
            }
            return Ok(());
        }
        // HSA code objects run with unaligned global access enabled, so
        // dword-multiple accesses need no alignment (LLVM selects them the
        // same way); only the odd f16 tail goes out as a 16-bit access.
        let full = (bytes / 4) as u8;
        if bytes % 2 != 0 || (bytes % 4 == 2 && bytes != 2 && align < 2) {
            return Err(unsupported(format!("global load of {bytes} bytes at align {align}")));
        }
        let mut done = 0u8;
        while done < full {
            let (opc, n) = match full - done {
                1 => (Opc::GLoadB32, 1),
                2 => (Opc::GLoadB64, 2),
                3 => (Opc::GLoadB96, 3),
                _ => (Opc::GLoadB128, 4),
            };
            self.emit(
                MInst::new(opc, [r(sub(dst, done, n))], addr.clone())
                    .with_imm(offset + 4 * done as i64)
                    .with_mods(mods)
                    .with_mem(mem),
            );
            done += n;
        }
        if bytes % 4 == 2 {
            self.emit(
                MInst::new(Opc::GLoadU16, [r(sub(dst, full, 1))], addr)
                    .with_imm(offset + 4 * full as i64)
                    .with_mods(mods)
                    .with_mem(mem),
            );
        }
        let val = match ty {
            Type::Scalar(s) if s.is_half() => Val::H(r(dst), false),
            Type::Scalar(Scalar::I64 | Scalar::F64) | Type::Ptr(_) => Val::D(r(sub(dst, 0, 1)), r(sub(dst, 1, 1))),
            Type::Scalar(_) => Val::W(r(dst)),
            _ => Val::T(dst),
        };
        self.set(v, val);
        Ok(())
    }

    fn gstore(&mut self, op: &Op) -> Result<(), CompileError> {
        let (&value, address) = op.operands.split_last().expect("store has a value");
        let ty = self.k.ty(value).clone();
        let offset = op.int_attr("offset").unwrap_or(0);
        let align = op.int_attr("align").unwrap_or(1);
        let (addr, mods) = self.global_addr(address)?;
        let mods = mods | nontemporal(op);
        let mem = super::alias::op_tag(&self.mem_tags, op);
        let bytes = match &ty {
            Type::Vec(e, n) => e.bytes() * n,
            other => other.elem().bytes(),
        };
        if bytes == 1 {
            let (o, k) = if ty == Type::Scalar(Scalar::I1) {
                let mask = self.mask(value)?;
                (self.bool_to_int(mask, false), 0)
            } else {
                self.byte(value)?
            };
            let (data, opc) = self.byte_store(o, k, Opc::GStoreB8, Opc::GStoreD16HiB8);
            let mut uses = addr;
            uses.push(data);
            self.emit(MInst::new(opc, [], uses).with_imm(offset).with_mods(mods).with_mem(mem));
            return Ok(());
        }
        if bytes == 2 {
            let (o, hi_half) = self.half(value)?;
            let o = self.to_v(o);
            let opc = if hi_half { Opc::GStoreD16HiB16 } else { Opc::GStoreB16 };
            let mut uses = addr;
            uses.push(o);
            self.emit(MInst::new(opc, [], uses).with_imm(offset).with_mods(mods).with_mem(mem));
            return Ok(());
        }
        let data = match ty {
            Type::Scalar(Scalar::I64 | Scalar::F64) | Type::Ptr(_) => {
                let (l, h) = self.d(value)?;
                self.pair_v(l, h)
            }
            Type::Scalar(_) => {
                let o = self.w(value)?;
                match self.to_v(o) {
                    Opnd::R(v) => v,
                    _ => unreachable!("to_v returns a register"),
                }
            }
            _ => self.tuple(value)?,
        };
        // Dword-multiple stores need no alignment either; see `gload`.
        if bytes % 2 != 0 || (bytes % 4 == 2 && align < 2) {
            return Err(unsupported(format!("global store of {bytes} bytes at align {align}")));
        }
        let full = (bytes / 4) as u8;
        let mut done = 0u8;
        while done < full {
            let (opc, n) = match full - done {
                1 => (Opc::GStoreB32, 1),
                2 => (Opc::GStoreB64, 2),
                3 => (Opc::GStoreB96, 3),
                _ => (Opc::GStoreB128, 4),
            };
            let mut uses = addr.clone();
            uses.push(r(sub(data, done, n)));
            self.emit(MInst::new(opc, [], uses).with_imm(offset + 4 * done as i64).with_mods(mods).with_mem(mem));
            done += n;
        }
        if bytes % 4 == 2 {
            let mut uses = addr;
            uses.push(r(sub(data, full, 1)));
            self.emit(MInst::new(Opc::GStoreB16, [], uses).with_imm(offset + 4 * full as i64).with_mods(mods).with_mem(mem));
        }
        Ok(())
    }

    /// The LDS tag of allocation `smem` (`lds_dma::tag`), `ANY` for anything else.
    fn lds_tag(&self, smem: ValueId) -> u16 {
        match self.vals[smem.0 as usize] {
            Some(Val::L(base)) => crate::target::gfx9::lds_dma::tag(base, crate::target::gfx9::lds_dma::alloc_bytes(self.k.ty(smem))),
            _ => super::alias::ANY,
        }
    }

    /// `tile.smem_addr_of` (gfx950): the allocation's offset as an i64.
    fn smem_addr_of(&mut self, op: &Op) -> Result<(), CompileError> {
        let Val::L(base) = self.get(op.operands[0])? else {
            return Err(unsupported("tile.smem_addr_of of a non-allocation"));
        };
        self.set(op.results[0], Val::D(Opnd::Imm(base), Opnd::Imm(0)));
        Ok(())
    }

    /// `tile.smem_ptr_add` (gfx950): an i64 add, or only its low dword where
    /// nothing reads more (`lds_dma::Facts::low`; the high dword is then 0,
    /// which no use reads).
    fn smem_ptr_add(&mut self, op: &Op) -> Result<(), CompileError> {
        let (v, a, b) = (op.results[0], op.operands[0], op.operands[1]);
        if self.lds_dma.low.contains(&v) {
            let (x, y) = (self.w(a)?, self.w(b)?);
            let sum = match (x, y) {
                (Opnd::Imm(p), Opnd::Imm(q)) => Opnd::Imm(p.wrapping_add(q)),
                (o, Opnd::Imm(0)) | (Opnd::Imm(0), o) => o,
                _ => self.int_bin(OpKind::Add, x, y, self.uni(v), false)?,
            };
            self.set(v, Val::D(sum, Opnd::Imm(0)));
        } else {
            let (x, y) = (self.d(a)?, self.d(b)?);
            let (lo, hi) = self.add64(x, y, self.uni(v), false);
            self.set(v, Val::D(lo, hi));
        }
        Ok(())
    }

    /// The LDS tag of what an LDS DMA load to address `lds` may write.
    /// rust-compiler-v2 levers `dmamanual` / `dmamanualring` (`manual_dma_allocs`, requests R1): the LDS reads selected
    /// from position `from` of `block` on for an access of `smem` carry `M_DMA_MANUAL`.
    #[inline(never)]
    fn mark_manual(&mut self, smem: ValueId, block: usize, from: usize) {
        if !self.dma_manual.contains(&smem) {
            return;
        }
        let writes = self.dma_manual_writes;
        for inst in self.f.blocks[block].insts.iter_mut().skip(from) {
            let lds = crate::target::gfx9::lds_dma::accesses_lds_memory(inst.op) && !crate::target::gfx9::lds_dma::is_dma(inst.op);
            if lds && (writes || !inst.defs.is_empty()) && inst.op.flags() & F_FENCE == 0 {
                inst.mods |= M_DMA_MANUAL;
            }
        }
    }

    fn dma_tag(&self, lds: ValueId) -> u16 {
        match self.lds_dma.provenance.get(&lds) {
            Some(&alloc) => self.lds_tag(alloc),
            None => super::alias::ANY,
        }
    }

    /// `dma_tag` for a load with instruction offset `offset`, which may
    /// write up to `offset` bytes past its allocation.
    fn dma_tag_at(&self, lds: ValueId, offset: i64) -> u16 {
        let alloc = self.lds_dma.provenance.get(&lds).copied();
        match alloc.map(|a| (a, self.vals[a.0 as usize])) {
            _ if offset == 0 => self.dma_tag(lds),
            Some((a, Some(Val::L(base)))) => {
                let bytes = crate::target::gfx9::lds_dma::alloc_bytes(self.k.ty(a));
                crate::target::gfx9::lds_dma::tag(base, bytes.saturating_add(offset as u32))
            }
            _ => super::alias::ANY,
        }
    }

    /// A buffer load into LDS (gfx950, `lds_dma::select`).
    #[inline(never)]
    fn buffer_load_lds(&mut self, op: &Op) -> Result<(), CompileError> {
        use crate::target::gfx9::lds_dma::{Dma, Source};
        let rsrc = self.tuple(op.operands[0])?;
        let lds = self.w(op.operands[1])?;
        let voff = self.w(op.operands[2])?;
        let voffset = self.to_v(voff);
        let soffset = self.soffset(op.operands[3])?;
        let offset = op.int_attr("offset").unwrap_or(0);
        let (dwords, aux, tag) = (op.int_attr("dwords").unwrap_or(0) as u8, op.int_attr("aux").unwrap_or(0), self.dma_tag_at(op.operands[1], offset));
        // rustgemm lever `m0share` (`rir::reassoc::share_m0`): a DMA that reads a neighbour's LDS address keeps the LDS
        // range of its own allocation.
        let tag = op.int_attr("dma_tag").map_or(tag, |t| t as u16);
        let dma = Dma { source: Source::Buffer { rsrc, voffset, soffset }, lds, dwords, aux, tag, offset };
        crate::target::gfx9::lds_dma::select(&mut self.f, self.cur, dma)
    }

    /// A global load into LDS (gfx950) from `ptr + byte_offset`, the byte
    /// offset sign-extended as the i8 GEP of the LLVM lowering takes it.
    fn global_load_lds(&mut self, op: &Op) -> Result<(), CompileError> {
        use crate::target::gfx9::lds_dma::{Dma, Source};
        let (lo, hi) = self.d(op.operands[0])?;
        let off = self.w(op.operands[1])?;
        let uniform = self.uni(op.operands[0]) && self.uni(op.operands[1]);
        let sign = match off {
            Opnd::Imm(c) => Opnd::Imm(if (c as i32) < 0 { u32::MAX } else { 0 }),
            _ if uniform => self.s_bin(Opc::SAshrI32, off, Opnd::Imm(31)),
            _ => self.v_bin(Opc::VAshrrevI32, Opnd::Imm(31), off),
        };
        let (alo, ahi) = self.add64((lo, hi), (off, sign), uniform, false);
        let addr = self.pair_v(alo, ahi);
        let lds = self.w(op.operands[2])?;
        let dwords = (op.int_attr("size_bytes").unwrap_or(0) / 4) as u8;
        let (aux, tag) = (op.int_attr("aux").unwrap_or(0), self.dma_tag(op.operands[2]));
        let dma = Dma { source: Source::Global { addr }, lds, dwords, aux, tag, offset: 0 };
        crate::target::gfx9::lds_dma::select(&mut self.f, self.cur, dma)
    }

    fn lds_addr(&mut self, smem: ValueId, addr: ValueId, offset: i64) -> Result<(Opnd, i64), CompileError> {
        let base = match self.get(smem)? {
            Val::L(b) => b as i64,
            _ => return Err(unsupported("LDS access through a non-allocation")),
        };
        let a = self.w(addr)?;
        let total = base + offset;
        if (0..65536).contains(&total) {
            return Ok((self.to_v(a), total));
        }
        let va = self.to_v(a);
        // Lever `dsrebase` (the kernel's `ds_rebase`): an offset past the 16-bit field splits into a 64 KiB-aligned
        // part added once per block and address (shared by the accesses near it, as COMGR's rebased LDS pointers)
        // and the field, unless EXEC was written in between (the sum holds only the lanes active where it was made).
        // With `ds_rebase` the field keeps room for the dwords of an access split into several instructions.
        let (hi, lo) = (total & !0xffff, total & 0xffff);
        let room = !self.k.passes.ds_rebase || lo <= 0xff00;
        if (self.k.passes.ds_rebase || crate::rir::lever("dsrebase")) && (65536..1 << 31).contains(&total) && room {
            if crate::rir::lever("dshoist") {
                if let Some(sum) = self.hoisted_ds_base(va, hi) {
                    return Ok((sum, lo));
                }
            }
            let key = (self.cur, va, hi);
            if let Some(&(sum, at)) = self.ds_bases.get(&key) {
                let insts = &self.f.blocks[self.cur].insts;
                let exec = insts[at.min(insts.len())..].iter().any(|i| i.op.flags() & F_DEF_EXEC != 0 || i.defs.iter().any(|d| matches!(d, Opnd::P(Phys::ExecLo, _))));
                if !exec {
                    return Ok((sum, lo));
                }
            }
            let sum = self.v_bin(Opc::VAddNcU32, Opnd::Imm(hi as u32), va);
            let at = self.f.blocks[self.cur].insts.len();
            self.ds_bases.insert(key, (sum, at));
            return Ok((sum, lo));
        }
        let sum = self.v_bin(Opc::VAddNcU32, Opnd::Imm(total as u32), va);
        Ok((sum, 0))
    }

    /// `tile.sched_barrier`: mask 0 is a scheduling fence. rustgemm: a mask that keeps vector memory (0x10 / 0x20 /
    /// 0x40) from crossing it is a VMEM-only fence (`post::block_dag`): VMEM issue order is the program order around
    /// it (rocKE's static `vmcnt(n)` model relies on it); other passes see a fence (conservative). Out of line, as
    /// every rustgemm addition reached from `op`: its frame bounds the nesting a small stack takes.
    #[inline(never)]
    fn sched_barrier(&mut self, op: &Op) {
        let mask = op.int_attr("mask").unwrap_or(0);
        if mask == 0 && !super::lever("nofence") {
            self.emit(MInst::new(Opc::SchedBarrier, [], []));
        } else if mask != 0 && mask & 0x70 == 0 && !super::lever("novmfence") {
            self.emit(MInst::new(Opc::SchedBarrier, [], []).with_imm(mask));
        }
    }

    /// `tile.iglp_opt`: under rust-compiler-v2 lever `iglp`, level 1 leaves a marker that `target::gfx9::sched_groups`
    /// expands into the strategy's groups over the scheduling region the op starts. Otherwise (and for the other levels)
    /// the op orders nothing here.
    #[inline(never)]
    fn iglp_opt(&mut self, op: &Op) {
        let level = op.int_attr("level").unwrap_or(0);
        if level == 1 && self.t.target == Target::Gfx950 && super::lever("iglp") {
            self.emit(crate::target::gfx9::sched_groups::iglp_marker(level));
        }
    }

    /// `tile.sched_group_barrier`: nothing, or under rust-compiler-v2 lever `sgb` a group marker for
    /// `target::gfx9::sched_groups`.
    #[inline(never)]
    fn sched_group_barrier(&mut self, op: &Op) {
        if super::lever("sgb") {
            let (mask, count, group) = (op.int_attr("mask").unwrap_or(0), op.int_attr("count").unwrap_or(0), op.int_attr("group").unwrap_or(0));
            self.emit(crate::target::gfx9::sched_groups::marker(mask, count, group));
        }
    }

    /// rustgemm: rocKE's `"=a,0"` accumulator pin, an identity (the allocator picks the register file).
    #[inline(never)]
    fn agpr_pin(&mut self, op: &Op) -> Result<(), CompileError> {
        let val = self.get(op.operands[0])?;
        self.set(op.results[0], val);
        Ok(())
    }

    /// rustgemm lever `dshoist`: `va + hi` computed once in the innermost loop's preheader when `va` is invariant
    /// in the loop (a register from before its body and not one it carries); `None` otherwise.
    #[inline(never)]
    fn hoisted_ds_base(&mut self, va: Opnd, hi: i64) -> Option<Opnd> {
        let frame = self.loop_frames.last()?;
        let Opnd::R(v) = va else { return None };
        if v.reg >= frame.first_vreg || frame.carried.contains(&v.reg) || self.f.vregs[v.reg as usize].class != Class::V {
            return None;
        }
        let key = (frame.block, va, hi);
        if let Some(&sum) = self.ds_hoisted.get(&key) {
            return Some(sum);
        }
        let (block, at) = (frame.block, frame.at + frame.n);
        let cur = self.cur;
        self.cur = block;
        let before = self.f.blocks[block].insts.len();
        let sum = self.v_bin(Opc::VAddNcU32, Opnd::Imm(hi as u32), va);
        self.cur = cur;
        let new: Vec<MInst> = self.f.blocks[block].insts.drain(before..).collect();
        let k = new.len();
        self.f.blocks[block].insts.splice(at..at, new);
        self.loop_frames.last_mut().expect("frame").n += k;
        self.ds_hoisted.insert(key, sum);
        Some(sum)
    }

    fn lload(&mut self, op: &Op) -> Result<(), CompileError> {
        let v = op.results[0];
        if let Some(&quad) = self.chains.quads.get(&v) {
            return self.lload_quad(op, quad);
        }
        if let Some(&duo) = self.chains.duos.get(&v) {
            return self.lload_duo(op, duo);
        }
        let ty = self.k.ty(v).clone();
        let (addr, offset) = self.lds_addr(op.operands[0], op.operands[1], op.int_attr("offset").unwrap_or(0))?;
        if self.gathers.contains(&v) {
            self.deferred.insert(v, Deferred::Lds(addr, offset));
            return Ok(());
        }
        let align = op.int_attr("align").unwrap_or(4);
        let bytes = match &ty {
            Type::Vec(e, n) => e.bytes() * n,
            other => other.elem().bytes(),
        };
        let dwords = bytes.div_ceil(4) as u8;
        let dst = self.vgpr(dwords);
        if bytes == 1 {
            self.emit(MInst::new(Opc::DsLoadU8, [r(dst)], [addr]).with_imm(offset));
            self.set(v, Val::B(r(dst), 0));
            return Ok(());
        }
        if bytes == 2 {
            self.emit(MInst::new(Opc::DsLoadU16, [r(dst)], [addr]).with_imm(offset));
            if self.k.passes.u16_zext || super::lever("u16zext") {
                self.zero_hi16.insert(dst.reg);
            }
        } else {
            let unit: u8 = match (dwords, align) {
                (4, a) if a >= 16 => 4,
                (2, a) | (4, a) if a >= 8 => 2,
                _ if align >= 4 => 1,
                _ => return Err(unsupported(format!("LDS load of {bytes} bytes at align {align}"))),
            };
            let mut done = 0u8;
            while done < dwords {
                let n = unit.min(dwords - done);
                let opc = match n {
                    4 => Opc::DsLoadB128,
                    2 => Opc::DsLoadB64,
                    _ => Opc::DsLoadB32,
                };
                self.emit(MInst::new(opc, [r(sub(dst, done, n))], [addr]).with_imm(offset + 4 * done as i64));
                done += n;
            }
        }
        let val = match ty {
            Type::Scalar(s) if s.is_half() => Val::H(r(dst), false),
            Type::Scalar(Scalar::I64 | Scalar::F64) => Val::D(r(sub(dst, 0, 1)), r(sub(dst, 1, 1))),
            Type::Scalar(_) => Val::W(r(dst)),
            _ => Val::T(dst),
        };
        self.set(v, val);
        Ok(())
    }

    /// Lane `lane`'s copy of a 32-bit value, in an SGPR (`v_readlane_b32`): the
    /// lane from an SGPR or an inline constant, its low six bits as the
    /// hardware reads them; a divergent lane index is the first active lane's.
    fn readlane(&mut self, op: &Op) -> Result<(), CompileError> {
        let x = self.w(op.operands[0])?;
        if !self.is_v(x) {
            self.set(op.results[0], Val::W(x));
            return Ok(());
        }
        let lane = match self.w(op.operands[1])? {
            Opnd::Imm(k) => Opnd::Imm(k & 63),
            l if self.is_v(l) => self.to_s(l),
            l => l,
        };
        let dst = self.sreg(1);
        self.emit(MInst::new(Opc::VReadlaneB32, [r(dst)], [x, lane]));
        self.set(op.results[0], Val::W(r(dst)));
        Ok(())
    }

    /// `tile.writelane (value, lane, passthrough)`: a copy of `passthrough` that
    /// `v_writelane_b32` then updates in place. Its source 0 is an SGPR or an
    /// inline constant and its lane a constant (one SGPR at most).
    fn writelane(&mut self, op: &Op) -> Result<(), CompileError> {
        let Opnd::Imm(lane) = self.w(op.operands[1])? else {
            return Err(unsupported("tile.writelane with a lane that is not a constant"));
        };
        let value = match self.w(op.operands[0])? {
            Opnd::Imm(k) if (-16..=64).contains(&(k as i32)) => Opnd::Imm(k),
            o if self.is_v(o) => self.to_s(o),
            o => {
                let s = self.sreg(1);
                self.copy(s, o);
                r(s)
            }
        };
        let old = self.w(op.operands[2])?;
        let dst = self.vgpr(1);
        self.copy(dst, old);
        self.emit(MInst::new(Opc::VWritelaneB32, [r(dst)], [value, Opnd::Imm(lane & 63), r(dst)]));
        self.set(op.results[0], Val::W(r(dst)));
        Ok(())
    }

    /// A transposing read of 64 bits at `smem`'s `addr + offset` (gfx950).
    fn lds_read_tr(&mut self, op: &Op) -> Result<(), CompileError> {
        let (addr, offset) = self.lds_addr(op.operands[0], op.operands[1], op.int_attr("offset").unwrap_or(0))?;
        let dst = self.vgpr(2);
        let read = crate::target::gfx9::lds_tr::opcode(op.int_attr("bits").unwrap_or(16));
        self.emit(MInst::new(read, [r(dst)], [addr]).with_imm(offset));
        self.set(op.results[0], Val::T(dst));
        Ok(())
    }

    /// The four loads of `find_dword_quads` that start at `op`, as one
    /// `ds_load_b128` whose dwords they read.
    fn lload_quad(&mut self, op: &Op, quad: [ValueId; 4]) -> Result<(), CompileError> {
        let (addr, offset) = self.lds_addr(op.operands[0], op.operands[1], op.int_attr("offset").unwrap_or(0))?;
        let dst = self.vgpr(4);
        self.emit(MInst::new(Opc::DsLoadB128, [r(dst)], [addr]).with_imm(offset));
        for (k, v) in quad.into_iter().enumerate() {
            let part = sub(dst, k as u8, 1);
            self.set(v, if matches!(self.k.ty(v), Type::Vec(..)) { Val::T(part) } else { Val::W(r(part)) });
        }
        Ok(())
    }

    /// The two loads of `find_dword_duos` that start at `op`, as one
    /// `ds_read_b64` whose dwords they read.
    fn lload_duo(&mut self, op: &Op, duo: [ValueId; 2]) -> Result<(), CompileError> {
        let (addr, offset) = self.lds_addr(op.operands[0], op.operands[1], op.int_attr("offset").unwrap_or(0))?;
        let dst = self.vgpr(2);
        self.emit(MInst::new(Opc::DsLoadB64, [r(dst)], [addr]).with_imm(offset));
        for (k, v) in duo.into_iter().enumerate() {
            let part = sub(dst, k as u8, 1);
            self.set(v, if matches!(self.k.ty(v), Type::Vec(..)) { Val::T(part) } else { Val::W(r(part)) });
        }
        Ok(())
    }

    fn lstore(&mut self, op: &Op) -> Result<(), CompileError> {
        let value = op.operands[2];
        let ty = self.k.ty(value).clone();
        let (addr, offset) = self.lds_addr(op.operands[0], op.operands[1], op.int_attr("offset").unwrap_or(0))?;
        let align = op.int_attr("align").unwrap_or(4);
        let bytes = match &ty {
            Type::Vec(e, n) => e.bytes() * n,
            other => other.elem().bytes(),
        };
        if bytes == 1 {
            let (o, k) = self.byte(value)?;
            let (data, opc) = self.byte_store(o, k, Opc::DsStoreB8, Opc::DsStoreB8D16Hi);
            self.emit(MInst::new(opc, [], [addr, data]).with_imm(offset));
            return Ok(());
        }
        if bytes == 2 {
            let (o, hi) = self.half(value)?;
            let o = self.to_v(o);
            let opc = if hi { Opc::DsStoreB16D16Hi } else { Opc::DsStoreB16 };
            self.emit(MInst::new(opc, [], [addr, o]).with_imm(offset));
            return Ok(());
        }
        let data = match ty {
            Type::Scalar(Scalar::I64 | Scalar::F64) => {
                let (l, h) = self.d(value)?;
                self.pair_v(l, h)
            }
            Type::Scalar(_) => {
                let o = self.w(value)?;
                match self.to_v(o) {
                    Opnd::R(v) => v,
                    _ => unreachable!("to_v returns a register"),
                }
            }
            _ => self.tuple(value)?,
        };
        let dwords = data.n;
        let unit: u8 = match (dwords, align) {
            (4, a) if a >= 16 => 4,
            (2, a) | (4, a) if a >= 8 => 2,
            _ if align >= 4 => 1,
            _ => return Err(unsupported(format!("LDS store of {bytes} bytes at align {align}"))),
        };
        let mut done = 0u8;
        while done < dwords {
            let n = unit.min(dwords - done);
            let opc = match n {
                4 => Opc::DsStoreB128,
                2 => Opc::DsStoreB64,
                _ => Opc::DsStoreB32,
            };
            self.emit(MInst::new(opc, [], [addr, r(sub(data, done, n))]).with_imm(offset + 4 * done as i64));
            done += n;
        }
        Ok(())
    }

    /// Register holding a loop-carried value of `ty` and its typed view.
    fn carried(&mut self, ty: &Type, uniform: bool) -> (VRef, Val) {
        match ty {
            Type::Scalar(Scalar::I1) => {
                let reg = self.mreg();
                (reg, Val::M(r(reg)))
            }
            Type::Scalar(Scalar::I64 | Scalar::F64) | Type::Ptr(_) => {
                let reg = if uniform { self.sreg(2) } else { self.vgpr(2) };
                (reg, Val::D(r(sub(reg, 0, 1)), r(sub(reg, 1, 1))))
            }
            Type::Scalar(s) if s.is_half() => {
                let reg = self.vgpr(1);
                (reg, Val::H(r(reg), false))
            }
            Type::Scalar(_) => {
                let reg = if uniform { self.sreg(1) } else { self.vgpr(1) };
                (reg, Val::W(r(reg)))
            }
            _ => {
                let reg = self.vgpr(ty.dwords() as u8);
                (reg, Val::T(reg))
            }
        }
    }

    /// Copies `v`'s value into the loop-carried register `dst`.
    fn copy_into(&mut self, dst: VRef, v: ValueId) -> Result<(), CompileError> {
        let ty = self.k.ty(v).clone();
        match ty {
            Type::Scalar(Scalar::I1) => {
                let m = self.mask(v)?;
                self.copy(dst, m);
            }
            Type::Scalar(Scalar::I64 | Scalar::F64) | Type::Ptr(_) => {
                let (lo, hi) = self.d(v)?;
                self.copy(sub(dst, 0, 1), lo);
                self.copy(sub(dst, 1, 1), hi);
            }
            Type::Scalar(_) => {
                let o = self.w(v)?;
                self.copy(dst, o);
            }
            _ => {
                let t = self.tuple(v)?;
                self.copy(dst, r(t));
            }
        }
        Ok(())
    }

    fn for_op(&mut self, op: &Op) -> Result<(), CompileError> {
        let (lb_v, ub_v, step_v) = (op.operands[0], op.operands[1], op.operands[2]);
        if !(self.uni(lb_v) && self.uni(ub_v) && self.uni(step_v)) {
            return self.divergent_for(op);
        }
        let lb = self.w(lb_v)?;
        let ub = self.w(ub_v)?;
        let step = self.w(step_v)?;
        let ub = match ub {
            Opnd::Imm(x) if !is_inline_int(x) => self.to_s(ub),
            _ => ub,
        };
        let iv = self.sreg(1);
        self.copy(iv, lb);
        self.set(op.block_args[0], Val::W(r(iv)));
        let mut carried = Vec::new();
        // `acc_init_keep`: copies of constant vectors of this block, by where
        // the constant was set.
        let mut kept: Vec<(usize, Vec<MInst>)> = Vec::new();
        for (i, &arg) in op.block_args.iter().enumerate().skip(1) {
            let ty = self.k.ty(arg).clone();
            let (reg, view) = self.carried(&ty, self.uni(arg));
            let from = self.f.blocks[self.cur].insts.len();
            self.copy_into(reg, op.operands[2 + i])?;
            if let Some(Val::T(t)) = self.vals[op.operands[2 + i].0 as usize] {
                let cur = self.cur;
                if let Some(at) = self.const_vecs.get(&t.reg).filter(|&&(b, _)| b == cur).map(|&(_, at)| at) {
                    kept.push((at, self.f.blocks[cur].insts.drain(from..).collect()));
                }
            }
            self.set(arg, view);
            carried.push(reg);
        }
        if !kept.is_empty() {
            self.keep_init_copies(kept);
        }
        let always_runs = match (self.facts.range_of(lb_v), self.facts.range_of(ub_v)) {
            (Some(l), Some(u)) => l.hi < u.lo,
            _ => false,
        };
        self.loop_frames.push(LoopFrame {
            block: self.cur,
            at: self.f.blocks[self.cur].insts.len(),
            n: 0,
            first_vreg: self.f.vregs.len() as u32,
            carried: carried.iter().map(|c| c.reg).collect(),
        });
        let skip_branch = if always_runs {
            None
        } else {
            self.salu(Opc::SCmpLtI32, [], [r(iv), ub]);
            self.emit(MInst::new(Opc::SCbranchScc0, [], []));
            Some((self.cur, self.f.blocks[self.cur].insts.len() - 1))
        };
        self.depth += 1;
        let body_block = self.new_block();
        let body = &op.regions[0];
        self.region(body)?;
        let yields = body.ops.last().filter(|y| y.kind == OpKind::Yield).map(|y| y.operands.clone()).unwrap_or_default();
        // Parallel copy of the yielded values into the carried registers.
        let reads_carried = yields.iter().any(|&y| {
            let reg = match self.vals[y.0 as usize] {
                Some(Val::W(Opnd::R(v))) | Some(Val::T(v)) | Some(Val::M(Opnd::R(v))) => Some(v.reg),
                Some(Val::D(Opnd::R(v), _)) | Some(Val::H(Opnd::R(v), _)) | Some(Val::B(Opnd::R(v), _)) => Some(v.reg),
                _ => None,
            };
            reg.is_some_and(|reg| carried.iter().any(|c| c.reg == reg))
        });
        if reads_carried {
            let mut temps = Vec::new();
            for (i, &y) in yields.iter().enumerate() {
                let ty = self.k.ty(y).clone();
                let (tmp, _) = self.carried(&ty, self.f.vregs[carried[i].reg as usize].class == Class::S);
                self.copy_into(tmp, y)?;
                temps.push(tmp);
            }
            for (i, tmp) in temps.into_iter().enumerate() {
                self.copy(carried[i], r(tmp));
            }
        } else {
            for (i, &y) in yields.iter().enumerate() {
                self.copy_into(carried[i], y)?;
            }
        }
        self.salu(Opc::SAddI32, [r(iv)], [r(iv), step]);
        self.salu(Opc::SCmpLtI32, [], [r(iv), ub]);
        self.emit(MInst::new(Opc::SCbranchScc1, [], []).with_imm(body_block as i64));
        self.depth -= 1;
        let frame = self.loop_frames.pop().expect("the loop's frame");
        let exit = self.new_block();
        if let Some((block, index)) = skip_branch {
            let index = if block == frame.block { index + frame.n } else { index };
            self.f.blocks[block].insts[index].imm = exit as i64;
        }
        for (i, &res) in op.results.iter().enumerate() {
            let ty = self.k.ty(res).clone();
            let view = match ty {
                Type::Scalar(Scalar::I1) => Val::M(r(carried[i])),
                Type::Scalar(Scalar::I64 | Scalar::F64) | Type::Ptr(_) => Val::D(r(sub(carried[i], 0, 1)), r(sub(carried[i], 1, 1))),
                Type::Scalar(s) if s.is_half() => Val::H(r(carried[i]), false),
                Type::Scalar(_) => Val::W(r(carried[i])),
                _ => Val::T(carried[i]),
            };
            self.set(res, view);
        }
        Ok(())
    }

    /// `acc_init_keep`: puts each group of a loop's copies of a constant
    /// vector (into the registers it carries, which nothing else writes
    /// before the loop) where the constant was set in the current block, so
    /// that the kernel's placement of the constant holds for them too.
    fn keep_init_copies(&mut self, mut kept: Vec<(usize, Vec<MInst>)>) {
        let cur = self.cur;
        kept.sort_by_key(|&(at, _)| std::cmp::Reverse(at));
        for (at, copies) in kept {
            let n = copies.len();
            self.f.blocks[cur].insts.splice(at..at, copies);
            for (b, k) in self.const_vecs.values_mut() {
                if *b == cur && *k > at {
                    *k += n;
                }
            }
            for ((b, _, _), (_, k)) in self.ds_bases.iter_mut() {
                if *b == cur && *k > at {
                    *k += n;
                }
            }
        }
    }

    /// `scf.for` whose bounds differ between lanes, as an EXEC-masked loop:
    /// each trip first drops the lanes whose induction variable reached
    /// their bound, and the loop ends when none is left; EXEC is restored
    /// after it. The induction variable stays in an SGPR when the start and
    /// the step are uniform, since every lane still running is on the same
    /// trip. Carried values are VGPRs (see `analysis::classify`), which keep
    /// a lane's value once it stops. A loop of at most one trip (the bound
    /// known to be at most `lb + step`) is a masked `if`.
    fn divergent_for(&mut self, op: &Op) -> Result<(), CompileError> {
        let (lb_v, ub_v, step_v) = (op.operands[0], op.operands[1], op.operands[2]);
        if let Some(kind) = unsafe_under_partial_exec(&op.regions[0]) {
            return Err(unsupported(format!("{kind:?} inside an scf.for with divergent bounds")));
        }
        if op.block_args[1..].iter().any(|&a| *self.k.ty(a) == Type::Scalar(Scalar::I1)) {
            return Err(unsupported("i1 carried through an scf.for with divergent bounds"));
        }
        let iv_uniform = self.uni(op.block_args[0]);
        let lb = self.w(lb_v)?;
        let ub = self.w(ub_v)?;
        let step = self.w(step_v)?;
        let iv = if iv_uniform { self.sreg(1) } else { self.vgpr(1) };
        self.copy(iv, lb);
        self.set(op.block_args[0], Val::W(r(iv)));
        let mut carried = Vec::new();
        for (i, &arg) in op.block_args.iter().enumerate().skip(1) {
            let ty = self.k.ty(arg).clone();
            let (reg, view) = self.carried(&ty, false);
            self.copy_into(reg, op.operands[2 + i])?;
            self.set(arg, view);
            carried.push(reg);
        }
        let one_trip = match (self.facts.int(lb_v), self.facts.int(step_v), self.facts.range_of(ub_v)) {
            (Some(l), Some(s), Some(u)) => s > 0 && u.hi <= l + s,
            _ => false,
        };
        let saved = self.mreg();
        self.emit(MInst::new(self.lm(Opc::SMovB32), [r(saved)], [self.exec()]));
        self.depth += 1;
        self.divergent_depth += 1;
        let head = self.new_block();
        let running = self.mreg();
        self.valu(Opc::VCmp(0x41), [r(running)], [r(iv), ub], 0);
        self.salu(self.lm(Opc::SAndB32), [self.exec()], [self.exec(), r(running)]);
        self.emit(MInst::new(Opc::SCbranchExecz, [], []));
        let leave = (self.cur, self.f.blocks[self.cur].insts.len() - 1);
        self.new_block();
        let body = &op.regions[0];
        self.region(body)?;
        let yields = body.ops.last().filter(|y| y.kind == OpKind::Yield).map(|y| y.operands.clone()).unwrap_or_default();
        if yields.len() != carried.len() {
            return Err(unsupported(format!("a loop carrying {} values that yields {}", carried.len(), yields.len())));
        }
        let reads_carried = yields.iter().any(|&y| {
            let reg = match self.vals[y.0 as usize] {
                Some(Val::W(Opnd::R(v))) | Some(Val::T(v)) => Some(v.reg),
                Some(Val::D(Opnd::R(v), _)) | Some(Val::H(Opnd::R(v), _)) | Some(Val::B(Opnd::R(v), _)) => Some(v.reg),
                _ => None,
            };
            reg.is_some_and(|reg| carried.iter().any(|c| c.reg == reg))
        });
        if reads_carried {
            let mut temps = Vec::new();
            for &y in &yields {
                let ty = self.k.ty(y).clone();
                let (tmp, _) = self.carried(&ty, false);
                self.copy_into(tmp, y)?;
                temps.push(tmp);
            }
            for (i, tmp) in temps.into_iter().enumerate() {
                self.copy(carried[i], r(tmp));
            }
        } else {
            for (i, &y) in yields.iter().enumerate() {
                self.copy_into(carried[i], y)?;
            }
        }
        if !one_trip {
            if iv_uniform {
                self.salu(Opc::SAddI32, [r(iv)], [r(iv), step]);
            } else {
                self.valu(Opc::VAddNcU32, [r(iv)], [step, r(iv)], 0);
            }
            self.emit(MInst::new(Opc::SBranch, [], []).with_imm(head as i64));
        }
        self.depth -= 1;
        let exit = self.new_block();
        self.f.blocks[leave.0].insts[leave.1].imm = exit as i64;
        self.emit(MInst::new(self.lm(Opc::SMovB32), [self.exec()], [r(saved)]));
        self.divergent_depth -= 1;
        self.rejoin();
        for (i, &res) in op.results.iter().enumerate() {
            let view = match self.k.ty(res).clone() {
                Type::Scalar(Scalar::I64 | Scalar::F64) | Type::Ptr(_) => Val::D(r(sub(carried[i], 0, 1)), r(sub(carried[i], 1, 1))),
                Type::Scalar(s) if s.is_half() => Val::H(r(carried[i]), false),
                Type::Scalar(_) => Val::W(r(carried[i])),
                _ => Val::T(carried[i]),
            };
            self.set(res, view);
        }
        Ok(())
    }

    fn if_op(&mut self, op: &Op) -> Result<(), CompileError> {
        let cond = op.operands[0];
        let has_else = op.kind == OpKind::IfElse;
        if self.uni(cond) {
            let results = self.if_results(op, true);
            self.scc(cond)?;
            self.emit(MInst::new(Opc::SCbranchScc0, [], []));
            let first = (self.cur, self.f.blocks[self.cur].insts.len() - 1);
            self.new_block();
            self.if_branch(&op.regions[0], &results)?;
            if has_else {
                self.emit(MInst::new(Opc::SBranch, [], []));
                let to_end = (self.cur, self.f.blocks[self.cur].insts.len() - 1);
                let else_block = self.new_block();
                self.f.blocks[first.0].insts[first.1].imm = else_block as i64;
                self.if_branch(&op.regions[1], &results)?;
                let end = self.new_block();
                self.f.blocks[to_end.0].insts[to_end.1].imm = end as i64;
            } else {
                let end = self.new_block();
                self.f.blocks[first.0].insts[first.1].imm = end as i64;
            }
            self.set_results(op, &results);
            return Ok(());
        }
        // A divergent condition gives each result a VGPR: the branches write their lanes under EXEC, and a lane mask
        // cannot be merged that way.
        if op.results.iter().any(|&r| *self.k.ty(r) == Type::Scalar(Scalar::I1)) {
            return Err(unsupported("an i1 result of an scf.if_else with a divergent condition"));
        }
        let results = self.if_results(op, false);
        // With both arms skipped (no lane takes either), the static path to the join never writes a result: zero
        // them first, as a loop's initial values are set before its header.
        for &(reg, _) in &results {
            for k in 0..reg.n {
                self.copy(sub(reg, k, 1), Opnd::Imm(0));
            }
        }
        let mask = self.mask(cond)?;
        let saved = self.mreg();
        let exec = self.exec();
        self.emit(MInst::new(self.lm(Opc::SAndSaveexecB32), [r(saved), exec], [mask, exec]));
        self.emit(MInst::new(Opc::SCbranchExecz, [], []));
        let first = (self.cur, self.f.blocks[self.cur].insts.len() - 1);
        self.new_block();
        self.divergent_depth += 1;
        self.if_branch(&op.regions[0], &results)?;
        if has_else {
            let else_block = self.new_block();
            self.f.blocks[first.0].insts[first.1].imm = else_block as i64;
            self.salu(self.lm(Opc::SAndNot1B32), [exec], [r(saved), mask]);
            self.drop_dead_lanes();
            self.emit(MInst::new(Opc::SCbranchExecz, [], []));
            let second = (self.cur, self.f.blocks[self.cur].insts.len() - 1);
            self.new_block();
            self.if_branch(&op.regions[1], &results)?;
            let end = self.new_block();
            self.f.blocks[second.0].insts[second.1].imm = end as i64;
            self.emit(MInst::new(self.lm(Opc::SMovB32), [exec], [r(saved)]));
        } else {
            let end = self.new_block();
            self.f.blocks[first.0].insts[first.1].imm = end as i64;
            self.salu(self.lm(Opc::SOrB32), [exec], [exec, r(saved)]);
        }
        self.divergent_depth -= 1;
        self.rejoin();
        self.set_results(op, &results);
        Ok(())
    }

    /// `scf.index_switch`: a uniform index selects one region by a computed jump. The index is clamped to the last
    /// table entry (the default region, else the last case), and the byte offset 4 * i + 12 of entry i goes into an
    /// SGPR. The `SJumpTable` pseudo (`target/gfx9/asm.rs`: `s_getpc_b64`, `s_add_u32` and `s_addc_u32` of that
    /// offset, `s_setpc_b64`) jumps to entry i, which follows it: one `s_branch` block per index, each to its region.
    /// The regions yield into result registers as the branches of an `scf.if_else` do; the last one falls through to
    /// the join.
    fn index_switch_op(&mut self, op: &Op) -> Result<(), CompileError> {
        if self.t.target != Target::Gfx950 {
            return Err(unsupported("scf.index_switch on a target other than gfx950"));
        }
        let index = op.operands[0];
        if !self.uni(index) {
            return Err(unsupported("an scf.index_switch with a divergent index"));
        }
        let (cases, default) = op.index_switch_cases().ok_or_else(|| unsupported("scf.index_switch without num_cases"))?;
        let entries = cases + default as usize;
        let results = self.if_results(op, true);
        let idx = self.w(index)?;
        let clamped = self.sreg(1);
        self.salu(Opc::SMinU32, [r(clamped)], [idx, Opnd::Imm((entries - 1) as u32)]);
        // 4 * i + 12: the table starts 12 bytes after getpc's return address (the add, addc and setpc of the pseudo).
        let offset = self.sreg(1);
        self.salu(Opc::SLshl2AddU32, [r(offset)], [r(clamped), Opnd::Imm(12)]);
        let pc = self.sreg(2);
        let first = self.cur + 1;
        self.emit(MInst::new(JUMP_TABLE, [r(pc)], [r(offset)]).with_imm(first as i64).with_mods(entries as u32));
        let mut entry_blocks = Vec::with_capacity(entries);
        for _ in 0..entries {
            entry_blocks.push(self.new_block());
            self.emit(MInst::new(Opc::SBranch, [], []));
        }
        let mut to_join = Vec::with_capacity(cases);
        for (i, region) in op.regions.iter().enumerate() {
            let block = self.new_block();
            self.f.blocks[entry_blocks[i]].insts[0].imm = block as i64;
            self.if_branch(region, &results)?;
            if i + 1 < op.regions.len() {
                self.emit(MInst::new(Opc::SBranch, [], []));
                to_join.push((self.cur, self.f.blocks[self.cur].insts.len() - 1));
            }
        }
        let join = self.new_block();
        for (block, at) in to_join {
            self.f.blocks[block].insts[at].imm = join as i64;
        }
        self.set_results(op, &results);
        Ok(())
    }

    /// Registers for the results of the `scf.if_else` `op`, carried as `scf.for` iteration arguments are: an SGPR
    /// for each uniform result when `uniform` (the condition is uniform), a VGPR otherwise.
    fn if_results(&mut self, op: &Op, uniform: bool) -> Vec<(VRef, Val)> {
        let mut out = Vec::with_capacity(op.results.len());
        for &res in op.results.iter() {
            let ty = self.k.ty(res).clone();
            let uni = uniform && self.uni(res);
            out.push(self.carried(&ty, uni));
        }
        out
    }

    /// Binds the results of `op` to their registers once the join is reached.
    fn set_results(&mut self, op: &Op, results: &[(VRef, Val)]) {
        for (&res, &(_, view)) in op.results.iter().zip(results) {
            self.set(res, view);
        }
    }

    /// One branch of an `scf.if_else`: its ops, then a copy of each value its trailing `scf.yield` gives into the
    /// result registers. The copies come last, so under a divergent condition they write the branch's lanes only.
    fn if_branch(&mut self, region: &Region, results: &[(VRef, Val)]) -> Result<(), CompileError> {
        self.region(region)?;
        let yields = region.ops.last().filter(|y| y.kind == OpKind::Yield).map_or(&[][..], |y| &y.operands[..]);
        for (&(reg, _), &y) in results.iter().zip(yields) {
            self.copy_into(reg, y)?;
        }
        Ok(())
    }

    /// `cf.return`. Where every lane that gets here returns (not under a divergent `scf.if` or `scf.for`), the
    /// wave ends. Otherwise the lanes arriving here are added to `dead` and leave EXEC (the region's EXEC
    /// restores, `drop_dead_lanes`, keep them out); the wave ends once none is left, at the end of the
    /// outermost divergent region (`rejoin`).
    fn return_op(&mut self) {
        match self.dead {
            Some(dead) if self.divergent_depth > 0 => {
                let exec = self.exec();
                self.salu(self.lm(Opc::SOrB32), [r(dead)], [r(dead), exec]);
                self.emit(MInst::new(self.lm(Opc::SMovB32), [exec], [Opnd::Imm(0)]));
            }
            _ => self.emit(MInst::new(Opc::SEndpgm, [], [])),
        }
    }

    /// EXEC without the lanes that returned, after a restore of it.
    fn drop_dead_lanes(&mut self) {
        if let Some(dead) = self.dead {
            let exec = self.exec();
            self.salu(self.lm(Opc::SAndNot1B32), [exec], [exec, r(dead)]);
        }
    }

    /// After a divergent region: EXEC is restored without the lanes that returned, and a wave with none left ends.
    fn rejoin(&mut self) {
        if self.dead.is_none() {
            return;
        }
        self.drop_dead_lanes();
        if self.divergent_depth == 0 {
            self.emit(MInst::new(Opc::SCbranchExecnz, [], []));
            let skip = (self.cur, self.f.blocks[self.cur].insts.len() - 1);
            self.new_block();
            self.emit(MInst::new(Opc::SEndpgm, [], []));
            let after = self.new_block();
            self.f.blocks[skip.0].insts[skip.1].imm = after as i64;
        }
    }
}

/// The `MInst` modifiers of a cache policy `aux` (`rocke.core.ir.CPOL_*`:
/// sc0 1, nt 2, sc1 16): `M_GLC` is the sc0 bit of gfx950's memory formats.
fn cache_policy_mods(aux: i64) -> u32 {
    let mut mods = 0;
    if aux & 1 != 0 {
        mods |= M_GLC;
    }
    if aux & 2 != 0 {
        mods |= crate::target::gfx9::cpol::M_NT;
    }
    if aux & 16 != 0 {
        mods |= crate::target::gfx9::cpol::M_SC1;
    }
    mods
}

/// The nontemporal bit of a legalized global access (only gfx950's carry the
/// `nt` attribute: `target::gfx9::cpol`).
fn nontemporal(op: &Op) -> u32 {
    if op.bool_attr("nt") == Some(true) {
        crate::target::gfx9::cpol::M_NT
    } else {
        0
    }
}

/// The SOPC compare with the opposite outcome.
fn inverse_scmp(op: Opc) -> Option<Opc> {
    use Opc::*;
    Some(match op {
        SCmpEqI32 => SCmpLgI32,
        SCmpLgI32 => SCmpEqI32,
        SCmpGtI32 => SCmpLeI32,
        SCmpLeI32 => SCmpGtI32,
        SCmpGeI32 => SCmpLtI32,
        SCmpLtI32 => SCmpGeI32,
        SCmpEqU32 => SCmpLgU32,
        SCmpLgU32 => SCmpEqU32,
        SCmpGtU32 => SCmpLeU32,
        SCmpLeU32 => SCmpGtU32,
        SCmpGeU32 => SCmpLtU32,
        SCmpLtU32 => SCmpGeU32,
        SCmpEqU64 => SCmpLgU64,
        SCmpLgU64 => SCmpEqU64,
        _ => return None,
    })
}

/// Whether a `cf.return` of `kernel` is under an `scf.if` whose condition or an `scf.for` whose bounds differ
/// between lanes: only some of the lanes that reach it return.
fn returns_under_divergence(kernel: &Kernel, uniform: &[bool]) -> bool {
    let uni = |v: &ValueId| uniform.get(v.0 as usize) == Some(&true);
    let mut stack = vec![(&kernel.body, false)];
    while let Some((region, divergent)) = stack.pop() {
        for op in &region.ops {
            let inner = divergent
                || match op.kind {
                    OpKind::If | OpKind::IfElse | OpKind::IndexSwitch => !op.operands.first().is_some_and(uni),
                    OpKind::For => !op.operands.get(..3).is_some_and(|b| b.iter().all(uni)),
                    _ => false,
                };
            if op.kind == OpKind::Return && divergent {
                return true;
            }
            stack.extend(op.regions.iter().map(|r| (r, inner)));
        }
    }
    false
}

/// An op in `region` that is wrong under a partial EXEC mask: a WMMA writes
/// every lane whatever EXEC holds, and a barrier would leave the lanes that
/// stopped (and other waves) behind.
fn unsafe_under_partial_exec(region: &Region) -> Option<OpKind> {
    region.ops.iter().find_map(|op| match op.kind {
        OpKind::Mma | OpKind::Sync | OpKind::BarrierBare | OpKind::SyncLdsOnly => Some(op.kind),
        _ => op.regions.iter().find_map(unsafe_under_partial_exec),
    })
}

/// Hacker's Delight magic number `M` and shift `s` for signed 64-bit
/// division by `d >= 2`: with `q = mulhs(x, M) + (M < 0 ? x : 0) >> s`,
/// `x / d` is `q` plus one when `q` is negative.
fn signed_magic64(d: i64) -> (u64, u32) {
    let two63: u64 = 1 << 63;
    let ad = d as u64;
    let anc = two63 - 1 - two63 % ad;
    let mut p = 63u32;
    let (mut q1, mut r1) = (two63 / anc, two63 % anc);
    let (mut q2, mut r2) = (two63 / ad, two63 % ad);
    loop {
        p += 1;
        q1 = q1.wrapping_mul(2);
        r1 = r1.wrapping_mul(2);
        if r1 >= anc {
            q1 = q1.wrapping_add(1);
            r1 = r1.wrapping_sub(anc);
        }
        q2 = q2.wrapping_mul(2);
        r2 = r2.wrapping_mul(2);
        if r2 >= ad {
            q2 = q2.wrapping_add(1);
            r2 = r2.wrapping_sub(ad);
        }
        let delta = ad - r2;
        if !(q1 < delta || (q1 == delta && r1 == 0)) {
            break;
        }
    }
    (q2.wrapping_add(1), p - 64)
}

fn count_uses(region: &Region, uses: &mut [u32]) {
    for op in &region.ops {
        for v in &op.operands {
            uses[v.0 as usize] += 1;
        }
        for inner in &op.regions {
            count_uses(inner, uses);
        }
    }
}

fn has_side_effects(kind: OpKind) -> bool {
    use OpKind::*;
    matches!(
        kind,
        For | If
            | IfElse
            | IndexSwitch
            | Yield
            | Return
            | GlobalStore
            | GlobalStoreVec
            | GlobalAtomicAddF32
            | SmemStore
            | SmemStoreVec
            | BufferStoreVecF16
            | Sync
            | InlineAsmIdentity
            | GStore
            | GAtomicAddF32
            | LStore
            | SetPrio
            | WaitCnt
            | SchedBarrier
            | BarrierBare
            | SyncLdsOnly
            | LdsAtomicAdd
            | LAtomicAdd
            | BufferStoreScalar
            | GlobalAtomicAdd
            | GAtomicAdd
            | Fence
            | BufferStoreCp
            | TaggedPoll
            | SSleep
            | AtomicAddScoped
            | L2TouchLoad
            | L2TouchDrain
    )
}

/// 16-bit loads that become d16 loads straight into the half that receives
/// them, as LLVM selects them: divergent f16 global loads whose only use is
/// a later `vector.insert`, and pairs of f16 LDS loads whose only use is a
/// `vector.concat` into an f16x2, each with no side effect in between.
fn find_gathers(k: &Kernel, region: &Region, uniform: &[bool], uses: &[u32], out: &mut FxHashSet<ValueId>) {
    let mut lds_halves: FxHashMap<ValueId, usize> = FxHashMap::default();
    let mut last_effect = None;
    for (i, op) in region.ops.iter().enumerate() {
        for inner in &op.regions {
            find_gathers(k, inner, uniform, uses, out);
        }
        if has_side_effects(op.kind) {
            last_effect = Some(i);
        }
        if op.kind == OpKind::LLoad
            && matches!(k.ty(op.results[0]), Type::Vec(e, 1) if e.is_half())
            && uses[op.results[0].0 as usize] == 1
        {
            lds_halves.insert(op.results[0], i);
        }
        if op.kind == OpKind::Concat && matches!(k.ty(op.results[0]), Type::Vec(e, 2) if e.is_half()) {
            let (a, b) = (op.operands[0], op.operands[1]);
            if let (Some(&pa), Some(&pb)) = (lds_halves.get(&a), lds_halves.get(&b)) {
                if a != b && last_effect.is_none_or(|e| e < pa.min(pb)) {
                    out.insert(a);
                    out.insert(b);
                }
            }
        }
        if !matches!(op.kind, OpKind::GLoad | OpKind::BufferLoadScalar) {
            continue;
        }
        let v = op.results[0];
        if uniform[v.0 as usize] || !matches!(k.ty(v), Type::Scalar(e) if e.is_half()) || uses[v.0 as usize] != 1 {
            continue;
        }
        for later in &region.ops[i + 1..] {
            if later.kind == OpKind::Insert && later.operands[1] == v {
                if later.operands[0] != v && k.ty(later.results[0]).elem().is_half() {
                    out.insert(v);
                }
                break;
            }
            if has_side_effects(later.kind) || later.operands.contains(&v) {
                break;
            }
        }
    }
}

/// f16 insert chains that rewrite every element of their vector.
#[derive(Default)]
struct Chains {
    /// Head inserts whose source is dead because the chain rewrites it all.
    undef_src: FxHashSet<ValueId>,
    /// Loads, extracts and inserts folded into a merged LDS load.
    skip: FxHashSet<ValueId>,
    /// Chain tail -> (smem, address, byte offset of element 0, alignment).
    lds: FxHashMap<ValueId, (ValueId, ValueId, i64, i64)>,
    /// `-inf < x && x < +inf` -> x, whose compares are in `skip`.
    finite: FxHashMap<ValueId, ValueId>,
    /// i32 `or(zext(lo), shl(zext(hi), 16))` of two 16-bit values -> (lo, hi);
    /// the zexts and the shift are in `skip`.
    packs: FxHashMap<ValueId, (ValueId, ValueId)>,
    /// First of four dword LDS loads made one (`find_dword_quads`) -> the four
    /// results; the other three are in `skip`.
    quads: FxHashMap<ValueId, [ValueId; 4]>,
    /// Lever `ldsduos`: first of two dword LDS loads made one `ds_read_b64`
    /// (`find_dword_duos`) -> the two results; the second is in `skip`.
    duos: FxHashMap<ValueId, [ValueId; 2]>,
}

struct ChainCx<'a> {
    k: &'a Kernel,
    facts: &'a Facts,
    lds: &'a FxHashMap<ValueId, u32>,
    uses: &'a [u32],
    defs: &'a FxHashMap<ValueId, &'a Op>,
}

fn collect_defs<'a>(region: &'a Region, defs: &mut FxHashMap<ValueId, &'a Op>) {
    for op in &region.ops {
        for &r in &op.results {
            defs.insert(r, op);
        }
        for inner in &op.regions {
            collect_defs(inner, defs);
        }
    }
}

/// Largest power of two (capped at 64 KiB) known to divide `v`.
fn known_align(cx: &ChainCx, v: ValueId, depth: u32) -> i64 {
    const MAX: i64 = 1 << 16;
    if let Some(c) = cx.facts.int(v) {
        return if c == 0 { MAX } else { (c & c.wrapping_neg()).abs().min(MAX) };
    }
    let Some(op) = cx.defs.get(&v) else { return 1 };
    if depth > 8 {
        return 1;
    }
    let a = |i: usize| known_align(cx, op.operands[i], depth + 1);
    match op.kind {
        OpKind::Mul => (a(0) * a(1)).min(MAX),
        OpKind::Shl => match cx.facts.int(op.operands[1]) {
            Some(s) if (0..16).contains(&s) => (a(0) << s).min(MAX),
            _ => 1,
        },
        OpKind::Add | OpKind::Sub => a(0).min(a(1)),
        _ => 1,
    }
}

fn find_chains(cx: &ChainCx, region: &Region, out: &mut Chains) {
    for op in &region.ops {
        for inner in &op.regions {
            find_chains(cx, inner, out);
        }
    }
    let mut pos = FxHashMap::default();
    for (i, op) in region.ops.iter().enumerate() {
        for &r in &op.results {
            pos.insert(r, i);
        }
    }
    let f16_insert = |op: &Op| op.kind == OpKind::Insert && cx.k.ty(op.results[0]).elem().is_half();
    let linked: FxHashSet<ValueId> = region
        .ops
        .iter()
        .filter(|op| {
            f16_insert(op)
                && cx.uses[op.operands[0].0 as usize] == 1
                && pos.get(&op.operands[0]).is_some_and(|&j| f16_insert(&region.ops[j]))
        })
        .map(|op| op.operands[0])
        .collect();
    for (i, op) in region.ops.iter().enumerate() {
        if !f16_insert(op) || linked.contains(&op.results[0]) {
            continue;
        }
        let Type::Vec(_, lanes) = *cx.k.ty(op.results[0]) else { continue };
        let lanes = lanes as i64;
        let mut chain = vec![i];
        let mut src = op.operands[0];
        while linked.contains(&src) {
            let j = pos[&src];
            chain.push(j);
            src = region.ops[j].operands[0];
        }
        chain.reverse();
        let mut covered = vec![false; lanes as usize];
        for &j in &chain {
            if let Some(index) = region.ops[j].int_attr("index").filter(|x| (0..lanes).contains(x)) {
                covered[index as usize] = true;
            }
        }
        if covered.iter().all(|&c| c) && !lds_chain(cx, region, &pos, &chain, out) {
            out.undef_src.insert(region.ops[chain[0]].results[0]);
        }
    }
}

/// Folds a chain whose element `t` is a single-use f16 LDS load at byte
/// offset `first + 2t` from one address into one vector load, when the
/// address is at least dword aligned and nothing in between has a side effect.
fn lds_chain(cx: &ChainCx, region: &Region, pos: &FxHashMap<ValueId, usize>, chain: &[usize], out: &mut Chains) -> bool {
    let mut folded = Vec::new();
    let mut key: Option<(ValueId, ValueId, i64)> = None;
    let mut first_pos = chain[0];
    for (t, &j) in chain.iter().enumerate() {
        let insert = &region.ops[j];
        if insert.int_attr("index") != Some(t as i64) {
            return false;
        }
        let mut e = insert.operands[1];
        let Some(&p) = pos.get(&e) else { return false };
        let mut def = &region.ops[p];
        if def.kind == OpKind::Extract {
            if def.int_attr("index").unwrap_or(0) != 0 || cx.uses[e.0 as usize] != 1 {
                return false;
            }
            folded.push(e);
            e = def.operands[0];
            let Some(&q) = pos.get(&e) else { return false };
            def = &region.ops[q];
        }
        let bytes = match cx.k.ty(e) {
            Type::Vec(s, n) => s.bytes() * n,
            other => other.elem().bytes(),
        };
        if def.kind != OpKind::LLoad || !cx.k.ty(e).elem().is_half() || bytes != 2 || cx.uses[e.0 as usize] != 1 {
            return false;
        }
        let offset = def.int_attr("offset").unwrap_or(0);
        match key {
            None => key = Some((def.operands[0], def.operands[1], offset)),
            Some((smem, addr, first)) => {
                if def.operands[0] != smem || def.operands[1] != addr || offset != first + 2 * t as i64 {
                    return false;
                }
            }
        }
        first_pos = first_pos.min(pos[&e]);
        folded.push(e);
    }
    let Some((smem, addr, first)) = key else { return false };
    let tail = *chain.last().expect("chain is non-empty");
    if region.ops[first_pos..=tail].iter().any(|op| has_side_effects(op.kind)) {
        return false;
    }
    let Some(&base) = cx.lds.get(&smem) else { return false };
    let start = base as i64 + first;
    let align = known_align(cx, addr, 0).min(if start == 0 { 1 << 16 } else { start & start.wrapping_neg() });
    if align < 4 {
        return false;
    }
    folded.extend(chain[..chain.len() - 1].iter().map(|&j| region.ops[j].results[0]));
    out.skip.extend(folded);
    out.lds.insert(region.ops[tail].results[0], (smem, addr, first, align));
    true
}

/// Four dword LDS loads (f32 or i32, scalar or one-element vectors) of one
/// address at byte offsets `o` to `o + 12`, in program order with nothing
/// in between that has a side effect, the address and `o` 16-byte aligned:
/// one `ds_load_b128` at the first (the scalar reads of a block reduction).
fn find_dword_quads(cx: &ChainCx, region: &Region, gathers: &FxHashSet<ValueId>, out: &mut Chains, all: bool) {
    for op in &region.ops {
        for inner in &op.regions {
            find_dword_quads(cx, inner, gathers, out, all);
        }
    }
    let dword = |v: ValueId| {
        matches!(cx.k.ty(v), Type::Scalar(Scalar::F32 | Scalar::I32) | Type::Vec(Scalar::F32 | Scalar::I32, 1))
    };
    let mut effects = vec![0u32; region.ops.len() + 1];
    let mut at: FxHashMap<(ValueId, ValueId, i64), Option<usize>> = FxHashMap::default();
    for (i, op) in region.ops.iter().enumerate() {
        effects[i + 1] = effects[i] + has_side_effects(op.kind) as u32;
        if op.kind == OpKind::LLoad && dword(op.results[0]) && !gathers.contains(&op.results[0]) {
            let key = (op.operands[0], op.operands[1], op.int_attr("offset").unwrap_or(0));
            at.entry(key).and_modify(|p| *p = None).or_insert(Some(i));
        }
    }
    let mut taken = FxHashSet::default();
    for (i, op) in region.ops.iter().enumerate() {
        if op.kind != OpKind::LLoad || taken.contains(&i) || !(all || super::op_lever(op, "ldsquads")) {
            continue;
        }
        let (smem, addr, first) = (op.operands[0], op.operands[1], op.int_attr("offset").unwrap_or(0));
        if at.get(&(smem, addr, first)) != Some(&Some(i)) {
            continue;
        }
        let Some(&base) = cx.lds.get(&smem) else { continue };
        if (base as i64 + first) % 16 != 0 || known_align(cx, addr, 0) % 16 != 0 {
            continue;
        }
        let rest: Option<Vec<usize>> = (1..4).map(|k| at.get(&(smem, addr, first + 4 * k)).copied().flatten()).collect();
        let Some(rest) = rest else { continue };
        let last = rest[2];
        let ordered = i < rest[0] && rest[0] < rest[1] && rest[1] < last;
        if !ordered || effects[last + 1] != effects[i] || rest.iter().any(|p| taken.contains(p)) {
            continue;
        }
        let quad = [i, rest[0], rest[1], last].map(|p| region.ops[p].results[0]);
        taken.extend([i, rest[0], rest[1], last]);
        out.skip.extend(&quad[1..]);
        out.quads.insert(quad[0], quad);
    }
}

/// Two dword LDS loads (f32 or i32, scalar or one-element vectors) of one
/// address at byte offsets `o` and `o + 4`, in program order with nothing in
/// between that has a side effect, the address and `o` 8-byte aligned, not
/// already in a quad: one `ds_read_b64` at the first (lever `ldsduos`).
fn find_dword_duos(cx: &ChainCx, region: &Region, gathers: &FxHashSet<ValueId>, out: &mut Chains) {
    for op in &region.ops {
        for inner in &op.regions {
            find_dword_duos(cx, inner, gathers, out);
        }
    }
    let dword = |v: ValueId| {
        matches!(cx.k.ty(v), Type::Scalar(Scalar::F32 | Scalar::I32) | Type::Vec(Scalar::F32 | Scalar::I32, 1))
    };
    let in_quad: FxHashSet<ValueId> = out.quads.values().flatten().copied().collect();
    let mut effects = vec![0u32; region.ops.len() + 1];
    let mut at: FxHashMap<(ValueId, ValueId, i64), Option<usize>> = FxHashMap::default();
    for (i, op) in region.ops.iter().enumerate() {
        effects[i + 1] = effects[i] + has_side_effects(op.kind) as u32;
        if op.kind == OpKind::LLoad && dword(op.results[0]) && !gathers.contains(&op.results[0]) && !in_quad.contains(&op.results[0]) {
            let key = (op.operands[0], op.operands[1], op.int_attr("offset").unwrap_or(0));
            at.entry(key).and_modify(|p| *p = None).or_insert(Some(i));
        }
    }
    let mut taken = FxHashSet::default();
    for (i, op) in region.ops.iter().enumerate() {
        if op.kind != OpKind::LLoad || taken.contains(&i) || !super::op_lever(op, "ldsduos") {
            continue;
        }
        let (smem, addr, first) = (op.operands[0], op.operands[1], op.int_attr("offset").unwrap_or(0));
        if at.get(&(smem, addr, first)) != Some(&Some(i)) {
            continue;
        }
        let Some(&base) = cx.lds.get(&smem) else { continue };
        if (base as i64 + first) % 8 != 0 || known_align(cx, addr, 0) % 8 != 0 {
            continue;
        }
        let Some(second) = at.get(&(smem, addr, first + 4)).copied().flatten() else { continue };
        if second <= i || effects[second + 1] != effects[i] || taken.contains(&second) || !super::op_lever(&region.ops[second], "ldsduos") {
            continue;
        }
        let duo = [i, second].map(|p| region.ops[p].results[0]);
        taken.extend([i, second]);
        out.skip.insert(duo[1]);
        out.duos.insert(duo[0], duo);
    }
}

/// Finiteness tests `fcmp ogt x, -inf && fcmp olt x, +inf` whose compares
/// have no other use: one `v_cmp_class_f32` of the finite classes.
fn find_finite_tests(cx: &ChainCx, region: &Region, out: &mut Chains) {
    for op in &region.ops {
        for inner in &op.regions {
            find_finite_tests(cx, inner, out);
        }
        if op.kind != OpKind::And || *cx.k.ty(op.results[0]) != Type::Scalar(Scalar::I1) {
            continue;
        }
        let bound = |v: ValueId| -> Option<(ValueId, bool)> {
            let def = cx.defs.get(&v)?;
            if def.kind != OpKind::Fcmp || cx.uses[v.0 as usize] != 1 {
                return None;
            }
            let Some(super::opt::Konst::F32(limit)) = cx.facts.konst.get(def.operands[1].0 as usize).copied().flatten()
            else {
                return None;
            };
            match (def.str_attr("pred")?, limit) {
                ("ogt", 0xff80_0000) => Some((def.operands[0], false)),
                ("olt", 0x7f80_0000) => Some((def.operands[0], true)),
                _ => None,
            }
        };
        if let (Some((x, upper)), Some((y, other))) = (bound(op.operands[0]), bound(op.operands[1])) {
            if x == y && upper != other {
                out.finite.insert(op.results[0], x);
                out.skip.extend([op.operands[0], op.operands[1]]);
            }
        }
    }
}

/// `or(zext(a), shl(zext(b), 16))` of two 16-bit values whose zexts and
/// shift have no other use: one v_perm_b32 of the two halves, as LLVM
/// selects it, instead of masking, shifting and merging.
fn find_half_packs(cx: &ChainCx, region: &Region, uniform: &[bool], out: &mut Chains) {
    for op in &region.ops {
        for inner in &op.regions {
            find_half_packs(cx, inner, uniform, out);
        }
        if op.kind != OpKind::Or || *cx.k.ty(op.results[0]) != Type::Scalar(Scalar::I32) || uniform[op.results[0].0 as usize] {
            continue;
        }
        let zext16 = |v: ValueId| -> Option<ValueId> {
            let def = cx.defs.get(&v).filter(|d| d.kind == OpKind::Zext)?;
            let half = *cx.k.ty(def.operands[0]) == Type::Scalar(Scalar::I16);
            (half && cx.uses[v.0 as usize] == 1).then(|| def.operands[0])
        };
        let shifted = |v: ValueId| -> Option<(ValueId, ValueId)> {
            let def = cx.defs.get(&v)?;
            if def.kind != OpKind::Shl || cx.uses[v.0 as usize] != 1 || cx.facts.int(def.operands[1]) != Some(16) {
                return None;
            }
            Some((def.operands[0], zext16(def.operands[0])?))
        };
        let (a, b) = (op.operands[0], op.operands[1]);
        for (x, y) in [(a, b), (b, a)] {
            if let (Some(lo), Some((z, hi))) = (zext16(x), shifted(y)) {
                out.packs.insert(op.results[0], (lo, hi));
                out.skip.extend([x, y, z]);
                break;
            }
        }
    }
}

/// f32 `arith.fneg` results whose every use is an operand of an f32
/// `arith.fma`, with the negated value: the FMAs take it with a negation
/// modifier, as LLVM folds them, and the negation itself is never emitted.
fn find_fneg_fma(k: &Kernel, region: &Region, negs: &mut FxHashMap<ValueId, ValueId>, fma_uses: &mut FxHashMap<ValueId, u32>) {
    for op in &region.ops {
        if op.kind == OpKind::Fneg && *k.ty(op.results[0]) == Type::Scalar(Scalar::F32) {
            negs.insert(op.results[0], op.operands[0]);
        }
        if op.kind == OpKind::Fma && *k.ty(op.results[0]) == Type::Scalar(Scalar::F32) {
            for v in &op.operands {
                if negs.contains_key(v) {
                    *fma_uses.entry(*v).or_default() += 1;
                }
            }
        }
        for inner in &op.regions {
            find_fneg_fma(k, inner, negs, fma_uses);
        }
    }
}

/// `or(zext(bitcast_i16(lo)), shl(zext(bitcast_i16(hi)), 16))`, two f16 bit
/// patterns packed into an i32, whose intermediates have no other use: the
/// pair is built in the two halves of one register, from the f32 values
/// (or f32 products) when single-use f16 conversions produce the halves.
/// Every op that folds in goes to `skip`.
fn find_f16_packs(cx: &ChainCx, region: &Region, packs: &mut FxHashMap<ValueId, [PackPart; 2]>, skip: &mut FxHashSet<ValueId>) {
    let single = |v: ValueId| cx.uses[v.0 as usize] == 1;
    let def = |v: ValueId| cx.defs.get(&v).copied();
    // The 16-bit value a single-use `zext(i16)` widens; the folded ops go to `chain`.
    let zext16 = |v: ValueId, chain: &mut Vec<ValueId>| -> Option<ValueId> {
        let z = def(v).filter(|d| d.kind == OpKind::Zext && single(v))?;
        let s = z.operands[0];
        if *cx.k.ty(s) != Type::Scalar(Scalar::I16) {
            return None;
        }
        chain.push(v);
        match def(s) {
            Some(b) if b.kind == OpKind::Bitcast && single(s) && *cx.k.ty(b.operands[0]) == Type::Scalar(Scalar::F16) => {
                chain.push(s);
                Some(b.operands[0])
            }
            _ => Some(s),
        }
    };
    for op in &region.ops {
        for inner in &op.regions {
            find_f16_packs(cx, inner, packs, skip);
        }
        if op.kind != OpKind::Or || *cx.k.ty(op.results[0]) != Type::Scalar(Scalar::I32) {
            continue;
        }
        let (x, y) = (op.operands[0], op.operands[1]);
        let mut found = None;
        for (lo, hi) in [(x, y), (y, x)] {
            let mut chain = Vec::new();
            let Some(l) = zext16(lo, &mut chain) else { continue };
            let Some(sh) = def(hi).filter(|d| d.kind == OpKind::Shl && single(hi) && cx.facts.int(d.operands[1]) == Some(16))
            else {
                continue;
            };
            let Some(h) = zext16(sh.operands[0], &mut chain) else { continue };
            chain.push(hi);
            found = Some((l, h, chain));
            break;
        }
        let Some((l, h, chain)) = found else { continue };
        let mut part = |v: ValueId| -> PackPart {
            let cast = def(v).filter(|d| d.kind == OpKind::CastF32To && d.str_attr("target") == Some("f16") && single(v));
            let Some(c) = cast else { return PackPart::Half(v) };
            skip.insert(v);
            let f = c.operands[0];
            match def(f).filter(|d| d.kind == OpKind::Fmul && *cx.k.ty(f) == Type::Scalar(Scalar::F32) && single(f)) {
                Some(m) => {
                    skip.insert(f);
                    PackPart::Mix(m.operands[0], m.operands[1])
                }
                None => PackPart::Cvt(f),
            }
        };
        let parts = [part(l), part(h)];
        skip.extend(chain);
        packs.insert(op.results[0], parts);
    }
}

/// The scalar f16 conversions `gfx9::trunc_mix` marked whose f32 is still an `arith.fmul` or `arith.fma` after
/// optimization: one `v_fma_mixlo_f16` rounds the exact result once, as LLVM selects them. The product or FMA is
/// skipped when the conversion is its only reader.
fn find_scalar_trunc_mix(
    cx: &ChainCx,
    region: &Region,
    found: &mut FxHashMap<ValueId, (ValueId, ValueId, Option<ValueId>)>,
    skip: &mut FxHashSet<ValueId>,
) {
    let f32_scalar = Type::Scalar(Scalar::F32);
    for op in &region.ops {
        for inner in &op.regions {
            find_scalar_trunc_mix(cx, inner, found, skip);
        }
        if op.attr(crate::target::gfx9::trunc_mix::MARK).is_none() || skip.contains(&op.results[0]) {
            continue;
        }
        let x = op.operands[0];
        let Some(d) = cx.defs.get(&x).filter(|d| matches!(d.kind, OpKind::Fmul | OpKind::Fma)) else { continue };
        if *cx.k.ty(x) != f32_scalar || d.operands.iter().any(|&o| *cx.k.ty(o) != f32_scalar) {
            continue;
        }
        found.insert(op.results[0], (d.operands[0], d.operands[1], (d.kind == OpKind::Fma).then(|| d.operands[2])));
        if cx.uses[x.0 as usize] == 1 {
            skip.insert(x);
        }
    }
}

/// f16 `vector.trunc_f32_to` of a single-use product of even-length f32
/// vectors: the product folds into the conversion (`trunc_mix`).
fn find_trunc_products(cx: &ChainCx, region: &Region, found: &mut FxHashMap<ValueId, (ValueId, ValueId)>, skip: &mut FxHashSet<ValueId>) {
    for op in &region.ops {
        for inner in &op.regions {
            find_trunc_products(cx, inner, found, skip);
        }
        if op.kind != OpKind::TruncF32To || op.str_attr("target") != Some("f16") {
            continue;
        }
        let x = op.operands[0];
        let Some(m) = cx.defs.get(&x).filter(|d| matches!(d.kind, OpKind::Fmul | OpKind::VecMul) && cx.uses[x.0 as usize] == 1) else {
            continue;
        };
        if matches!(*cx.k.ty(x), Type::Vec(Scalar::F32, n) if n % 2 == 0)
            && m.operands.iter().all(|&o| *cx.k.ty(o) == *cx.k.ty(x))
        {
            found.insert(op.results[0], (m.operands[0], m.operands[1]));
            skip.insert(x);
        }
    }
}

/// `tile.wave_any` / `tile.wave_all` / `tile.wave_ballot` of a single-use `select(c, k1, k2)` of
/// constants: the vote reads c's lane mask and the select is never emitted.
fn find_vote_selects(cx: &ChainCx, region: &Region, votes: &mut FxHashMap<ValueId, (ValueId, bool, bool)>, skip: &mut FxHashSet<ValueId>) {
    for op in &region.ops {
        for inner in &op.regions {
            find_vote_selects(cx, inner, votes, skip);
        }
        if !matches!(op.kind, OpKind::WaveAny | OpKind::WaveAll | OpKind::WaveBallot) {
            continue;
        }
        let p = op.operands[0];
        let Some(s) = cx.defs.get(&p).filter(|d| d.kind == OpKind::Select && cx.uses[p.0 as usize] == 1) else {
            continue;
        };
        let (Some(a), Some(b)) = (cx.facts.int(s.operands[1]), cx.facts.int(s.operands[2])) else { continue };
        if *cx.k.ty(s.operands[0]) == Type::Scalar(Scalar::I1) {
            votes.insert(p, (s.operands[0], a != 0, b != 0));
            skip.insert(p);
        }
    }
}

/// Two `ds_store_b32` to one address register, consecutive among the block's
/// LDS accesses, become one `ds_store_2addr_b32` at the second, as LLVM pairs
/// them. Each dword offset takes 8 bits, so the address is rebased by a
/// multiple of 1 KiB when needed. The first store moves down only past
/// instructions that neither touch LDS, write EXEC, nor redefine its operands.
fn pair_lds_stores(f: &mut MFunc) {
    let overlaps = |a: &Opnd, b: &Opnd| match (a, b) {
        (Opnd::R(x), Opnd::R(y)) => x.reg == y.reg && x.off < y.off + y.n && y.off < x.off + x.n,
        _ => false,
    };
    for b in 0..f.blocks.len() {
        // A block with fewer than two stores that may pair comes out as it is.
        if f.blocks[b].insts.iter().filter(|inst| pairable_lds_store(inst)).nth(1).is_none() {
            continue;
        }
        let insts = std::mem::take(&mut f.blocks[b].insts);
        let mut out: Vec<Option<MInst>> = Vec::with_capacity(insts.len());
        // The last LDS access, when it is a single-dword store that may still pair.
        let mut open: Option<usize> = None;
        let mut rebased: FxHashMap<(VRef, u32), VRef> = FxHashMap::default();
        for inst in insts {
            let flags = inst.op.flags();
            let single = inst.op == Opc::DsStoreB32 && matches!(inst.uses[0], Opnd::R(_)) && inst.imm & 3 == 0;
            if let (true, Some(p)) = (single, open) {
                let first = out[p].as_ref().expect("open store is live");
                let (o0, o1) = (first.imm as u32, inst.imm as u32);
                let base = o0.min(o1) & !1023;
                if first.uses[0] == inst.uses[0] && o0 != o1 && (o0.max(o1) - base) / 4 <= 255 {
                    let first = out[p].take().expect("open store is live");
                    let mut addr = first.uses[0];
                    if base > 0 {
                        let Opnd::R(a) = addr else { unreachable!("checked above") };
                        let new = *rebased.entry((a, base)).or_insert_with(|| {
                            let reg = f.vregs.len() as u32;
                            f.vregs.push(VRegInfo { class: Class::V, size: 1, align: 1, fixed: None });
                            let v = VRef { reg, off: 0, n: 1 };
                            out.push(Some(MInst::new(Opc::VAddNcU32, [Opnd::R(v)], [Opnd::Imm(base), addr])));
                            v
                        });
                        addr = Opnd::R(new);
                    }
                    let offsets = ((o0 - base) / 4 | (o1 - base) / 4 << 8) as i64;
                    out.push(Some(
                        MInst::new(Opc::DsStore2addrB32, [], [addr, first.uses[1], inst.uses[1]]).with_imm(offsets),
                    ));
                    open = None;
                    continue;
                }
            }
            if let Some(p) = open {
                let first = out[p].as_ref().expect("open store is live");
                let clobbers = inst.defs.iter().any(|d| first.uses.iter().any(|u| overlaps(d, u)));
                if clobbers || flags & (F_LDS | F_DEF_EXEC | F_BRANCH | F_END | F_FENCE) != 0 || inst.op == Opc::SBarrier {
                    open = None;
                }
            }
            if !rebased.is_empty() {
                rebased.retain(|(a, _), _| !inst.defs.iter().any(|d| overlaps(d, &Opnd::R(*a))));
            }
            if single {
                open = Some(out.len());
            }
            out.push(Some(inst));
        }
        f.blocks[b].insts = out.into_iter().flatten().collect();
    }
}

/// The stores `pair_lds_stores` may pair (its `single`).
fn pairable_lds_store(inst: &MInst) -> bool {
    inst.op == Opc::DsStoreB32 && matches!(inst.uses[0], Opnd::R(_)) && inst.imm & 3 == 0
}

fn find_block_ids(region: &Region, used: &mut [bool; 3]) {
    for op in &region.ops {
        if op.kind == OpKind::BlockId {
            match op.str_attr("axis") {
                None | Some("x") => used[0] = true,
                Some("y") => used[1] = true,
                _ => used[2] = true,
            }
        }
        for inner in &op.regions {
            find_block_ids(inner, used);
        }
    }
}

pub fn select(
    kernel: &Kernel,
    facts: &Facts,
    uniform: Vec<bool>,
    lds: &FxHashMap<ValueId, u32>,
    lds_size: u32,
) -> Result<IselResult, CompileError> {
    select_for(Target::Gfx1151, kernel, facts, uniform, lds, lds_size)
}

/// Selection for `target`; the machine function carries it on.
/// rust-compiler-v2 (requests R1): the allocations whose reads skip the waits for DMA into them: under lever
/// `dmamanual` the `tile.smem_alloc` results with `dma_sync = "manual"`, under lever `dmamanualring` those named
/// `%ring*` (rocKE's MXFP6 line rings, `name_hint="ring{X}"`, without a rocKE-side attribute).
fn manual_dma_allocs(kernel: &Kernel) -> FxHashSet<ValueId> {
    let by_attr = super::kernel_lever("dmamanual") || super::scoped_anywhere(kernel, "dmamanual");
    let by_name = super::kernel_lever("dmamanualring") || super::scoped_anywhere(kernel, "dmamanualring")
        || manual_dma_writes(kernel);
    let mut out = FxHashSet::default();
    if !(by_attr || by_name) {
        return out;
    }
    super::analysis::preorder(&kernel.body, |op| {
        if op.kind != OpKind::SmemAlloc {
            return;
        }
        let marked = by_attr && op.str_attr("dma_sync") == Some("manual");
        for &r in &op.results {
            if marked || (by_name && kernel.name_of(r).starts_with("%ring")) {
                out.insert(r);
            }
        }
    });
    out
}

/// kernel-agent lever `dmamanualringw` (implies `dmamanualring`): the LDS writes of the `%ring*` allocations skip
/// the waits for DMA into them as well (the kernel keeps writes and in-flight DMAs on disjoint bytes -- rocKE's line2m
/// remnant buffer -- and orders them with its own vmcnt / barrier model).
fn manual_dma_writes(kernel: &Kernel) -> bool {
    super::kernel_lever("dmamanualringw") || super::scoped_anywhere(kernel, "dmamanualringw")
}

pub fn select_for(
    target: Target,
    kernel: &Kernel,
    facts: &Facts,
    uniform: Vec<bool>,
    lds: &FxHashMap<ValueId, u32>,
    lds_size: u32,
) -> Result<IselResult, CompileError> {
    let mut wg_ids = [false; 3];
    find_block_ids(&kernel.body, &mut wg_ids);
    // Workgroup id x is always delivered; it anchors the SGPR layout.
    wg_ids[0] = true;
    let mut uses = vec![0u32; kernel.values.len()];
    count_uses(&kernel.body, &mut uses);
    let mut gathers = FxHashSet::default();
    if isel_hooks::d16_keeps_other_half(target) {
        find_gathers(kernel, &kernel.body, &uniform, &uses, &mut gathers);
    }
    // At most one definition per value; the map is only looked up.
    let mut defs = FxHashMap::with_capacity_and_hasher(kernel.values.len(), Default::default());
    collect_defs(&kernel.body, &mut defs);
    let mut chains = Chains::default();
    let cx = ChainCx { k: kernel, facts, lds, uses: &uses, defs: &defs };
    find_chains(&cx, &kernel.body, &mut chains);
    // Lever `ldsquads`: gfx950 merges four aligned dword LDS loads too.
    // Read per load: the first load's scope decides.
    if target == Target::Gfx1151 || super::kernel_lever("ldsquads") || super::scoped_anywhere(kernel, "ldsquads") {
        find_dword_quads(&cx, &kernel.body, &gathers, &mut chains, target == Target::Gfx1151);
    }
    // Lever `ldsduos` (PLAN decision 18): two aligned dword LDS loads of one address merge into one
    // `ds_read_b64` (the loads `ldsquads` left), as LLVM's load-store optimizer merges a value / index pair.
    if target == Target::Gfx950 && (super::kernel_lever("ldsduos") || super::scoped_anywhere(kernel, "ldsduos")) {
        find_dword_duos(&cx, &kernel.body, &gathers, &mut chains);
    }
    find_finite_tests(&cx, &kernel.body, &mut chains);
    find_half_packs(&cx, &kernel.body, &uniform, &mut chains);
    let mut packs = FxHashMap::default();
    find_f16_packs(&cx, &kernel.body, &mut packs, &mut chains.skip);
    let mut vote_sel = FxHashMap::default();
    find_vote_selects(&cx, &kernel.body, &mut vote_sel, &mut chains.skip);
    let mut trunc_mul = FxHashMap::default();
    find_trunc_products(&cx, &kernel.body, &mut trunc_mul, &mut chains.skip);
    let mut scalar_mix = FxHashMap::default();
    if target == Target::Gfx950 {
        find_scalar_trunc_mix(&cx, &kernel.body, &mut scalar_mix, &mut chains.skip);
    }
    let (mut negs, mut fma_uses) = (FxHashMap::default(), FxHashMap::default());
    find_fneg_fma(kernel, &kernel.body, &mut negs, &mut fma_uses);
    let fneg_fma = negs.into_iter().filter(|(v, _)| fma_uses.get(v) == Some(&uses[v.0 as usize])).collect();
    let mut isel = Isel {
        burs: None,
        scope: 0,
        k: kernel,
        facts,
        uniform,
        f: MFunc { target, ..MFunc::default() },
        cur: 0,
        cur_loc: NO_LOC,
        loc_ids: FxHashMap::default(),
        vals: vec![None; kernel.values.len()],
        lds,
        depth: 0,
        dead: None,
        divergent_depth: 0,
        single_wave: kernel.max_workgroup_size <= target.info().wave,
        t: target.info(),
        kernarg_ptr: VRef { reg: 0, off: 0, n: 2 },
        preload: FxHashMap::default(),
        tid: VRef { reg: 0, off: 0, n: 1 },
        bid: [None; 3],
        zero_v: None,
        uses,
        gathers,
        chains,
        deferred: FxHashMap::default(),
        canonical: Vec::new(),
        canon64: FxHashSet::default(),
        lane_sel: None,
        splats: FxHashMap::default(),
        fneg_fma,
        packs,
        vote_sel,
        trunc_mul,
        scalar_mix,
        mem_tags: if super::debug_flag("noalias") { Vec::new() } else { super::alias::value_tags(kernel) },
        lds_dma: match target {
            Target::Gfx950 => crate::target::gfx9::lds_dma::Facts::of(kernel),
            Target::Gfx1151 => Default::default(),
        },
        ds_bases: FxHashMap::default(),
        loop_frames: Vec::new(),
        ds_hoisted: FxHashMap::default(),
        zero_hi16: Default::default(),
        dma_manual: manual_dma_allocs(kernel),
        dma_manual_writes: manual_dma_writes(kernel),
        const_vecs: FxHashMap::default(),
    };
    // With lever scopes every op of the source has one (`opt::inherit_scopes`; outside every scope the empty
    // one): scope 0 is left to the ops passes made, whose instructions take their neighbours' (`MFunc::fill_scopes`).
    if super::scoped_kernel(kernel) && isel.f.scopes.is_empty() {
        isel.f.scopes.push(std::sync::Arc::default());
    }
    if super::debug_flag("burs") {
        isel.burs = Some(burs::plan(&isel));
    }
    isel.f.blocks.push(MBlock::default());
    let kernarg = isel.vreg(Class::S, 2, 2);
    isel.f.vregs[kernarg.reg as usize].fixed = Some(0);
    isel.kernarg_ptr = kernarg;
    // Kernarg preload (gfx950): the hardware writes the preloaded arguments
    // into the user SGPRs after the kernarg pointer.
    if target == Target::Gfx1151 && (kernel.passes.kernarg_preload || kernel.params.iter().any(|p| p.inreg)) {
        return Err(unsupported("kernarg preload (inreg) on gfx1151"));
    }
    let (preloaded, preload) = super::opt::kernarg_preload(kernel);
    for (index, first) in preloaded {
        let dwords = kernel.params[index].ty.dwords() as u8;
        let fixed = isel.vreg(Class::S, dwords, dwords.min(2));
        isel.f.vregs[fixed.reg as usize].fixed = Some(2 + first as u16);
        isel.preload.insert(index, fixed);
    }
    let mut next_sgpr = 2 + preload as u16;
    for axis in 0..3 {
        if wg_ids[axis] {
            let fixed = isel.vreg(Class::S, 1, 1);
            isel.f.vregs[fixed.reg as usize].fixed = Some(next_sgpr);
            next_sgpr += 1;
            let copy = isel.sreg(1);
            isel.copy(copy, r(fixed));
            isel.bid[axis] = Some(copy);
        }
    }
    let tid_fixed = isel.vreg(Class::V, 1, 1);
    isel.f.vregs[tid_fixed.reg as usize].fixed = Some(0);
    let tid = isel.vgpr(1);
    isel.copy(tid, r(tid_fixed));
    isel.tid = tid;
    if returns_under_divergence(kernel, &isel.uniform) {
        let dead = isel.mreg();
        isel.emit(MInst::new(isel.lm(Opc::SMovB32), [r(dead)], [Opnd::Imm(0)]));
        isel.dead = Some(dead);
    }
    isel.region(&kernel.body)?;
    let last = isel.f.blocks.last().and_then(|b| b.insts.last()).map(|i| i.op);
    if last != Some(Opc::SEndpgm) {
        isel.emit(MInst::new(Opc::SEndpgm, [], []));
    }
    pair_lds_stores(&mut isel.f);
    if let Some(z) = isel.zero_v {
        isel.f.blocks[0].insts.insert(0, MInst::new(Opc::Copy, [r(z)], [Opnd::Imm(0)]));
    }
    if let Some(s) = isel.lane_sel {
        isel.f.blocks[0].insts.insert(0, MInst::new(Opc::Copy, [r(s)], [Opnd::Imm(PERMLANEX16_SEL.0)]));
    }
    let (_, kernarg_size) = super::opt::kernarg_layout(kernel);
    Ok(IselResult {
        func: isel.f,
        kernarg_size,
        lds_size,
        wg_ids,
        preload,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn insts(text: &str) -> Vec<MInst> {
        let compiled = super::super::compile(text).unwrap_or_else(|e| panic!("{e}"));
        compiled.func.blocks.into_iter().flat_map(|b| b.insts).collect()
    }

    fn kernel(params: &str, body: &str) -> String {
        format!(
            "ckdsl.ir v1\nkernel @probe {{\n  attrs {{ max_workgroup_size = i:64 }}\n  params {{\n{params}  }}\n  \
             region @entry {{\n    %tid : i32 = gpu.thread_id (  ) {{ axis = s:\"x\" }}\n{body}    cf.return (  )\n  }}\n}}\n"
        )
    }

    #[test]
    fn fmax_quiets_only_sources_that_may_be_signaling() {
        let params = "    %X : ptr<f32,global>\n    %Y : ptr<f32,global>\n    %s : f32\n";
        let body = r#"    %a : f32 = memref.global_load_typed ( %X, %tid ) { align = i:4, elem_type = s:"f32" }
    %c64 : i32 = arith.constant (  ) { ity = s:"i32", value = i:64 }
    %t2 : i32 = arith.add ( %tid, %c64 )
    %b : f32 = memref.global_load_typed ( %X, %t2 ) { align = i:4, elem_type = s:"f32" }
    %mul : f32 = arith.fmul ( %a, %b )
    %bc : i32 = arith.bitcast ( %mul ) { target = s:"i32" }
    %sw : i32 = tile.ds_swizzle_xor ( %bc ) { xor_mask = i:1 }
    %swf : f32 = arith.bitcast ( %sw ) { target = s:"f32" }
    %snan : i32 = arith.constant (  ) { ity = s:"i32", value = i:2141192192 }
    %snanf : f32 = arith.bitcast ( %snan ) { target = s:"f32" }
    %m1 : f32 = arith.fmax ( %a, %b )
    %m2 : f32 = arith.fmax ( %mul, %swf )
    %m3 : f32 = arith.fmax ( %s, %mul )
    %m4 : f32 = arith.fmax ( %snanf, %mul )
    %m5 : f32 = arith.fmax ( %a, %a )
    %r1 : f32 = arith.fadd ( %m1, %m2 )
    %r2 : f32 = arith.fadd ( %m3, %m4 )
    %r3 : f32 = arith.fadd ( %r1, %r2 )
    %r4 : f32 = arith.fadd ( %r3, %m5 )
    memref.global_store_typed ( %Y, %tid, %r4 ) { align = i:4, elem_type = s:"f32" }
"#;
        let insts = insts(&kernel(params, body));
        // Sources of every f32 max, including the halves of VOPD pairs and
        // the two maxes of a v_max3_f32 (the peephole pass folds a max into
        // the max reading it): max(max(s0, s1), s2), whose outer max reads
        // the inner result and s2.
        let mut maxes: Vec<&[Opnd]> = Vec::new();
        for i in &insts {
            if i.op == Opc::VMaxF32 {
                maxes.push(&i.uses);
            } else if i.op == Opc::VMax3F32 {
                maxes.push(&i.uses[..2]);
                maxes.push(&i.uses[2..]);
            } else if i.op == Opc::VDual {
                let (x, y) = i.uses.split_at(i.mods as usize);
                for (code, srcs) in [(i.imm & 0xff, x), (i.imm >> 8 & 0xff, y)] {
                    if vopd_name(code as u8) == "v_dual_max_f32" {
                        maxes.push(srcs);
                    }
                }
            }
        }
        let quiets = maxes.iter().filter(|s| s.len() == 2 && s[0] == s[1]).count();
        // %a and %b for m1, the argument %s for m3; m2's sources are
        // arithmetic, m4's signaling constant folds, m5 is %a itself.
        assert_eq!((maxes.len(), quiets), (7, 3));
        assert!(maxes.iter().any(|s| s.contains(&Opnd::Imm(0x7fc0_0000))));
        assert!(!maxes.iter().any(|s| s.contains(&Opnd::Imm(0x7fa0_0000))));
    }

    fn count(insts: &[MInst], op: Opc) -> usize {
        insts.iter().filter(|i| i.op == op).count()
    }

    #[test]
    fn uniform_i64_clamp_selects_register_pairs() {
        let params = "    %Y : ptr<f32,global>\n    %a : i64\n    %b : i64\n";
        let body = r#"    %c0 : i64 = arith.constant (  ) { ity = s:"i64", value = i:0 }
    %lt : i1 = arith.cmp ( %a, %b ) { pred = s:"lt" }
    %mn : i64 = arith.select ( %lt, %a, %b )
    %neg : i1 = arith.cmp ( %mn, %c0 ) { pred = s:"lt" }
    %cl : i64 = arith.select ( %neg, %c0, %mn )
    %t : i32 = arith.trunc ( %cl )
    %f : f32 = arith.constant (  ) { ity = s:"f32", value = f:2.0 }
    memref.global_store_typed ( %Y, %t, %f ) { align = i:4, elem_type = s:"f32" }
"#;
        let insts = insts(&kernel(params, body));
        // a < b needs the VALU; the sign test reads the high word.
        assert_eq!(count(&insts, Opc::VCmp(0x51)), 1);
        assert_eq!(count(&insts, Opc::SCmpLtI32), 1);
        assert_eq!((count(&insts, Opc::SCselectB64), count(&insts, Opc::SCselectB32)), (2, 0));
    }

    #[test]
    fn finiteness_test_is_one_class_compare() {
        let params = "    %X : ptr<f32,global>\n    %Y : ptr<f32,global>\n";
        let body = r#"    %x : f32 = memref.global_load_typed ( %X, %tid ) { align = i:4, elem_type = s:"f32" }
    %c64 : i32 = arith.constant (  ) { ity = s:"i32", value = i:64 }
    %t2 : i32 = arith.add ( %tid, %c64 )
    %y : f32 = memref.global_load_typed ( %X, %t2 ) { align = i:4, elem_type = s:"f32" }
    %ninf : f32 = arith.constant (  ) { ity = s:"f32", value = f:-inf }
    %pinf : f32 = arith.constant (  ) { ity = s:"f32", value = f:inf }
    %zero : f32 = arith.constant (  ) { ity = s:"f32", value = f:0.0 }
    %gt : i1 = arith.fcmp ( %x, %ninf ) { pred = s:"ogt" }
    %lt : i1 = arith.fcmp ( %x, %pinf ) { pred = s:"olt" }
    %fin : i1 = arith.and ( %lt, %gt )
    %r : f32 = arith.select ( %fin, %x, %zero )
    %gty : i1 = arith.fcmp ( %y, %ninf ) { pred = s:"ogt" }
    %lty : i1 = arith.fcmp ( %y, %pinf ) { pred = s:"olt" }
    %finy : i1 = arith.and ( %gty, %lty )
    %r2 : f32 = arith.select ( %finy, %y, %zero )
    %r3 : f32 = arith.select ( %gty, %r2, %r )
    memref.global_store_typed ( %Y, %tid, %r3 ) { align = i:4, elem_type = s:"f32" }
"#;
        let insts = insts(&kernel(params, body));
        let class: Vec<&MInst> = insts.iter().filter(|i| i.op == Opc::VCmp(VCMP_CLASS_F32)).collect();
        assert_eq!(class.len(), 1);
        assert_eq!(class[0].uses[1], Opnd::Imm(0x1f8));
        // %gty has a second use, so y's test keeps its two compares.
        assert_eq!((count(&insts, Opc::VCmp(0x14)), count(&insts, Opc::VCmp(0x11))), (1, 1));
    }

    #[test]
    fn unordered_fcmp_predicates_select_vopc_codes() {
        // W15 PORT K2-moe: every LLVM unordered / ordered predicate maps to its gfx9 VOPC f32 compare.
        let params = "    %X : ptr<f32,global>\n    %Y : ptr<i32,global>\n";
        let preds = [("ord", 0x17u8), ("uno", 0x18), ("ult", 0x19), ("ueq", 0x1a), ("ule", 0x1b), ("ugt", 0x1c), ("uge", 0x1e)];
        for (pred, code) in preds {
            let body = [
                "    %x : f32 = memref.global_load_typed ( %X, %tid ) { align = i:4, elem_type = s:\"f32\" }".to_string(),
                "    %c64 : i32 = arith.constant (  ) { ity = s:\"i32\", value = i:64 }".to_string(),
                "    %t2 : i32 = arith.add ( %tid, %c64 )".to_string(),
                "    %y : f32 = memref.global_load_typed ( %X, %t2 ) { align = i:4, elem_type = s:\"f32\" }".to_string(),
                format!("    %m : i1 = arith.fcmp ( %x, %y ) {{ pred = s:\"{pred}\" }}"),
                "    %one : i32 = arith.constant (  ) { ity = s:\"i32\", value = i:1 }".to_string(),
                "    %zero : i32 = arith.constant (  ) { ity = s:\"i32\", value = i:0 }".to_string(),
                "    %r : i32 = arith.select ( %m, %one, %zero )".to_string(),
                "    memref.global_store_typed ( %Y, %tid, %r ) { align = i:4, elem_type = s:\"i32\" }".to_string(),
            ]
            .join("\n")
                + "\n";
            let insts = insts(&kernel(params, &body));
            assert_eq!(count(&insts, Opc::VCmp(code)), 1, "{pred}");
        }
    }

    #[test]
    fn wave_ballot_is_one_compare_into_an_sgpr_pair() {
        // W15 PORT K2-moe: ballot(select(x == y, 1, 0)) reads the compare's lane mask (no select, no second
        // compare), copies it to an SGPR pair, and its low half is stored.
        let params = "    %X : ptr<f32,global>\n    %Y : ptr<i32,global>\n";
        let body = [
            "    %x : f32 = memref.global_load_typed ( %X, %tid ) { align = i:4, elem_type = s:\"f32\" }",
            "    %c64 : i32 = arith.constant (  ) { ity = s:\"i32\", value = i:64 }",
            "    %t2 : i32 = arith.add ( %tid, %c64 )",
            "    %y : f32 = memref.global_load_typed ( %X, %t2 ) { align = i:4, elem_type = s:\"f32\" }",
            "    %m : i1 = arith.fcmp ( %x, %y ) { pred = s:\"oeq\" }",
            "    %one : i32 = arith.constant (  ) { ity = s:\"i32\", value = i:1 }",
            "    %zero : i32 = arith.constant (  ) { ity = s:\"i32\", value = i:0 }",
            "    %p : i32 = arith.select ( %m, %one, %zero )",
            "    %b : i64 = tile.wave_ballot ( %p )",
            "    %lo : i32 = arith.trunc ( %b )",
            "    memref.global_store_typed ( %Y, %tid, %lo ) { align = i:4, elem_type = s:\"i32\" }",
        ]
        .join("\n")
            + "\n";
        // wave32 (the default target): the mask's one half and a zero high half
        let w32 = insts(&kernel(params, &body));
        let ops: Vec<String> = w32.iter().map(|i| format!("{:?}", i.op)).collect();
        assert_eq!(count(&w32, Opc::VCmp(0x12)), 1, "one v_cmp_eq_f32: {ops:?}");
        assert_eq!(w32.iter().filter(|i| matches!(i.op, Opc::VCmp(_))).count(), 1, "no second compare: {ops:?}");
        // gfx950 (wave64): a 64-bit lane mask in an SGPR pair
        let c = super::super::compile_for(&kernel(params, &body), crate::target::Target::Gfx950).unwrap_or_else(|e| panic!("{e}"));
        let w64: Vec<MInst> = c.func.blocks.into_iter().flat_map(|b| b.insts).collect();
        let ops: Vec<String> = w64.iter().map(|i| format!("{:?}", i.op)).collect();
        assert_eq!(w64.iter().filter(|i| matches!(i.op, Opc::VCmp(_))).count(), 1, "gfx950: one compare: {ops:?}");
        assert!(count(&w64, Opc::SMovB64) + count(&w64, Opc::SAndB64) >= 1, "gfx950: the mask in an SGPR pair: {ops:?}");
    }
}

/// Element types beyond f16/f32 (census W02, W09, W17, W18, W19).
#[cfg(test)]
mod types_tests {
    use super::*;

    fn insts(text: &str) -> Vec<MInst> {
        let compiled = super::super::compile(text).unwrap_or_else(|e| panic!("{e}"));
        compiled.func.blocks.into_iter().flat_map(|b| b.insts).collect()
    }

    fn kernel(params: &str, body: &str) -> String {
        format!(
            "ckdsl.ir v1\nkernel @probe {{\n  attrs {{ max_workgroup_size = i:64 }}\n  params {{\n{params}  }}\n  \
             region @entry {{\n    %tid : i32 = gpu.thread_id (  ) {{ axis = s:\"x\" }}\n{body}    cf.return (  )\n  }}\n}}\n"
        )
    }

    fn count(insts: &[MInst], op: Opc) -> usize {
        insts.iter().filter(|i| i.op == op).count()
    }

    /// Mnemonic and sources of every operation, the halves of VOPD pairs
    /// included (`v_dual_lshlrev_b32` counts as `v_lshlrev_b32`).
    fn ops(insts: &[MInst]) -> Vec<(String, Vec<Opnd>)> {
        let mut out = Vec::new();
        for i in insts {
            if i.op == Opc::VDual {
                let (x, y) = i.uses.split_at(i.mods as usize);
                for (code, srcs) in [(i.imm & 0xff, x), (i.imm >> 8 & 0xff, y)] {
                    out.push((vopd_name(code as u8).replace("v_dual_", "v_"), srcs.to_vec()));
                }
            } else {
                out.push((i.op.name(), i.uses.to_vec()));
            }
        }
        out
    }

    #[test]
    fn bf16_rounding_matches_llvm_fptrunc() {
        // Ties go to even, carries reach the exponent, NaNs keep sign and payload.
        let cases: [(u32, u16); 12] = [
            (0x3f80_0000, 0x3f80),
            (0x3f80_8000, 0x3f80),
            (0x3f81_8000, 0x3f82),
            (0x3f80_8001, 0x3f81),
            (0x3f80_7fff, 0x3f80),
            (0x7f7f_ffff, 0x7f80),
            (0xff7f_8000, 0xff80),
            (0x7f80_0000, 0x7f80),
            (0x7f80_0001, 0x7fc0),
            (0xffa0_ffff, 0xffe0),
            (0x8000_8000, 0x8000),
            (0x0000_c000, 0x0001),
        ];
        for (bits, want) in cases {
            assert_eq!(f32_to_bf16_bits(f32::from_bits(bits)), want, "{bits:#x}");
        }
    }

    #[test]
    fn bf16_values_live_in_half_registers() {
        let params = "    %X : ptr<f32,global>\n    %B : ptr<bf16,global>\n    %Y : ptr<bf16,global>\n    %Z : ptr<f32,global>\n";
        let body = r#"    %x : f32 = memref.global_load_typed ( %X, %tid ) { align = i:4, elem_type = s:"f32" }
    %b1 : bf16 = arith.cast_f32_to ( %x ) { target = s:"bf16" }
    memref.global_store_typed ( %Y, %tid, %b1 ) { align = i:2, elem_type = s:"bf16" }
    %b : bf16 = memref.global_load_typed ( %B, %tid ) { align = i:2, elem_type = s:"bf16" }
    %f : f32 = arith.cast_to_f32 ( %b )
    memref.global_store_typed ( %Z, %tid, %f ) { align = i:4, elem_type = s:"f32" }
    %c8 : i32 = arith.constant (  ) { ity = s:"i32", value = i:8 }
    %row : i32 = arith.mul ( %tid, %c8 )
    %v : vec<bf16x8> = memref.global_load_vN ( %B, %row ) { align = i:16, elem_type = s:"bf16", vec = i:8 }
    %e3 : bf16 = vector.extract ( %v ) { index = i:3 }
    %f3 : f32 = arith.cast_to_f32 ( %e3 )
    memref.global_store_typed ( %Z, %row, %f3 ) { align = i:4, elem_type = s:"f32" }
"#;
        let insts = insts(&kernel(params, body));
        // The rounded bf16 is the high half: stored with the d16_hi form.
        assert_eq!(count(&insts, Opc::GStoreD16HiB16), 1);
        assert_eq!(count(&insts, Opc::VCmp(0x18)), 1);
        assert_eq!(count(&insts, Opc::VBfeU32), 1);
        assert!(insts.iter().any(|i| i.op == Opc::VAdd3U32 && i.uses[2] == Opnd::Imm(0x7fff)));
        // A loaded bf16 widens by a shift; an odd element by masking its dword.
        let ops = ops(&insts);
        assert!(ops.iter().any(|(n, u)| n == "v_lshlrev_b32" && u[0] == Opnd::Imm(16)));
        assert!(ops.iter().any(|(n, u)| n == "v_and_b32" && u.contains(&Opnd::Imm(0xffff_0000))));
        assert_eq!(count(&insts, Opc::VCvtF32F16) + count(&insts, Opc::VCvtF16F32), 0);
    }

    #[test]
    fn bf16_vectors_feed_wmma_and_buffer_ops() {
        let params = "    %X : ptr<bf16,global>\n    %Y : ptr<f32,global>\n    %W : ptr<bf16,global>\n    %n : i32\n";
        let body = r#"    %c16 : i32 = arith.constant (  ) { ity = s:"i32", value = i:16 }
    %c0 : i32 = arith.constant (  ) { ity = s:"i32", value = i:0 }
    %row : i32 = arith.mul ( %tid, %c16 )
    %a : vec<bf16x16> = memref.global_load_vN ( %X, %row ) { align = i:32, elem_type = s:"bf16", vec = i:16 }
    %z : vec<bf16x16> = arith.constant_vec (  ) { elem = s:"bf16", fill = f:0.0, vec = i:16 }
    %cz : vec<f32x8> = arith.constant_vec (  ) { elem = s:"f32", fill = f:0.0, vec = i:8 }
    %acc : vec<f32x8> = tile.mma ( %a, %a, %cz ) { op_id = s:"wmma_f32_16x16x16_bf16" }
    %acc2 : vec<f32x8> = tile.mma ( %a, %z, %acc ) { op_id = s:"wmma_f32_16x16x16_bf16" }
    %c8 : i32 = arith.constant (  ) { ity = s:"i32", value = i:8 }
    %r8 : i32 = arith.mul ( %tid, %c8 )
    memref.global_store_vN ( %Y, %r8, %acc2 ) { align = i:32, elem_type = s:"f32", vec = i:8 }
    %t : vec<bf16x8> = vector.trunc_f32_to ( %acc2 ) { target = s:"bf16" }
    memref.global_store_vN ( %W, %r8, %t ) { align = i:16, elem_type = s:"bf16", vec = i:8 }
    %rs : vec<i32x4> = tile.buffer_rsrc ( %W, %n )
    %c2 : i32 = arith.constant (  ) { ity = s:"i32", value = i:2 }
    %bo : i32 = arith.mul ( %tid, %c2 )
    %bl : bf16 = tile.buffer_load_bf16 ( %rs, %bo, %c0 )
    %blf : f32 = arith.cast_to_f32 ( %bl )
    %two : f32 = arith.constant (  ) { ity = s:"f32", value = f:2.0 }
    %dbl : f32 = arith.fmul ( %blf, %two )
    %h : bf16 = arith.trunc_f32_to_bf16 ( %dbl )
    tile.buffer_store_bf16 ( %rs, %bo, %c0, %h )
    %bv : vec<bf16x8> = tile.buffer_load_vN_bf16 ( %rs, %bo, %c0 ) { dwords = i:4 }
    tile.buffer_store_vN_bf16 ( %rs, %bo, %c0, %bv ) { dwords = i:4 }
"#;
        let insts = insts(&kernel(params, body));
        let wmma = count(&insts, Opc::VWmmaF32Bf16) + count(&insts, Opc::VWmmaF32Bf16Early);
        assert_eq!((wmma, count(&insts, Opc::VWmmaF32F16) + count(&insts, Opc::VWmmaF32F16Early)), (2, 0));
        // Eight roundings packed in pairs; then one more for the buffer value.
        assert_eq!(count(&insts, Opc::VCmp(0x18)), 9);
        assert_eq!(count(&insts, Opc::BufLoadU16), 1);
        assert_eq!(count(&insts, Opc::BufStoreD16HiB16), 1);
        assert_eq!((count(&insts, Opc::BufLoadB128), count(&insts, Opc::BufStoreB128)), (1, 1));
    }

    #[test]
    fn half_round_trip_through_f32_is_a_move() {
        // LLVM folds fptrunc(fpext(x)) to x; converting would quiet a
        // signaling NaN that a transpose must copy bit for bit.
        let params = "    %B : ptr<bf16,global>\n    %Y : ptr<bf16,global>\n    %H : ptr<f16,global>\n    %G : ptr<f16,global>\n";
        let body = r#"    %b : bf16 = memref.global_load_typed ( %B, %tid ) { align = i:2, elem_type = s:"bf16" }
    %f : f32 = arith.cast_to_f32 ( %b )
    %r : bf16 = arith.cast_f32_to ( %f ) { target = s:"bf16" }
    memref.global_store_typed ( %Y, %tid, %r ) { align = i:2, elem_type = s:"bf16" }
    %t : bf16 = arith.trunc_f32_to_bf16 ( %f )
    memref.global_store_typed ( %Y, %tid, %t ) { align = i:2, elem_type = s:"bf16" }
    %h : f16 = memref.global_load_typed ( %H, %tid ) { align = i:2, elem_type = s:"f16" }
    %hf : f32 = arith.cast_to_f32 ( %h )
    %hr : f16 = arith.cast_f32_to ( %hf ) { target = s:"f16" }
    memref.global_store_typed ( %G, %tid, %hr ) { align = i:2, elem_type = s:"f16" }
"#;
        let insts = insts(&kernel(params, body));
        let converts = count(&insts, Opc::VCmp(0x18)) + count(&insts, Opc::VCvtF32F16) + count(&insts, Opc::VCvtF16F32);
        assert_eq!(converts, 0);
        assert_eq!((count(&insts, Opc::GLoadU16), count(&insts, Opc::GStoreB16)), (2, 3));
    }

    #[test]
    fn i16_views_of_two_halves_pack_with_one_permute() {
        // or(zext(bitcast a), shl(zext(bitcast b), 16)) packs two 16-bit
        // values: one v_perm_b32, as LLVM selects it.
        let params = "    %X : ptr<f32,global>\n    %Y : ptr<i32,global>\n";
        let body = r#"    %c2 : i32 = arith.constant (  ) { ity = s:"i32", value = i:2 }
    %c1 : i32 = arith.constant (  ) { ity = s:"i32", value = i:1 }
    %c16 : i32 = arith.constant (  ) { ity = s:"i32", value = i:16 }
    %i0 : i32 = arith.mul ( %tid, %c2 )
    %i1 : i32 = arith.add ( %i0, %c1 )
    %x0 : f32 = memref.global_load_typed ( %X, %i0 ) { align = i:4, elem_type = s:"f32" }
    %x1 : f32 = memref.global_load_typed ( %X, %i1 ) { align = i:4, elem_type = s:"f32" }
    %b0 : bf16 = arith.cast_f32_to ( %x0 ) { target = s:"bf16" }
    %b1 : bf16 = arith.cast_f32_to ( %x1 ) { target = s:"bf16" }
    %h0 : i16 = arith.bitcast ( %b0 ) { target = s:"i16" }
    %h1 : i16 = arith.bitcast ( %b1 ) { target = s:"i16" }
    %z0 : i32 = arith.zext ( %h0 )
    %z1 : i32 = arith.zext ( %h1 )
    %s1 : i32 = arith.shl ( %z1, %c16 )
    %p : i32 = arith.or ( %z0, %s1 )
    memref.global_store_typed ( %Y, %tid, %p ) { align = i:4, elem_type = s:"i32" }
"#;
        let insts = insts(&kernel(params, body));
        let perms: Vec<&MInst> = insts.iter().filter(|i| i.op == Opc::VPermB32).collect();
        assert_eq!(perms.len(), 1);
        // Both rounded bf16 values are high halves: bytes 2-3 of each source.
        assert_eq!(perms[0].uses[2], Opnd::Imm(0x0706_0302));
        // (The v_or_b32 left are the NaN quieting of the two roundings.)
        assert_eq!(count(&insts, Opc::VLshlOrB32) + count(&insts, Opc::VLshrrevB32), 0);
        assert_eq!(count(&insts, Opc::VOrB32), 2);
    }

    /// A divergent i32 `or` with a constant operand, whose definition has no
    /// operands, is no half pack (once an index out of bounds).
    #[test]
    fn or_with_a_constant_is_no_half_pack() {
        let params = "    %Y : ptr<i32,global>\n";
        let body = r#"    %c16 : i32 = arith.constant (  ) { ity = s:"i32", value = i:128 }
    %o : i32 = arith.or ( %tid, %c16 )
    memref.global_store_typed ( %Y, %tid, %o ) { align = i:4, elem_type = s:"i32" }
"#;
        let code = insts(&kernel(params, body));
        assert_eq!(count(&code, Opc::VPermB32), 0);
    }

    #[test]
    fn i16_widens_and_narrows() {
        let params = "    %H : ptr<i16,global>\n    %Y : ptr<i32,global>\n    %Z : ptr<i16,global>\n    %F : ptr<f16,global>\n";
        let body = r#"    %h : i16 = memref.global_load_typed ( %H, %tid ) { align = i:2, elem_type = s:"i16" }
    %hz : i32 = arith.zext ( %h )
    %hs : i32 = arith.sext ( %h )
    %c3 : i32 = arith.constant (  ) { ity = s:"i32", value = i:3 }
    %c5 : i32 = arith.constant (  ) { ity = s:"i32", value = i:5 }
    %i1 : i32 = arith.mul ( %tid, %c3 )
    %i2 : i32 = arith.add ( %i1, %c5 )
    memref.global_store_typed ( %Y, %i1, %hz ) { align = i:4, elem_type = s:"i32" }
    memref.global_store_typed ( %Y, %i2, %hs ) { align = i:4, elem_type = s:"i32" }
    %big : i32 = arith.constant (  ) { ity = s:"i32", value = i:70000 }
    %sum : i32 = arith.add ( %hs, %big )
    %t : i16 = arith.trunc ( %sum )
    memref.global_store_typed ( %Z, %tid, %t ) { align = i:2, elem_type = s:"i16" }
    %f : f16 = arith.bitcast ( %h ) { target = s:"f16" }
    memref.global_store_typed ( %F, %tid, %f ) { align = i:2, elem_type = s:"f16" }
    %c7 : i32 = arith.constant (  ) { ity = s:"i32", value = i:7 }
    %c9 : i32 = arith.constant (  ) { ity = s:"i32", value = i:9 }
    %i7 : i32 = arith.add ( %i1, %c7 )
    %i9 : i32 = arith.add ( %i1, %c9 )
    %tc : i16 = arith.trunc ( %big )
    %tcz : i32 = arith.zext ( %tc )
    memref.global_store_typed ( %Y, %i7, %tcz ) { align = i:4, elem_type = s:"i32" }
    %ones : i32 = arith.constant (  ) { ity = s:"i32", value = i:131071 }
    %to : i16 = arith.trunc ( %ones )
    %toz : i32 = arith.zext ( %to )
    memref.global_store_typed ( %Y, %i9, %toz ) { align = i:4, elem_type = s:"i32" }
"#;
        let insts = insts(&kernel(params, body));
        let ops = ops(&insts);
        assert!(ops.iter().any(|(n, u)| n == "v_and_b32" && u.contains(&Opnd::Imm(0xffff))));
        assert!(ops.iter().any(|(n, u)| n == "v_bfe_i32" && u[1..] == [Opnd::Imm(0), Opnd::Imm(16)]));
        assert_eq!((count(&insts, Opc::GLoadU16), count(&insts, Opc::GStoreB16)), (1, 2));
        // Folded 16-bit constants wrap: zext(trunc(70000)) == 4464 and
        // zext(trunc(0x1ffff)) == 0xffff.
        let imms: Vec<Opnd> = insts.iter().flat_map(|i| i.uses.to_vec()).collect();
        assert!(imms.contains(&Opnd::Imm(4464)) && imms.contains(&Opnd::Imm(0xffff)));
        assert!(!imms.contains(&Opnd::Imm(131071)));
    }

    #[test]
    fn i8_bytes_extract_widen_pack_and_store() {
        let params = "    %S : ptr<i8,global>\n    %Y : ptr<i32,global>\n    %Q : ptr<i8,global>\n    %X : ptr<f32,global>\n";
        let body = r#"    %c16 : i32 = arith.constant (  ) { ity = s:"i32", value = i:16 }
    %c4 : i32 = arith.constant (  ) { ity = s:"i32", value = i:4 }
    %row : i32 = arith.mul ( %tid, %c16 )
    %v : vec<i8x16> = memref.global_load_vN ( %S, %row ) { align = i:16, elem_type = s:"i8", vec = i:16 }
    %e5 : i8 = vector.extract ( %v ) { index = i:5 }
    %e10 : i8 = vector.extract ( %v ) { index = i:10 }
    %e15 : i8 = vector.extract ( %v ) { index = i:15 }
    %s5 : i32 = arith.sext ( %e5 )
    %z15 : i32 = arith.zext ( %e15 )
    %sum : i32 = arith.add ( %s5, %z15 )
    memref.global_store_typed ( %Y, %tid, %sum ) { align = i:4, elem_type = s:"i32" }
    memref.global_store_typed ( %Q, %tid, %e10 ) { align = i:1, elem_type = s:"i8" }
    %b : i8 = memref.global_load_typed ( %S, %tid ) { align = i:1, elem_type = s:"i8" }
    %r4 : i32 = arith.mul ( %tid, %c4 )
    %x : f32 = memref.global_load_typed ( %X, %tid ) { align = i:4, elem_type = s:"f32" }
    %q : i8 = arith.cvt_f32_to_i8_sat ( %x )
    %p : vec<i8x4> = vector.pack ( %b, %e5, %e10, %q ) { elem = s:"i8", vec = i:4 }
    memref.global_store_vN ( %Q, %r4, %p ) { align = i:4, elem_type = s:"i8", vec = i:4 }
"#;
        let insts = insts(&kernel(params, body));
        // Byte 5 is byte 1 of dword 1: one signed field extract; byte 15 is
        // the top byte: one shift. Byte 10 (2 of its dword) stores d16_hi.
        assert!(insts.iter().any(|i| i.op == Opc::VBfeI32 && i.uses[1..] == [Opnd::Imm(8), Opnd::Imm(8)]));
        assert!(ops(&insts).iter().any(|(n, u)| n == "v_lshrrev_b32" && u[0] == Opnd::Imm(24)));
        assert_eq!((count(&insts, Opc::GStoreD16HiB8), count(&insts, Opc::GLoadU8)), (1, 1));
        // f32 -> i8 saturates as LLVM selects it: rndne, cvt, med3.
        assert_eq!((count(&insts, Opc::VRndneF32), count(&insts, Opc::VCvtI32F32), count(&insts, Opc::VMed3I32)), (1, 1, 1));
        // Four bytes from three registers: two pair permutes and their merge.
        assert_eq!(count(&insts, Opc::VPermB32), 3);
    }

    #[test]
    fn integer_wmma_marks_both_operands_signed() {
        let params = "    %A : ptr<i32,global>\n    %C : ptr<i32,global>\n";
        let body = r#"    %c4 : i32 = arith.constant (  ) { ity = s:"i32", value = i:4 }
    %c8 : i32 = arith.constant (  ) { ity = s:"i32", value = i:8 }
    %r4 : i32 = arith.mul ( %tid, %c4 )
    %r8 : i32 = arith.mul ( %tid, %c8 )
    %a : vec<i32x4> = memref.global_load_vN ( %A, %r4 ) { align = i:16, elem_type = s:"i32", vec = i:4 }
    %z : vec<i32x8> = arith.constant_vec (  ) { elem = s:"i32", fill = f:0.0, vec = i:8 }
    %d : vec<i32x8> = tile.mma ( %a, %a, %z ) { op_id = s:"wmma_i32_16x16x16_iu8" }
    memref.global_store_vN ( %C, %r8, %d ) { align = i:32, elem_type = s:"i32", vec = i:8 }
"#;
        let compiled = super::super::compile(&kernel(params, body)).unwrap_or_else(|e| panic!("{e}"));
        let listing = compiled.listing();
        let line = listing.lines().find(|l| l.contains("v_wmma_i32_16x16x16_iu8")).expect("one integer WMMA");
        let words: Vec<u32> = line.rsplit(": ").next().unwrap().split_whitespace().map(|w| u32::from_str_radix(w, 16).unwrap()).collect();
        // VOP3P opcode 0x44, op_sel_hi all set, neg_lo:[1,1,0] (signed A and B).
        assert_eq!((words[0] >> 16 & 0xff, words[0] >> 14 & 1), (0x44, 1));
        assert_eq!(words[1] >> 27, 0b01111);
    }

    #[test]
    fn byte_and_bool_memory_round_trips() {
        // fp8/bf8 are byte storage; an i1 in memory is a byte whose low bit
        // is the value; the empty asm barrier keeps an i64 whole.
        let params = "    %P : ptr<i1,global>\n    %F : ptr<fp8e4m3,global>\n    %G : ptr<bf8e5m2,global>\n    %W : ptr<i64,global>\n";
        let body = r#"    %b : i1 = memref.global_load_typed ( %P, %tid ) { align = i:1, elem_type = s:"i1" }
    %z : i32 = arith.zext ( %b )
    %a : i32 = tile.inline_asm ( %z ) { constraints = s:"=v,0", convergent = b:false, sideeffect = b:false, template = s:"" }
    %t : i1 = arith.trunc ( %a )
    memref.global_store_typed ( %P, %tid, %t ) { align = i:1, elem_type = s:"i1" }
    %f : fp8e4m3 = memref.global_load_typed ( %F, %tid ) { align = i:1, elem_type = s:"fp8e4m3" }
    %fi : i8 = arith.bitcast ( %f ) { target = s:"i8" }
    %fz : i32 = arith.zext ( %fi )
    %ft : i8 = arith.trunc ( %fz )
    %g : bf8e5m2 = arith.bitcast ( %ft ) { target = s:"bf8e5m2" }
    memref.global_store_typed ( %G, %tid, %g ) { align = i:1, elem_type = s:"bf8e5m2" }
    %w : i64 = memref.global_load_typed ( %W, %tid ) { align = i:8, elem_type = s:"i64" }
    %wa : i64 = tile.inline_asm ( %w ) { constraints = s:"=v,0", convergent = b:false, sideeffect = b:false, template = s:"" }
    memref.global_store_typed ( %W, %tid, %wa ) { align = i:8, elem_type = s:"i64" }
"#;
        let insts = insts(&kernel(params, body));
        assert_eq!((count(&insts, Opc::GLoadU8), count(&insts, Opc::GStoreB8)), (2, 2));
        assert_eq!(count(&insts, Opc::VCmp(0x4d)), 2);
        assert_eq!((count(&insts, Opc::GLoadB64), count(&insts, Opc::GStoreB64)), (1, 1));
    }

    #[test]
    fn f64_values_are_register_pairs() {
        let params = "    %X : ptr<f64,global>\n    %Y : ptr<f64,global>\n";
        let body = r#"    %c2 : i32 = arith.constant (  ) { ity = s:"i32", value = i:2 }
    %row : i32 = arith.mul ( %tid, %c2 )
    %v : vec<f64x2> = memref.global_load_vN ( %X, %row ) { align = i:16, elem_type = s:"f64", vec = i:2 }
    %a : f64 = vector.extract ( %v ) { index = i:0 }
    %b : f64 = vector.extract ( %v ) { index = i:1 }
    %k : f64 = arith.constant (  ) { ity = s:"f64", value = f:1.5 }
    %s : f64 = arith.fadd ( %a, %k )
    %d : f64 = arith.fsub ( %s, %b )
    %p : f64 = arith.fmul ( %d, %d )
    %m : f64 = arith.fmax ( %p, %a )
    %w : vec<i32x2> = arith.bitcast ( %m ) { target = s:"vec<i32x2>" }
    %hi : i32 = vector.extract ( %w ) { index = i:1 }
    %back : f64 = arith.bitcast ( %w ) { target = s:"f64" }
    memref.global_store_typed ( %Y, %tid, %back ) { align = i:8, elem_type = s:"f64" }
    %lds : smem<f64, [64]> = tile.smem_alloc (  )
    tile.smem_store ( %lds, %tid, %m ) { elem_type = s:"f64", rank = i:1 }
    tile.sync (  ) { fence = s:"compiler" }
    %l : vec<f64x1> = tile.smem_load_vN ( %lds, %tid ) { elem_type = s:"f64", rank = i:1, vec = i:1 }
    %le : f64 = vector.extract ( %l ) { index = i:0 }
    %q : vec<f64x2> = vector.pack ( %le, %a ) { elem = s:"f64", vec = i:2 }
    memref.global_store_vN ( %Y, %row, %q ) { align = i:16, elem_type = s:"f64", vec = i:2 }
    %hf : f32 = arith.bitcast ( %hi ) { target = s:"f32" }
"#;
        let insts = insts(&kernel(params, body));
        // fsub is an add of the negated second source.
        let adds: Vec<&MInst> = insts.iter().filter(|i| i.op == Opc::VAddF64).collect();
        assert_eq!(adds.len(), 2);
        assert!(adds.iter().any(|i| i.mods == M_NEG1));
        // %p is f64 arithmetic (quiet); the loaded %a is quieted for maxnum.
        let maxes: Vec<&MInst> = insts.iter().filter(|i| i.op == Opc::VMaxF64).collect();
        assert_eq!((maxes.len(), maxes.iter().filter(|i| i.uses[0] == i.uses[1]).count()), (2, 1));
        assert_eq!((count(&insts, Opc::VMulF64), count(&insts, Opc::DsStoreB64), count(&insts, Opc::DsLoadB64)), (1, 1, 1));
        assert_eq!((count(&insts, Opc::GStoreB64), count(&insts, Opc::GStoreB128)), (1, 1));
    }

    #[test]
    fn f64_division_minnum_and_sign() {
        // A divisor with an exact reciprocal folds as LLVM folds it; 3.0 takes
        // the full sequence.
        let params = "    %X : ptr<f64,global>\n    %Y : ptr<f64,global>\n";
        let body = r#"    %x : f64 = memref.global_load_typed ( %X, %tid ) { align = i:8, elem_type = s:"f64" }
    %c1 : i32 = arith.constant (  ) { ity = s:"i32", value = i:1 }
    %c8 : i32 = arith.constant (  ) { ity = s:"i32", value = i:8 }
    %i0 : i32 = arith.mul ( %tid, %c8 )
    %i1 : i32 = arith.add ( %i0, %c1 )
    %i2 : i32 = arith.add ( %i1, %c1 )
    %i3 : i32 = arith.add ( %i2, %c1 )
    %i4 : i32 = arith.add ( %i3, %c1 )
    %km : f64 = arith.constant (  ) { ity = s:"f64", value = f:-2048.0 }
    %kq : f64 = arith.constant (  ) { ity = s:"f64", value = f:0.25 }
    %kh : f64 = arith.constant (  ) { ity = s:"f64", value = f:0.5 }
    %k1 : f64 = arith.constant (  ) { ity = s:"f64", value = f:1.0 }
    %k3 : f64 = arith.constant (  ) { ity = s:"f64", value = f:3.0 }
    %d0 : f64 = arith.fdiv ( %x, %km )
    %d1 : f64 = arith.fdiv ( %x, %kq )
    %d2 : f64 = arith.fdiv ( %x, %kh )
    %d3 : f64 = arith.fdiv ( %x, %k1 )
    %d4 : f64 = arith.fdiv ( %x, %k3 )
    %a : f64 = arith.fabs ( %d4 )
    %n : f64 = arith.fneg ( %x )
    %m : f64 = arith.fmin ( %a, %n )
    memref.global_store_typed ( %Y, %i0, %d0 ) { align = i:8, elem_type = s:"f64" }
    memref.global_store_typed ( %Y, %i1, %d1 ) { align = i:8, elem_type = s:"f64" }
    memref.global_store_typed ( %Y, %i2, %d2 ) { align = i:8, elem_type = s:"f64" }
    memref.global_store_typed ( %Y, %i3, %d3 ) { align = i:8, elem_type = s:"f64" }
    memref.global_store_typed ( %Y, %i4, %m ) { align = i:8, elem_type = s:"f64" }
"#;
        let insts = insts(&kernel(params, body));
        // x / -2048 is v_ldexp_f64 -x, -11.
        let ldexp: Vec<&MInst> = insts.iter().filter(|i| i.op == Opc::VLdexpF64).collect();
        assert_eq!(ldexp.len(), 1);
        assert_eq!((ldexp[0].mods, ldexp[0].uses[1]), (M_NEG0, Opnd::Imm(-11i32 as u32)));
        // x / 0.25 is x * 4, x / 0.5 is x + x, x / 1 is x; the sequence has one multiply.
        assert_eq!(count(&insts, Opc::VMulF64), 2);
        let adds: Vec<&MInst> = insts.iter().filter(|i| i.op == Opc::VAddF64).collect();
        assert!(adds.len() == 1 && adds[0].uses[0] == adds[0].uses[1]);
        assert_eq!((count(&insts, Opc::VDivScaleF64), count(&insts, Opc::VRcpF64), count(&insts, Opc::VFmaF64)), (2, 1, 5));
        assert_eq!((count(&insts, Opc::VDivFmasF64), count(&insts, Opc::VDivFixupF64)), (1, 1));
        // fabs of a quotient is still quiet; the negated load is quieted for minnum.
        assert_eq!((count(&insts, Opc::VMinF64), count(&insts, Opc::VMaxF64)), (1, 1));
        let ops = ops(&insts);
        let named = |name: &str| ops.iter().filter(|(n, _)| n == name).count();
        assert_eq!((named("v_and_b32"), named("v_xor_b32")), (1, 1));
    }

    #[test]
    fn f64_constants_are_inline_constants_or_literals() {
        // A constant with a zero low dword is read as its high dword: ±0.5 to
        // ±4 inline, any other one literal, as COMGR selects them; a second
        // literal and a nonzero low dword take registers. A v_ldexp_f64
        // exponent beyond the inline integers is a literal.
        let params = "    %X : ptr<f64,global>\n    %Y : ptr<f64,global>\n";
        let body = r#"    %x : f64 = memref.global_load_typed ( %X, %tid ) { align = i:8, elem_type = s:"f64" }
    %c1 : i32 = arith.constant (  ) { ity = s:"i32", value = i:1 }
    %c8 : i32 = arith.constant (  ) { ity = s:"i32", value = i:8 }
    %i0 : i32 = arith.mul ( %tid, %c8 )
    %i1 : i32 = arith.add ( %i0, %c1 )
    %i2 : i32 = arith.add ( %i1, %c1 )
    %i3 : i32 = arith.add ( %i2, %c1 )
    %i4 : i32 = arith.add ( %i3, %c1 )
    %i5 : i32 = arith.add ( %i4, %c1 )
    %inf : f64 = arith.constant (  ) { ity = s:"f64", value = f:inf }
    %one : f64 = arith.constant (  ) { ity = s:"f64", value = f:1.0 }
    %k3 : f64 = arith.constant (  ) { ity = s:"f64", value = f:3.0 }
    %tiny : f64 = arith.constant (  ) { ity = s:"f64", value = f:2.2250738585072014e-308 }
    %pi : f64 = arith.constant (  ) { ity = s:"f64", value = f:3.141592653589793 }
    %m : f64 = arith.fmin ( %inf, %x )
    %p : f64 = arith.fmul ( %one, %x )
    %q : f64 = arith.fdiv ( %x, %k3 )
    %e : f64 = arith.fdiv ( %x, %tiny )
    %f : f64 = arith.fma ( %k3, %x, %inf )
    %g : f64 = arith.fadd ( %x, %pi )
    memref.global_store_typed ( %Y, %i0, %m ) { align = i:8, elem_type = s:"f64" }
    memref.global_store_typed ( %Y, %i1, %p ) { align = i:8, elem_type = s:"f64" }
    memref.global_store_typed ( %Y, %i2, %q ) { align = i:8, elem_type = s:"f64" }
    memref.global_store_typed ( %Y, %i3, %e ) { align = i:8, elem_type = s:"f64" }
    memref.global_store_typed ( %Y, %i4, %f ) { align = i:8, elem_type = s:"f64" }
    memref.global_store_typed ( %Y, %i5, %g ) { align = i:8, elem_type = s:"f64" }
"#;
        let insts = insts(&kernel(params, body));
        let with = |op: Opc, k: u32| insts.iter().filter(|i| i.op == op && i.uses.contains(&Opnd::Imm(k))).count();
        assert_eq!(with(Opc::VMinF64, 0x7ff0_0000), 1);
        assert_eq!(with(Opc::VMulF64, 0x3ff0_0000), 1);
        assert_eq!((with(Opc::VDivScaleF64, 0x4008_0000), with(Opc::VDivFixupF64, 0x4008_0000)), (2, 1));
        // The Newton steps' 1.0 is inline in each: nothing builds it.
        assert_eq!(with(Opc::VFmaF64, 0x3ff0_0000), 2);
        let f64_ops = [Opc::VMinF64, Opc::VMulF64, Opc::VDivScaleF64, Opc::VDivFixupF64, Opc::VFmaF64];
        assert!(!insts.iter().any(|i| !f64_ops.contains(&i.op) && i.uses.contains(&Opnd::Imm(0x3ff0_0000))));
        let ldexp: Vec<&MInst> = insts.iter().filter(|i| i.op == Opc::VLdexpF64).collect();
        assert_eq!((ldexp.len(), ldexp[0].uses[1]), (1, Opnd::Imm(1022)));
        // fma(3, x, inf): one literal, the other value in a register pair.
        let fma = insts.iter().find(|i| i.op == Opc::VFmaF64 && i.uses.contains(&Opnd::Imm(0x4008_0000))).expect("fma");
        assert!(!fma.uses.contains(&Opnd::Imm(0x7ff0_0000)) && fma.uses.iter().all(|o| o.dwords() == 2 || matches!(o, Opnd::Imm(_))));
        let add = insts.iter().find(|i| i.op == Opc::VAddF64).expect("x + pi");
        assert!(!add.uses.iter().any(|o| matches!(o, Opnd::Imm(_))));
    }

    #[test]
    fn fdot2_of_bf16_pairs() {
        let params = "    %A : ptr<bf16,global>\n    %D : ptr<f32,global>\n";
        let body = r#"    %c2 : i32 = arith.constant (  ) { ity = s:"i32", value = i:2 }
    %i : i32 = arith.mul ( %tid, %c2 )
    %v : vec<bf16x2> = memref.global_load_vN ( %A, %i ) { align = i:4, elem_type = s:"bf16", vec = i:2 }
    %c : f32 = memref.global_load_typed ( %D, %tid ) { align = i:4, elem_type = s:"f32" }
    %d : f32 = arith.fdot2 ( %v, %v, %c )
    memref.global_store_typed ( %D, %tid, %d ) { align = i:4, elem_type = s:"f32" }
"#;
        let compiled = super::super::compile(&kernel(params, body)).unwrap_or_else(|e| panic!("{e}"));
        let listing = compiled.listing();
        let line = listing.lines().find(|l| l.contains("v_dot2_f32_bf16")).expect("one bf16 dot2");
        let words: Vec<u32> = line.rsplit(": ").next().unwrap().split_whitespace().map(|w| u32::from_str_radix(w, 16).unwrap()).collect();
        // VOP3P opcode 0x1a, op_sel_hi all set and no negation, as v_dot2_f32_f16.
        assert_eq!((words[0] >> 16 & 0xff, words[0] >> 14 & 1, words[1] >> 27), (0x1a, 1, 0b11));
    }

    #[test]
    fn permlane64_is_its_source_in_wave32() {
        let params = "    %S : ptr<i32,global>\n    %D : ptr<i32,global>\n";
        let load = "    %x : i32 = memref.global_load_typed ( %S, %tid ) { align = i:4, elem_type = s:\"i32\" }\n";
        let swap = "    %p : i32 = tile.permlane64 ( %x )\n    memref.global_store_typed ( %D, %tid, %p ) { align = i:4, elem_type = s:\"i32\" }\n";
        let copy = "    memref.global_store_typed ( %D, %tid, %x ) { align = i:4, elem_type = s:\"i32\" }\n";
        let listing = |body: String| super::super::compile(&kernel(params, &body)).unwrap_or_else(|e| panic!("{e}")).listing();
        assert_eq!(listing(format!("{load}{swap}")), listing(format!("{load}{copy}")));
    }

    #[test]
    fn widened_bf16_is_quieted_before_fmax() {
        // `fpext bfloat` is a shift, which keeps a signaling NaN signaling, so
        // v_max_f32 needs the operand quieted as for any loaded value.
        let params = "    %B : ptr<bf16,global>\n    %Z : ptr<f32,global>\n";
        let body = r#"    %b : bf16 = memref.global_load_typed ( %B, %tid ) { align = i:2, elem_type = s:"bf16" }
    %f : f32 = arith.cast_to_f32 ( %b )
    %one : f32 = arith.constant (  ) { ity = s:"f32", value = f:1.0 }
    %m : f32 = arith.fmax ( %f, %one )
    memref.global_store_typed ( %Z, %tid, %m ) { align = i:4, elem_type = s:"f32" }
"#;
        let insts = insts(&kernel(params, body));
        let quiets = ops(&insts).iter().filter(|(n, u)| n == "v_max_f32" && u[0] == u[1]).count();
        assert_eq!(quiets, 1);
    }
}

/// Memory, conversion and control-flow ops (census W05, W06, W07, W11, W13, W14, W16).
#[cfg(test)]
mod convmem_tests {
    use super::*;

    fn compiled(text: &str) -> Result<Vec<MInst>, CompileError> {
        let compiled = super::super::compile(text)?;
        Ok(compiled.func.blocks.into_iter().flat_map(|b| b.insts).collect())
    }

    fn insts(text: &str) -> Vec<MInst> {
        compiled(text).unwrap_or_else(|e| panic!("{e}"))
    }

    fn kernel(params: &str, body: &str) -> String {
        format!(
            "ckdsl.ir v1\nkernel @probe {{\n  attrs {{ max_workgroup_size = i:64 }}\n  params {{\n{params}  }}\n  \
             region @entry {{\n    %tid : i32 = gpu.thread_id (  ) {{ axis = s:\"x\" }}\n{body}    cf.return (  )\n  }}\n}}\n"
        )
    }

    fn all(insts: &[MInst], op: Opc) -> Vec<&MInst> {
        insts.iter().filter(|i| i.op == op).collect()
    }

    fn count(insts: &[MInst], op: Opc) -> usize {
        all(insts, op).len()
    }

    /// Regression (mxfp6 GEMM swap_ab=False epilogue): a one-element bf16 vector `tile.buffer_store_vN` is a 16-bit
    /// `buffer_store_short`, never a dword store (which would write the neighbouring element / past the buffer).
    #[test]
    fn one_element_bf16_vector_store_is_16_bits() {
        let params = "    %c : ptr<bf16,global>
    %n : i32
";
        let body = r#"    %rs : vec<i32x4> = tile.buffer_rsrc ( %c, %n )
    %c0 : i32 = arith.constant (  ) { ity = s:"i32", value = i:0 }
    %c2 : i32 = arith.constant (  ) { ity = s:"i32", value = i:2 }
    %bo : i32 = arith.mul ( %tid, %c2 )
    %f : f32 = arith.constant (  ) { ity = s:"f32", value = f:1.5 }
    %v4 : vec<f32x4> = vector.pack ( %f, %f, %f, %f ) { elem = s:"f32", vec = i:4 }
    %h4 : vec<bf16x4> = vector.trunc_f32_to ( %v4 ) { target = s:"bf16" }
    %e : bf16 = vector.extract ( %h4 ) { index = i:1 }
    %v1 : vec<bf16x1> = vector.pack ( %e ) { elem = s:"bf16", vec = i:1 }
    tile.buffer_store_vN ( %rs, %bo, %c0, %v1 )
    %w : vec<bf16x2> = vector.pack ( %e, %e ) { elem = s:"bf16", vec = i:2 }
    tile.buffer_store_vN ( %rs, %bo, %c0, %w )
"#;
        let text = kernel(params, body);
        let insts = insts(&text);
        let narrow = count(&insts, Opc::BufStoreB16) + count(&insts, Opc::BufStoreD16HiB16);
        assert_eq!((narrow, count(&insts, Opc::BufStoreB32)), (1, 1));
        // ISA regression: the listing has exactly one 16-bit and one dword buffer store
        let listing = crate::rir::compile_any_target(&text, crate::target::Target::Gfx950)
            .unwrap_or_else(|e| panic!("{e}"))
            .listing();
        let n16 = listing.lines().filter(|l| l.contains("buffer_store_short")).count();
        let n32 = listing.lines().filter(|l| l.contains("buffer_store_dword ")).count();
        assert_eq!((n16, n32), (1, 1), "{listing}");
    }

    #[test]
    fn scalar_buffer_accesses_pick_their_width() {
        let params = "    %X : ptr<f16,global>\n    %n : i32\n";
        let body = r#"    %rs : vec<i32x4> = tile.buffer_rsrc ( %X, %n )
    %c0 : i32 = arith.constant (  ) { ity = s:"i32", value = i:0 }
    %c2 : i32 = arith.constant (  ) { ity = s:"i32", value = i:2 }
    %c6 : i32 = arith.constant (  ) { ity = s:"i32", value = i:6 }
    %bo : i32 = arith.mul ( %tid, %c2 )
    %bo6 : i32 = arith.add ( %bo, %c6 )
    %h : f16 = tile.buffer_load_f16 ( %rs, %bo6, %c0 )
    %hf : f32 = arith.cast_to_f32 ( %h )
    %f : f32 = tile.buffer_load ( %rs, %bo, %c0 ) { elem_type = s:"f32" }
    %s : f32 = arith.fadd ( %hf, %f )
    %t : f16 = arith.trunc_f32_to_f16 ( %s )
    tile.buffer_store_f16 ( %rs, %bo, %c0, %t )
    tile.buffer_store_f32 ( %rs, %bo, %c0, %s )
    %z : vec<f16x2> = arith.constant_vec (  ) { elem = s:"f16", fill = f:0.0, vec = i:2 }
    %d0 : f16 = tile.buffer_load_f16_d16 ( %rs, %bo, %c0 )
    %v0 : vec<f16x2> = vector.insert ( %z, %d0 ) { index = i:0 }
    %d1 : f16 = tile.buffer_load_f16_d16 ( %rs, %bo6, %c0 )
    %v1 : vec<f16x2> = vector.insert ( %v0, %d1 ) { index = i:1 }
    %w : vec<f16x4> = tile.buffer_load_vN_f16 ( %rs, %bo, %c0 ) { dwords = i:2 }
    tile.buffer_store_vN_f16 ( %rs, %bo, %c0, %v1 ) { dwords = i:1 }
    tile.buffer_store_vN_f16 ( %rs, %bo, %c0, %w ) { dwords = i:2 }
"#;
        let insts = insts(&kernel(params, body));
        // The constant 6 of the voffset goes to the instruction offset.
        let u16s = all(&insts, Opc::BufLoadU16);
        assert_eq!((u16s.len(), u16s[0].imm), (1, 6));
        assert_eq!((count(&insts, Opc::BufLoadB32), count(&insts, Opc::BufStoreB16)), (1, 1));
        // The two halves feeding the inserts load straight into one dword.
        let (lo, hi) = (all(&insts, Opc::BufLoadD16B16), all(&insts, Opc::BufLoadD16HiB16));
        assert_eq!((lo.len(), hi.len(), hi[0].imm), (1, 1, 6));
        assert_eq!(lo[0].defs[0], hi[0].defs[0]);
        assert_eq!(count(&insts, Opc::BufStoreB32), 2);
        assert_eq!((count(&insts, Opc::BufLoadB64), count(&insts, Opc::BufStoreB64)), (1, 1));
        assert_eq!(count(&insts, Opc::VPermB32), 0);
    }

    #[test]
    fn scalar_conversions_are_single_instructions() {
        let params = "    %X : ptr<f32,global>\n    %I : ptr<i32,global>\n    %Y : ptr<f32,global>\n";
        let body = r#"    %x : f32 = memref.global_load_typed ( %X, %tid ) { align = i:4, elem_type = s:"f32" }
    %i : i32 = memref.global_load_typed ( %I, %tid ) { align = i:4, elem_type = s:"i32" }
    %r : f32 = arith.rint_f32 ( %x )
    %c : f32 = arith.sitofp_f32 ( %i )
    %s : f32 = arith.fadd ( %r, %c )
    %h : f16 = arith.trunc_f32_to_f16 ( %s )
    %b : f32 = arith.cast_to_f32 ( %h )
    memref.global_store_typed ( %Y, %tid, %b ) { align = i:4, elem_type = s:"f32" }
"#;
        let insts = insts(&kernel(params, body));
        assert_eq!((count(&insts, Opc::VRndneF32), count(&insts, Opc::VCvtF32I32), count(&insts, Opc::VCvtF16F32)), (1, 1, 1));
    }

    #[test]
    fn hints_and_partial_barriers_keep_their_waits() {
        let params = "    %X : ptr<f32,global>\n    %Y : ptr<f32,global>\n";
        let body = r#"    %lds : smem<f32, [64]> = tile.smem_alloc (  )
    %x : f32 = memref.global_load_typed ( %X, %tid ) { align = i:4, elem_type = s:"f32" }
    tile.s_setprio (  ) { level = i:1 }
    tile.smem_store_vN_f32 ( %lds, %tid, %x ) { elem_type = s:"f32", rank = i:1, vec = i:1 }
    tile.s_waitcnt (  ) { expcnt = i:-1, lgkmcnt = i:0, vmcnt = i:-1 }
    tile.sched_barrier (  ) { mask = i:0 }
    tile.sched_group_barrier (  ) { count = i:1, group = i:0, mask = i:8 }
    tile.s_barrier_bare (  )
    %c1 : i32 = arith.constant (  ) { ity = s:"i32", value = i:1 }
    %t1 : i32 = arith.xor ( %tid, %c1 )
    %y : vec<f32x1> = tile.smem_load_vN_f32 ( %lds, %t1 ) { elem_type = s:"f32", rank = i:1, vec = i:1 }
    %z : f32 = memref.global_load_typed ( %X, %t1 ) { align = i:4, elem_type = s:"f32" }
    tile.sync_lds_only (  )
    %e : f32 = vector.extract ( %y ) { index = i:0 }
    tile.s_setprio (  ) { level = i:0 }
    %s : f32 = arith.fadd ( %e, %z )
    memref.global_store_typed ( %Y, %tid, %s ) { align = i:4, elem_type = s:"f32" }
"#;
        let insts = insts(&kernel(params, body));
        let prio: Vec<i64> = all(&insts, Opc::SSetprio).iter().map(|i| i.imm).collect();
        assert_eq!(prio, [1, 0]);
        let explicit = all(&insts, Opc::SWaitcntExplicit);
        assert_eq!((explicit.len(), explicit[0].imm), (1, 0xfc07));
        assert_eq!(count(&insts, Opc::SchedBarrier), 0);
        let at = |op: Opc| (0..insts.len()).filter(|&i| insts[i].op == op).collect::<Vec<_>>();
        let (bare, lds) = (at(Opc::SBarrierBare), at(Opc::SBarrierLds));
        assert_eq!((bare.len(), lds.len(), count(&insts, Opc::SBarrier)), (1, 1, 0));
        // The bare barrier adds no wait of its own: the kernel's explicit
        // lgkmcnt(0) already covers the LDS store.
        assert_ne!(insts[bare[0] - 1].op, Opc::SWaitcnt);
        // sync_lds_only drains LDS but leaves the global load in flight.
        let before = &insts[lds[0] - 1];
        assert_eq!((before.op, before.imm >> 10 & 0x3f, before.imm >> 4 & 0x3f), (Opc::SWaitcnt, 0x3f, 0));
    }

    #[test]
    fn pin_sgpr_reads_a_lane_only_for_a_divergent_value() {
        let params = "    %Y : ptr<f32,global>\n    %n : i32\n";
        let body = r#"    %p : i32 = tile.pin_sgpr ( %n )
    %q : i32 = tile.pin_sgpr ( %tid )
    %s : i32 = arith.add ( %p, %q )
    %f : f32 = arith.bitcast ( %s ) { target = s:"f32" }
    memref.global_store_typed ( %Y, %tid, %f ) { align = i:4, elem_type = s:"f32" }
"#;
        assert_eq!(count(&insts(&kernel(params, body)), Opc::VReadfirstlaneB32), 1);
    }

    #[test]
    fn lds_vectors_ranks_and_atomics() {
        let params = "    %Y : ptr<f16,global>\n    %I : ptr<i32,global>\n";
        let body = r#"    %lds : smem<f16, [4x16x16]> = tile.smem_alloc (  )
    %tile : smem<f16, [4x16]> = tile.smem_alloc (  )
    %cnt : smem<i32, [16]> = tile.smem_alloc (  )
    %c0 : i32 = arith.constant (  ) { ity = s:"i32", value = i:0 }
    %c1 : i32 = arith.constant (  ) { ity = s:"i32", value = i:1 }
    %c3 : i32 = arith.constant (  ) { ity = s:"i32", value = i:3 }
    %c4 : i32 = arith.constant (  ) { ity = s:"i32", value = i:4 }
    %c8 : i32 = arith.constant (  ) { ity = s:"i32", value = i:8 }
    %c15 : i32 = arith.constant (  ) { ity = s:"i32", value = i:15 }
    %col : i32 = arith.and ( %tid, %c15 )
    %row : i32 = arith.lshr ( %tid, %c4 )
    %q : i32 = arith.and ( %tid, %c3 )
    %col4 : i32 = arith.mul ( %q, %c4 )
    %v : vec<f16x8> = tile.smem_load_vN ( %lds, %row, %c0, %c0 ) { elem_type = s:"f16", rank = i:3, vec = i:8 }
    %a : vec<f16x4> = tile.smem_load_v4 ( %tile, %row, %col4 ) { elem_type = s:"f16" }
    %b : vec<f16x4> = tile.smem_load_v4 ( %tile, %row, %col ) { elem_type = s:"f16" }
    %old : i32 = tile.lds_atomic_add ( %cnt, %col, %c1 ) { elem_type = s:"i32", ordering = s:"monotonic", rank = i:1 }
    %dead : i32 = tile.lds_atomic_add ( %cnt, %col, %c1 ) { elem_type = s:"i32", ordering = s:"monotonic", rank = i:1 }
    %r8 : i32 = arith.mul ( %tid, %c8 )
    memref.global_store_vN ( %Y, %r8, %v ) { align = i:16, elem_type = s:"f16", vec = i:8 }
    memref.global_store_vN ( %Y, %r8, %a ) { align = i:8, elem_type = s:"f16", vec = i:4 }
    memref.global_store_vN ( %Y, %r8, %b ) { align = i:8, elem_type = s:"f16", vec = i:4 }
    memref.global_store_typed ( %I, %tid, %old ) { align = i:4, elem_type = s:"i32" }
"#;
        let insts = insts(&kernel(params, body));
        assert_eq!(count(&insts, Opc::DsLoadB128), 1);
        // The aligned smem_load_v4 is one 64-bit load, the other four u16 loads.
        assert_eq!((count(&insts, Opc::DsLoadB64), count(&insts, Opc::DsLoadU16)), (1, 4));
        assert_eq!((count(&insts, Opc::DsAddRtnU32), count(&insts, Opc::DsAddU32)), (1, 1));
        let bad = text_with(&kernel(params, body), "ordering = s:\"monotonic\"", "ordering = s:\"seq_cst\"");
        assert!(compiled(&bad).is_err());
    }

    fn text_with(text: &str, from: &str, to: &str) -> String {
        assert!(text.contains(from));
        text.replacen(from, to, 1)
    }

    /// An `"=s,0"` pin of a pointer (the split-dQ kernels' slab pointers) keeps the pair in SGPRs and emits nothing.
    #[test]
    fn an_sgpr_pin_of_a_pointer_is_an_identity() {
        let params = "    %X : ptr<i32,global>\n    %Y : ptr<i32,global>\n";
        let body = r#"    %p : ptr<i32,global> = tile.inline_asm ( %X ) { constraints = s:"=s,0", convergent = b:false, sideeffect = b:false, template = s:"" }
    %x : i32 = memref.global_load_typed ( %p, %tid ) { align = i:4, elem_type = s:"i32" }
    memref.global_store_typed ( %Y, %tid, %x ) { align = i:4, elem_type = s:"i32" }
"#;
        let plain = body.replace("%p : ptr<i32,global> = tile.inline_asm ( %X ) { constraints = s:\"=s,0\", convergent = b:false, sideeffect = b:false, template = s:\"\" }\n", "").replace("( %p,", "( %X,");
        let pinned = insts(&kernel(params, body));
        let direct = insts(&kernel(params, &plain));
        // The pin adds no instruction, and the load's base pair is in SGPRs.
        assert_eq!(pinned.len(), direct.len());
        let load = pinned.iter().find(|i| i.op == Opc::GLoadB32).expect("a global load");
        assert!(load.mods & M_SADDR != 0, "{load:?}");
        // A pointer that lives in VGPRs (an address made from a lane value) is refused.
        let lane = r#"    %w : i64 = arith.zext ( %tid )
    %q : ptr<i32,global> = tile.global_ptr_add ( %X, %w )
    %p : ptr<i32,global> = tile.inline_asm ( %q ) { constraints = s:"=s,0", convergent = b:false, sideeffect = b:false, template = s:"" }
    %x : i32 = memref.global_load_typed ( %p, %tid ) { align = i:4, elem_type = s:"i32" }
    memref.global_store_typed ( %Y, %tid, %x ) { align = i:4, elem_type = s:"i32" }
"#;
        assert!(compiled(&kernel(params, lane)).is_err());
    }

    #[test]
    fn dpp_moves_carry_their_control_words() {
        let params = "    %X : ptr<i32,global>\n    %Y : ptr<i32,global>\n";
        let body = r#"    %x : i32 = memref.global_load_typed ( %X, %tid ) { align = i:4, elem_type = s:"i32" }
    %a : i32 = tile.dpp_xor ( %x ) { xor_mask = i:1 }
    %b : i32 = tile.quad_perm ( %a ) { ctrl = i:177 }
    %m : i32 = tile.dpp_row_mirror ( %b ) { ctrl = i:320 }
    %h : i32 = tile.dpp_row_mirror ( %m ) { ctrl = i:321 }
    %c : i32 = tile.mov_dpp8 ( %h ) { sel = i:14570689 }
    memref.global_store_typed ( %Y, %tid, %c ) { align = i:4, elem_type = s:"i32" }
"#;
        let text = kernel(params, body);
        let insts = insts(&text);
        let dpp: Vec<i64> = all(&insts, Opc::VMovB32Dpp).iter().map(|i| i.imm).collect();
        assert_eq!(dpp, [0x161, 177, 0x140, 0x141].map(|c| dpp16_ctrl(c, true) as i64));
        assert_eq!(all(&insts, Opc::VMovB32Dpp8)[0].imm, 0xde_54c1);
        assert!(compiled(&text_with(&text, "xor_mask = i:1", "xor_mask = i:16")).is_err());
        assert!(compiled(&text_with(&text, "ctrl = i:177", "ctrl = i:256")).is_err());
        assert!(compiled(&text_with(&text, "ctrl = i:320", "ctrl = i:322")).is_err());
    }

    /// Encodings checked against `llvm-mc -arch=amdgcn -mcpu=gfx1151 -show-encoding`.
    #[test]
    fn new_encodings_match_the_llvm_assembler() {
        let v = |i: u16| Opnd::P(Phys::V(i), 1);
        let rsrc = Opnd::P(Phys::S(4), 4);
        let s8 = Opnd::P(Phys::S(8), 1);
        let cases: Vec<(MInst, &[u8])> = vec![
            (MInst::new(Opc::VMovB32Dpp, [v(1)], [v(2)]).with_imm(dpp16_ctrl(0x161, true) as i64), &[0xfa, 0x02, 0x02, 0x7e, 0x02, 0x61, 0x09, 0xff]),
            (MInst::new(Opc::VMovB32Dpp, [v(1)], [v(2)]).with_imm(dpp16_ctrl(0x16f, true) as i64), &[0xfa, 0x02, 0x02, 0x7e, 0x02, 0x6f, 0x09, 0xff]),
            (MInst::new(Opc::VMovB32Dpp, [v(1)], [v(2)]).with_imm(dpp16_ctrl(0xb1, true) as i64), &[0xfa, 0x02, 0x02, 0x7e, 0x02, 0xb1, 0x08, 0xff]),
            (MInst::new(Opc::VMovB32Dpp, [v(200)], [v(201)]).with_imm(dpp16_ctrl(0x167, true) as i64), &[0xfa, 0x02, 0x90, 0x7f, 0xc9, 0x67, 0x09, 0xff]),
            (MInst::new(Opc::VMovB32Dpp8, [v(1)], [v(2)]).with_imm(0xde_54c1), &[0xe9, 0x02, 0x02, 0x7e, 0x02, 0xc1, 0x54, 0xde]),
            (MInst::new(Opc::VRndneF32, [v(1)], [v(2)]), &[0x02, 0x47, 0x02, 0x7e]),
            (MInst::new(Opc::VTruncF32, [v(1)], [v(2)]), &[0x02, 0x43, 0x02, 0x7e]),
            (MInst::new(Opc::SSetprio, [], []).with_imm(1), &[0x01, 0x00, 0xb5, 0xbf]),
            (MInst::new(Opc::SWaitcntExplicit, [], []).with_imm(0x3f7), &[0xf7, 0x03, 0x89, 0xbf]),
            (MInst::new(Opc::DsAddU32, [], [v(1), v(2)]).with_imm(8), &[0x08, 0x00, 0x00, 0xd8, 0x01, 0x02, 0x00, 0x00]),
            (MInst::new(Opc::DsAddRtnU32, [v(3)], [v(1), v(2)]).with_imm(8), &[0x08, 0x00, 0x80, 0xd8, 0x01, 0x02, 0x00, 0x03]),
            (MInst::new(Opc::DsAddF32, [], [v(1), v(2)]).with_imm(8), &[0x08, 0x00, 0x54, 0xd8, 0x01, 0x02, 0x00, 0x00]),
            (MInst::new(Opc::DsAddRtnF32, [v(3)], [v(1), v(2)]).with_imm(8), &[0x08, 0x00, 0xe4, 0xd9, 0x01, 0x02, 0x00, 0x03]),
            (MInst::new(Opc::BufLoadU16, [v(1)], [v(2), rsrc, s8]).with_imm(12), &[0x0c, 0x00, 0x48, 0xe0, 0x02, 0x01, 0x41, 0x08]),
            (MInst::new(Opc::BufLoadD16B16, [v(1)], [v(2), rsrc, s8, v(1)]).with_imm(12), &[0x0c, 0x00, 0x80, 0xe0, 0x02, 0x01, 0x41, 0x08]),
            (MInst::new(Opc::BufLoadD16HiB16, [v(1)], [v(2), rsrc, s8, v(1)]).with_imm(12), &[0x0c, 0x00, 0x8c, 0xe0, 0x02, 0x01, 0x41, 0x08]),
            (MInst::new(Opc::BufStoreD16HiB16, [], [v(1), v(2), rsrc, s8]).with_imm(12), &[0x0c, 0x00, 0x94, 0xe0, 0x02, 0x01, 0x41, 0x08]),
        ];
        for (inst, want) in cases {
            let text = inst_text(&MFunc::default(), &inst);
            let f = MFunc { blocks: vec![MBlock { insts: vec![inst], loop_depth: 0 }], vregs: Vec::new(), ..Default::default() };
            assert_eq!(super::super::asm::assemble(&f).expect("encodes"), want, "{text}");
        }
    }

    fn i64_kernel(op: &str, divisor: &str, divergent: bool) -> String {
        let params = "    %X : ptr<i64,global>\n    %Y : ptr<i64,global>\n    %a : i64\n    %b : i64\n";
        let x = if divergent {
            "    %x : i64 = memref.global_load_typed ( %X, %tid ) { align = i:8, elem_type = s:\"i64\" }\n"
        } else {
            "    %x : i64 = arith.add ( %a, %a )\n"
        };
        let body = format!(
            "{x}    %k : i64 = arith.constant (  ) {{ ity = s:\"i64\", value = i:{divisor} }}\n    \
             %d : i64 = arith.{op} ( %x, {} )\n    \
             memref.global_store_typed ( %Y, %tid, %d ) {{ align = i:8, elem_type = s:\"i64\" }}\n",
            if divisor == "b" { "%b" } else { "%k" }
        );
        kernel(params, &body.replace("value = i:b", "value = i:0"))
    }

    #[test]
    fn i64_division_by_a_runtime_value() {
        // Uniform: the estimate comes back from the VALU, the rest is SALU
        // (a third read-back is the 32-bit path's result, `div_bypass`).
        let uniform = insts(&i64_kernel("div", "b", false));
        assert_eq!((count(&uniform, Opc::VRcpF32), count(&uniform, Opc::VReadfirstlaneB32)), (1, 3));
        assert!(count(&uniform, Opc::SMulHiU32) >= 8);
        assert_eq!(count(&uniform, Opc::VMadU64U32), 0);
        // Divergent: all VALU, with the 32x32->64 multiply-adds.
        for op in ["div", "mod"] {
            let divergent = insts(&i64_kernel(op, "b", true));
            assert_eq!((count(&divergent, Opc::VRcpF32), count(&divergent, Opc::VReadfirstlaneB32)), (1, 0));
            assert!(count(&divergent, Opc::VMadU64U32) >= 6, "{op}");
            assert_eq!(count(&divergent, Opc::SMulHiU32), 0);
        }
    }

    #[test]
    fn i64_division_by_a_constant_needs_no_reciprocal() {
        for (op, k) in [("div", "7"), ("mod", "7"), ("div", "8"), ("mod", "8"), ("div", "-1"), ("div", "1000000007")] {
            for divergent in [false, true] {
                let insts = insts(&i64_kernel(op, k, divergent));
                assert_eq!(count(&insts, Opc::VRcpF32), 0, "{op} {k}");
            }
        }
        // A negative divisor other than -1 takes the general expansion.
        assert_eq!(count(&insts(&i64_kernel("div", "-7", true)), Opc::VRcpF32), 1);
    }

    #[test]
    fn signed_magic64_divides_like_rust() {
        let mulhu = |a: u64, b: u64| ((a as u128 * b as u128) >> 64) as u64;
        let divisors = [2i64, 3, 5, 6, 7, 10, 12, 25, 125, 641, 1_000_000_007, (1 << 33) + 1, i64::MAX, i64::MAX / 3];
        let mut xs = vec![0i64, 1, -1, 2, -2, 7, -7, 100, -100, i64::MAX, i64::MIN, i64::MIN + 1, i64::MAX - 1];
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..2000 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            xs.push((seed ^ (seed >> 29)) as i64 >> (seed % 60));
        }
        for &d in &divisors {
            let (m, s) = signed_magic64(d);
            for &x in &xs {
                // As div64_by_const computes it.
                let neg = if x < 0 { m } else { 0 };
                let q = (mulhu(x as u64, m).wrapping_sub(neg) as i64) >> s;
                let q = q.wrapping_add((q as u64 >> 63) as i64);
                assert_eq!(q, x / d, "{x} / {d}");
            }
        }
    }

    fn loop_kernel(lb: &str, ub: &str, carried: &str, body: &str) -> String {
        let params = "    %X : ptr<i32,global>\n    %Y : ptr<f32,global>\n";
        let text = format!(
            "    %n : i32 = memref.global_load_typed ( %X, %tid ) {{ align = i:4, elem_type = s:\"i32\" }}\n    \
             %c0 : i32 = arith.constant (  ) {{ ity = s:\"i32\", value = i:0 }}\n    \
             %c1 : i32 = arith.constant (  ) {{ ity = s:\"i32\", value = i:1 }}\n    \
             %two : i32 = arith.constant (  ) {{ ity = s:\"i32\", value = i:2 }}\n    \
             %z : f32 = arith.constant (  ) {{ ity = s:\"f32\", value = f:0.0 }}\n    \
             %lt : i1 = arith.cmp ( %n, %two ) {{ pred = s:\"lt\" }}\n    \
             %sel : i32 = arith.select ( %lt, %c0, %c1 )\n    \
             %r : f32 = scf.for ( {lb}, {ub}, %c1, {carried} ) {{ iter_args = l:[ {{ name = s:\"%acc\", type = s:\"f32\" }} ], \
             iv = s:\"%i\", iv_type = s:\"i32\", num_iter_args = i:1, unroll = b:false }}\n      region @body {{\n{body}      }}\n    \
             memref.global_store_typed ( %Y, %tid, %r ) {{ align = i:4, elem_type = s:\"f32\" }}\n"
        );
        kernel(params, &text)
    }

    const ACCUMULATE: &str = "        %fi : f32 = arith.sitofp_f32 ( %i )\n        %a2 : f32 = arith.fadd ( %acc, %fi )\n        scf.yield ( %a2 ) { num = i:1 }\n";

    #[test]
    fn loops_with_per_lane_bounds_mask_exec() {
        let exec_writes = |insts: &[MInst]| {
            insts.iter().filter(|i| i.defs.contains(&Opnd::P(Phys::ExecLo, 1))).map(|i| i.op).collect::<Vec<_>>()
        };
        // Per-lane bound, uniform start and step: the induction variable is an SGPR.
        let insts = insts(&loop_kernel("%c0", "%n", "%z", ACCUMULATE));
        assert_eq!(exec_writes(&insts), [Opc::SAndB32, Opc::SMovB32]);
        assert_eq!((count(&insts, Opc::SCbranchExecz), count(&insts, Opc::SBranch)), (1, 1));
        assert!(count(&insts, Opc::SAddI32) >= 1);
        // A per-lane start makes it a VGPR, stepped by a VALU add (perhaps paired).
        let insts = self::insts(&loop_kernel("%n", "%c1", "%z", ACCUMULATE));
        let adds_one = |i: &MInst| match i.op {
            Opc::VAddNcU32 => i.uses.contains(&Opnd::Imm(1)),
            Opc::VDual => {
                let (x, y) = i.uses.split_at(i.mods as usize);
                [(i.imm & 0xff, x), (i.imm >> 8 & 0xff, y)]
                    .iter()
                    .any(|&(code, srcs)| vopd_name(code as u8) == "v_dual_add_nc_u32" && srcs.contains(&Opnd::Imm(1)))
            }
            _ => false,
        };
        assert!(insts.iter().any(adds_one));
        // At most one trip (bound 0 or 1 from 0 by 1): a masked if, no back edge.
        let insts = self::insts(&loop_kernel("%c0", "%sel", "%z", ACCUMULATE));
        assert_eq!((count(&insts, Opc::SCbranchExecz), count(&insts, Opc::SBranch)), (1, 0));
    }

    #[test]
    fn per_lane_loops_refuse_what_needs_every_lane() {
        let sync = "        tile.sync (  ) { fence = s:\"compiler\" }\n".to_string() + ACCUMULATE;
        let err = compiled(&loop_kernel("%c0", "%n", "%z", &sync)).err().expect("refused");
        assert!(err.message.contains("Sync"), "{}", err.message);
        // The same body under a uniform bound is fine.
        compiled(&loop_kernel("%c0", "%c1", "%z", &sync)).unwrap_or_else(|e| panic!("{e}"));
        // An early return in a per-lane loop takes the lanes still in it out of EXEC for good (not the wave: the
        // lanes that already left it go on).
        let ret = "        cf.return (  )\n".to_string() + ACCUMULATE;
        let insts = self::insts(&loop_kernel("%c0", "%n", "%z", &ret));
        assert_eq!(count(&insts, Opc::SCbranchExecnz), 1);
    }

    /// Operand and result types, attributes and ranges the LLVM lowering
    /// relies on, for the kinds this work added or widened.
    #[test]
    fn new_and_widened_ops_are_validated() {
        let params = "    %X : ptr<f32,global>\n    %Y : ptr<f32,global>\n    %n : i32\n";
        let pre = "    %f : f32 = memref.global_load_typed ( %X, %tid ) { align = i:4, elem_type = s:\"f32\" }\n    \
                   %c0 : i32 = arith.constant (  ) { ity = s:\"i32\", value = i:0 }\n    \
                   %rs : vec<i32x4> = tile.buffer_rsrc ( %X, %n )\n    \
                   %l1 : smem<f16, [64]> = tile.smem_alloc (  )\n    %l2 : smem<f16, [8x8]> = tile.smem_alloc (  )\n    \
                   %ci : smem<i32, [64]> = tile.smem_alloc (  )\n    %cl : smem<i64, [64]> = tile.smem_alloc (  )\n";
        let store = "    memref.global_store_typed ( %Y, %tid, %f ) { align = i:4, elem_type = s:\"f32\" }\n";
        let cases = [
            ("    %h : f16 = arith.trunc_f32_to_f16 ( %tid )\n", "MALFORMED"),
            ("    %h : f16 = arith.cast_f32_to ( %f ) { target = s:\"f16\" }\n    %r : f16 = arith.rint_f32 ( %h )\n", "UNSUPPORTED"),
            ("    tile.s_setprio (  )\n", "MALFORMED"),
            ("    tile.s_setprio (  ) { level = i:70000 }\n", "MALFORMED"),
            ("    tile.s_waitcnt (  ) { vmcnt = s:\"0\" }\n", "MALFORMED"),
            ("    tile.sched_group_barrier (  ) { mask = i:8 }\n", "MALFORMED"),
            ("    tile.sched_barrier (  ) { mask = i:8589934592 }\n", "MALFORMED"),
            ("    tile.s_barrier_bare (  ) { fence = s:\"agent\" }\n", "INVALID"),
            ("    tile.sync_lds_only (  ) { fence = s:\"system\" }\n", "INVALID"),
            ("    tile.sync (  ) { fence = s:\"device\" }\n", "INVALID"),
            ("    %v : vec<f16x4> = tile.smem_load_v4 ( %l1, %tid, %tid ) { elem_type = s:\"f16\" }\n", "MALFORMED"),
            ("    %v : vec<bf16x4> = tile.smem_load_v4 ( %l2, %tid, %tid ) { elem_type = s:\"f16\" }\n", "MALFORMED"),
            ("    %w : i64 = arith.zext ( %tid )\n    %o : i64 = tile.lds_atomic_add ( %cl, %tid, %w ) { rank = i:1 }\n", "UNSUPPORTED"),
            ("    %o : i32 = tile.lds_atomic_add ( %ci, %tid, %tid ) { ordering = s:\"seq_cst\" }\n", "UNSUPPORTED"),
            ("    %o : i32 = tile.lds_atomic_add ( %ci, %tid, %tid ) { ordering = s:\"sometimes\" }\n", "INVALID"),
            ("    %o : i32 = tile.lds_atomic_add ( %ci, %tid, %tid, %tid )\n", "MALFORMED"),
            ("    %d : f32 = tile.dpp_xor ( %f ) { xor_mask = i:1 }\n", "MALFORMED"),
            ("    %d : i32 = tile.dpp_xor ( %tid ) { xor_mask = i:16 }\n", "INVALID"),
            ("    %d : i32 = tile.quad_perm ( %tid ) { ctrl = i:256 }\n", "INVALID"),
            ("    %d : f32 = tile.mov_dpp8 ( %f )\n", "INVALID"),
            ("    %b : f32 = tile.buffer_load ( %rs, %tid, %c0 ) { elem_type = s:\"f16\" }\n", "MALFORMED"),
            ("    %b : f16 = tile.buffer_load ( %rs, %tid, %c0 ) { elem_type = s:\"f64\" }\n", "INVALID"),
            ("    %b : i64 = tile.buffer_load_f16 ( %rs, %tid, %c0 )\n", "MALFORMED"),
            ("    tile.buffer_store_f16 ( %rs, %tid, %c0, %tid )\n", "MALFORMED"),
            ("    tile.buffer_store_f32 ( %rs, %tid, %tid, %f )\n", "UNSUPPORTED"),
            ("    %m : f32 = arith.mul ( %f, %f )\n", "MALFORMED"),
            ("    %p : f32 = tile.pin_sgpr ( %f )\n", "INVALID"),
        ];
        for (body, kind) in cases {
            let err = compiled(&kernel(params, &format!("{pre}{body}{store}"))).err().unwrap_or_else(|| panic!("accepted:\n{body}"));
            assert_eq!(err.kind, format!("ROCKE_DIRECT_{kind}"), "{}\n{body}", err.message);
        }
        let unroll = loop_kernel("%c0", "%n", "%z", ACCUMULATE).replace("unroll = b:false", "unroll = i:1");
        assert_eq!(compiled(&unroll).err().map(|e| e.kind), Some("ROCKE_DIRECT_MALFORMED"));
    }

    /// A "workgroup" fence on a barrier adds the gfx11 release before it
    /// and the acquire after it, whichever counters the barrier drains.
    #[test]
    fn workgroup_fences_wrap_barriers() {
        let params = "    %X : ptr<f32,global>\n";
        for (op, barrier) in [("tile.sync", Opc::SBarrier), ("tile.sync_lds_only", Opc::SBarrierLds), ("tile.s_barrier_bare", Opc::SBarrierBare)] {
            for fence in ["", " { fence = s:\"compiler\" }", " { fence = s:\"workgroup\" }"] {
                let insts = insts(&kernel(params, &format!("    {op} (  ){fence}\n")));
                let at = (0..insts.len()).find(|&i| insts[i].op == barrier).expect("a barrier");
                let fenced = fence.contains("workgroup");
                assert_eq!(insts[..at].iter().any(|i| i.op == Opc::SWaitcntVscnt), fenced, "{op}{fence}");
                assert_eq!(insts[at..].iter().any(|i| i.op == Opc::BufferGl0Inv), fenced, "{op}{fence}");
            }
        }
    }

    /// Two LDS stores off one address pair into `ds_store_2addr_b32`, but
    /// never across a barrier of any kind.
    #[test]
    fn lds_store_pairs_stop_at_fences() {
        let params = "    %X : ptr<f32,global>\n";
        let body = |between: &str| {
            format!(
                "    %l : smem<f32, [256]> = tile.smem_alloc (  )\n    %f : f32 = memref.global_load_typed ( %X, %tid ) {{ align = i:4, elem_type = s:\"f32\" }}\n    \
                 %c4 : i32 = arith.constant (  ) {{ ity = s:\"i32\", value = i:4 }}\n    %c1 : i32 = arith.constant (  ) {{ ity = s:\"i32\", value = i:1 }}\n    \
                 %i : i32 = arith.mul ( %tid, %c4 )\n    %j : i32 = arith.add ( %i, %c1 )\n    \
                 tile.smem_store ( %l, %i, %f ) {{ align = i:4 }}\n{between}    tile.smem_store ( %l, %j, %f ) {{ align = i:4 }}\n"
            )
        };
        assert_eq!(count(&insts(&kernel(params, &body(""))), Opc::DsStore2addrB32), 1);
        for between in ["tile.sync_lds_only (  )", "tile.s_barrier_bare (  )", "tile.sync (  )", "tile.s_waitcnt (  ) { lgkmcnt = i:0 }"] {
            let insts = insts(&kernel(params, &body(&format!("    {between}\n"))));
            assert_eq!(count(&insts, Opc::DsStore2addrB32), 0, "{between}");
        }
    }

    /// A loop bound that turns out divergent only once a loop-carried value
    /// around it does: the inner loop masks EXEC instead of branching on a
    /// scalar compare.
    #[test]
    fn late_divergence_reaches_loop_bounds() {
        let params = "    %Y : ptr<f32,global>\n";
        let body = "    %c0 : i32 = arith.constant (  ) { ity = s:\"i32\", value = i:0 }\n    \
                    %c1 : i32 = arith.constant (  ) { ity = s:\"i32\", value = i:1 }\n    \
                    %c3 : i32 = arith.constant (  ) { ity = s:\"i32\", value = i:3 }\n    \
                    %z : f32 = arith.constant (  ) { ity = s:\"f32\", value = f:0.0 }\n    \
                    %m : i32, %r : f32 = scf.for ( %c0, %c3, %c1, %c1, %z ) { iter_args = l:[ { name = s:\"%k\", type = s:\"i32\" }, { name = s:\"%acc\", type = s:\"f32\" } ], iv = s:\"%j\", iv_type = s:\"i32\", num_iter_args = i:2, unroll = b:false }\n      \
                    region @body {\n        \
                    %s : f32 = scf.for ( %c0, %k, %c1, %acc ) { iter_args = l:[ { name = s:\"%b\", type = s:\"f32\" } ], iv = s:\"%i\", iv_type = s:\"i32\", num_iter_args = i:1, unroll = b:false }\n          \
                    region @body {\n            %fi : f32 = arith.sitofp_f32 ( %i )\n            %b2 : f32 = arith.fadd ( %b, %fi )\n            scf.yield ( %b2 ) { num = i:1 }\n          }\n        \
                    %k2 : i32 = arith.add ( %k, %tid )\n        scf.yield ( %k2, %s ) { num = i:2 }\n      }\n    \
                    memref.global_store_typed ( %Y, %tid, %r ) { align = i:4, elem_type = s:\"f32\" }\n";
        let text = kernel(params, body);
        let k = super::super::parse::parse(&text).expect("parses");
        let uniform = super::super::analysis::classify(&k);
        let outer = k.body.ops.iter().find(|op| op.kind == OpKind::For).expect("outer loop");
        let inner = outer.regions[0].ops.iter().find(|op| op.kind == OpKind::For).expect("inner loop");
        let u = |v: ValueId| uniform[v.0 as usize];
        assert!(!u(outer.block_args[1]) && !u(inner.operands[1]));
        assert!(u(inner.block_args[0]) && !u(inner.block_args[1]) && !u(inner.results[0]));
        let insts = insts(&text);
        let narrows = insts.iter().filter(|i| i.op == Opc::SAndB32 && i.defs.contains(&Opnd::P(Phys::ExecLo, 1))).count();
        assert_eq!(narrows, 1);
    }

    /// Global loads keep their place relative to explicit waits and
    /// scheduling hints.
    #[test]
    fn load_order_stops_at_waits_and_hints() {
        let text = |between: &str| {
            kernel(
                "    %X : ptr<f32,global>\n    %Y : ptr<f32,global>\n    %n : i32\n",
                &format!(
                    "    %a : f32 = memref.global_load_typed ( %X, %tid ) {{ align = i:4, elem_type = s:\"f32\" }}\n    \
                     %b : f32 = memref.global_load_typed ( %X, %n ) {{ align = i:4, elem_type = s:\"f32\" }}\n{between}    \
                     %c : f32 = arith.fadd ( %b, %b )\n    memref.global_store_typed ( %Y, %n, %c ) {{ align = i:4, elem_type = s:\"f32\" }}\n    \
                     %d : f32 = arith.fadd ( %a, %c )\n    memref.global_store_typed ( %Y, %tid, %d ) {{ align = i:4, elem_type = s:\"f32\" }}\n"
                ),
            )
        };
        let order = |text: &str| {
            let mut k = super::super::parse::parse(text).expect("parses");
            super::super::loadorder::order_global_loads(&mut k.body);
            k.body.ops.iter().map(|op| op.kind).collect::<Vec<_>>()
        };
        let moved = order(&text(""));
        assert!(moved.iter().position(|&k| k == OpKind::Fadd) < moved.iter().rposition(|&k| k == OpKind::GlobalLoad));
        for between in ["tile.s_waitcnt (  ) { vmcnt = i:0 }", "tile.sched_barrier (  ) { mask = i:0 }", "tile.s_setprio (  ) { level = i:1 }", "tile.s_barrier_bare (  )"] {
            let kept = order(&text(&format!("    {between}\n")));
            let hint = kept.iter().position(|&k| !matches!(k, OpKind::ThreadId | OpKind::GlobalLoad)).expect("the hint");
            assert!(kept[..hint].iter().filter(|&&k| k == OpKind::GlobalLoad).count() == 2, "{between}: {kept:?}");
        }
    }
}

/// Lane selects whose condition is known for every lane.
#[cfg(test)]
mod lane_mask_tests {
    use super::*;

    fn kernel(body: &str) -> String {
        format!(
            "ckdsl.ir v1\nkernel @probe {{\n  attrs {{ max_workgroup_size = i:64 }}\n  params {{\n    %X : ptr<i8,global>\n    \
             %Y : ptr<i8,global>\n  }}\n  region @entry {{\n    %tid : i32 = gpu.thread_id (  ) {{ axis = s:\"x\" }}\n{body}    \
             cf.return (  )\n  }}\n}}\n"
        )
    }

    /// Guards the optimizer proves for every thread of the workgroup (a thread
    /// id against a bound past it, as `deep_fused_conv_pool` stages its
    /// operands) leave vector selects of a divergent load on a constant
    /// condition. Each is the operand it selects: v_cndmask_b32 cannot take a
    /// constant lane mask.
    #[test]
    fn vector_select_on_a_known_condition_is_its_operand() {
        let body = r#"    %c16 : i32 = arith.constant (  ) { ity = s:"i32", value = i:16 }
    %c100 : i32 = arith.constant (  ) { ity = s:"i32", value = i:100 }
    %c1024 : i32 = arith.constant (  ) { ity = s:"i32", value = i:1024 }
    %row : i32 = arith.mul ( %tid, %c16 )
    %far : i32 = arith.add ( %row, %c1024 )
    %in : i1 = arith.cmp ( %tid, %c100 ) { pred = s:"lt" }
    %out : i1 = arith.cmp ( %tid, %c100 ) { pred = s:"ge" }
    %v : vec<i8x16> = memref.global_load_vN ( %X, %row ) { align = i:16, elem_type = s:"i8", vec = i:16 }
    %z : vec<i8x16> = arith.constant_vec (  ) { elem = s:"i8", fill = f:0.0, vec = i:16 }
    %taken : vec<i8x16> = vector.select ( %in, %v, %z )
    %kept : vec<i8x16> = vector.select ( %out, %z, %v )
    memref.global_store_vN ( %Y, %row, %taken ) { align = i:16, elem_type = s:"i8", vec = i:16 }
    memref.global_store_vN ( %Y, %far, %kept ) { align = i:16, elem_type = s:"i8", vec = i:16 }
"#;
        let compiled = super::super::compile(&kernel(body)).unwrap_or_else(|e| panic!("{e}"));
        let insts: Vec<&MInst> = compiled.func.blocks.iter().flat_map(|b| &b.insts).collect();
        assert!(!insts.iter().any(|i| i.op == Opc::VCndmaskB32), "{}", compiled.listing());
        assert_eq!(insts.iter().filter(|i| i.op == Opc::GStoreB128).count(), 2);
    }

    /// The encoder refuses a lane mask or carry-in that is not a scalar
    /// register, whatever pass put it there.
    #[test]
    fn lane_masks_come_from_scalar_registers() {
        let v = |r: u16| Opnd::P(Phys::V(r), 1);
        let encode = |op: Opc, defs: &[Opnd], m: Opnd| {
            let inst = MInst::new(op, defs, [v(1), v(2), m]);
            let f = MFunc { blocks: vec![MBlock { insts: vec![inst], loop_depth: 0 }], ..Default::default() };
            super::super::asm::assemble(&f).map(|_| ()).map_err(|e| e.kind)
        };
        let carry = [v(0), Opnd::P(Phys::Null, 1)];
        for (op, defs) in [(Opc::VCndmaskB32, &[v(0)][..]), (Opc::VAddCoCiU32, &carry[..]), (Opc::VSubCoCiU32, &carry[..])] {
            assert_eq!(encode(op, defs, Opnd::P(Phys::S(3), 1)), Ok(()));
            assert_eq!(encode(op, defs, Opnd::P(Phys::VccLo, 1)), Ok(()));
            for m in [Opnd::Imm(u32::MAX), Opnd::Imm(0), v(3)] {
                assert_eq!(encode(op, defs, m), Err("ROCKE_DIRECT_ENCODE"), "{} with {m:?}", op.name());
            }
        }
    }

    #[test]
    fn a_choice_between_scalars_keeps_its_lane_mask_scalar() {
        // Three scalar sources: the two values move to VGPRs, the mask stays.
        let text = "ckdsl.ir v1\nkernel @sel {\n  attrs { max_workgroup_size = i:256 }\n  params {\n    \
                    %Y : ptr<i32,global>\n    %n : i32\n  }\n  region @entry {\n    \
                    %tid : i32 = gpu.thread_id (  ) { axis = s:\"x\" }\n    \
                    %c3 : i32 = arith.constant (  ) { ity = s:\"i32\", value = i:3 }\n    \
                    %a : i32 = arith.mul ( %n, %c3 )\n    %b : i32 = arith.add ( %n, %c3 )\n    \
                    %lt : i1 = arith.cmp ( %tid, %n ) { pred = s:\"lt\" }\n    %s : i32 = arith.select ( %lt, %a, %b )\n    \
                    memref.global_store_typed ( %Y, %tid, %s ) { align = i:4, elem_type = s:\"i32\" }\n    cf.return (  )\n  }\n}\n";
        for target in [Target::Gfx950, Target::Gfx1151] {
            let compiled = crate::rir::compile_any_target(text, target).unwrap_or_else(|e| panic!("{target:?}: {e}"));
            assert!(compiled.listing().contains("v_cndmask_b32"), "{}", compiled.listing());
        }
    }
}

/// Dword LDS loads merged into ds_load_b128.
#[cfg(test)]
mod dword_quad_tests {
    use super::*;

    /// A block reduction: every thread stores one f32 to `%red[tid]`, then
    /// threads below 2 sum `count` consecutive values from `%red[tid * 128 +
    /// first]`, with `between` after the first load.
    fn reduction(first: i64, count: i64, between: &str) -> String {
        let mut body = String::from(
            "    %red : smem<f32, [1x256]> = tile.smem_alloc (  )\n    \
             %c0 : i32 = arith.constant (  ) { ity = s:\"i32\", value = i:0 }\n    \
             %c2 : i32 = arith.constant (  ) { ity = s:\"i32\", value = i:2 }\n    \
             %c128 : i32 = arith.constant (  ) { ity = s:\"i32\", value = i:128 }\n    \
             %x : f32 = memref.global_load_typed ( %F, %tid ) { align = i:4, elem_type = s:\"f32\" }\n    \
             tile.smem_store_vN_f32 ( %red, %c0, %tid, %x ) { elem_type = s:\"f32\", rank = i:2, vec = i:1 }\n    \
             tile.sync (  )\n    %lt : i1 = arith.cmp ( %tid, %c2 ) { pred = s:\"lt\" }\n    scf.if ( %lt )\n      \
             region @then {\n        %row : i32 = arith.mul ( %tid, %c128 )\n",
        );
        let mut sum = String::new();
        for j in 0..count {
            body += &format!(
                "        %k{j} : i32 = arith.constant (  ) {{ ity = s:\"i32\", value = i:{} }}\n        \
                 %i{j} : i32 = arith.add ( %row, %k{j} )\n        \
                 %l{j} : vec<f32x1> = tile.smem_load_vN_f32 ( %red, %c0, %i{j} ) {{ elem_type = s:\"f32\", rank = i:2, vec = i:1 }}\n        \
                 %e{j} : f32 = vector.extract ( %l{j} ) {{ index = i:0 }}\n",
                first + j
            );
            if j == 0 {
                body += between;
                sum = "%e0".into();
            } else {
                body += &format!("        %s{j} : f32 = arith.fadd ( {sum}, %e{j} )\n");
                sum = format!("%s{j}");
            }
        }
        body += &format!(
            "        memref.global_store_typed ( %F, %tid, {sum} ) {{ align = i:4, elem_type = s:\"f32\" }}\n      }}\n"
        );
        format!(
            "ckdsl.ir v1\nkernel @reduce {{\n  attrs {{ max_workgroup_size = i:256 }}\n  params {{\n    \
             %F : ptr<f32,global>\n  }}\n  region @entry {{\n    %tid : i32 = gpu.thread_id (  ) {{ axis = s:\"x\" }}\n\
             {body}    cf.return (  )\n  }}\n}}\n"
        )
    }

    fn lds_loads(text: &str, target: Target) -> (usize, usize) {
        let compiled = super::super::compile_any_target(text, target).unwrap_or_else(|e| panic!("{e}"));
        let insts: Vec<&MInst> = compiled.func.blocks.iter().flat_map(|b| &b.insts).collect();
        let count = |op: Opc| insts.iter().filter(|i| i.op == op).count();
        (count(Opc::DsLoadB128), count(Opc::DsLoadB32))
    }

    /// The reduction's reads at 16-byte aligned offsets take one
    /// `ds_load_b128` per four dwords (the LDS swizzle keeps them aligned);
    /// a partial quad, a misaligned start, a store between and gfx950 keep
    /// their `ds_load_b32`s.
    #[test]
    fn aligned_dword_loads_of_one_address_merge_in_fours() {
        assert_eq!(lds_loads(&reduction(0, 8, ""), Target::Gfx1151), (2, 0));
        assert_eq!(lds_loads(&reduction(0, 3, ""), Target::Gfx1151), (0, 3));
        assert_eq!(lds_loads(&reduction(1, 4, ""), Target::Gfx1151), (0, 4));
        let store = "        tile.smem_store_vN_f32 ( %red, %c0, %row, %x ) { elem_type = s:\"f32\", rank = i:2, vec = i:1 }\n";
        assert_eq!(lds_loads(&reduction(0, 4, store), Target::Gfx1151), (0, 4));
        assert_eq!(lds_loads(&reduction(0, 8, ""), Target::Gfx950).0, 0);
    }

    /// Four dword loads through one address, 64 KiB and more into an LDS
    /// allocation of 80 KiB, summed.
    fn far_loads(attrs: &str) -> String {
        let mut body = String::from(
            "    %lds : smem<f32, [20480]> = tile.smem_alloc (  )\n    \
             %x : f32 = memref.global_load_typed ( %F, %tid ) { align = i:4, elem_type = s:\"f32\" }\n    \
             tile.smem_store_vN_f32 ( %lds, %tid, %x ) { elem_type = s:\"f32\", rank = i:1, vec = i:1 }\n    tile.sync (  )\n",
        );
        let mut sum = String::from("%e0");
        for j in 0..4 {
            body += &format!(
                "    %k{j} : i32 = arith.constant (  ) {{ ity = s:\"i32\", value = i:{} }}\n    %i{j} : i32 = arith.add ( %tid, %k{j} )\n    \
                 %l{j} : vec<f32x1> = tile.smem_load_vN_f32 ( %lds, %i{j} ) {{ elem_type = s:\"f32\", rank = i:1, vec = i:1 }}\n    \
                 %e{j} : f32 = vector.extract ( %l{j} ) {{ index = i:0 }}\n",
                16384 + 64 * j
            );
            if j > 0 {
                body += &format!("    %s{j} : f32 = arith.fadd ( {sum}, %e{j} )\n");
                sum = format!("%s{j}");
            }
        }
        format!(
            "ckdsl.ir v1\nkernel @far {{\n  attrs {{ max_workgroup_size = i:64{attrs} }}\n  params {{\n    %F : ptr<f32,global>\n  }}\n  \
             region @entry {{\n    %tid : i32 = gpu.thread_id (  ) {{ axis = s:\"x\" }}\n{body}    \
             memref.global_store_typed ( %F, %tid, {sum} ) {{ align = i:4, elem_type = s:\"f32\" }}\n    cf.return (  )\n  }}\n}}\n"
        )
    }

    #[test]
    fn ds_rebase_adds_the_64k_part_once_per_address() {
        // The adds of an offset past 64 KiB, and the loads' offset fields.
        let far = |attrs: &str| {
            let compiled = super::super::compile_any_target(&far_loads(attrs), Target::Gfx950).unwrap_or_else(|e| panic!("{e}"));
            let insts: Vec<MInst> = compiled.func.blocks.into_iter().flat_map(|b| b.insts).collect();
            let adds = insts.iter().filter(|i| i.uses.iter().any(|u| matches!(u, Opnd::Imm(0x10000..=0x1ffff)))).count();
            let loads = insts.iter().filter(|i| i.op.flags() & F_LDS != 0 && i.defs.len() == 1);
            let mut offsets: Vec<i64> = loads.map(|i| i.imm).collect();
            offsets.sort_unstable();
            (adds, offsets)
        };
        assert_eq!(far(""), (4, vec![0, 0, 0, 0]));
        assert_eq!(far(", ds_rebase = b:true"), (1, vec![0, 256, 512, 768]));
    }

    /// Two 32x32 MFMA accumulators carried through a loop from zero vectors
    /// (one value) defined before a wait and a barrier, which come before
    /// the loop.
    fn zero_carried(attrs: &str) -> String {
        format!(
            "ckdsl.ir v1\nkernel @acc {{\n  attrs {{ max_workgroup_size = i:256{attrs} }}\n  params {{\n    %X : ptr<f32,global>\n    \
             %Y : ptr<f32,global>\n    %n : i32\n  }}\n  region @entry {{\n    %tid : i32 = gpu.thread_id (  ) {{ axis = s:\"x\" }}\n    \
             %c0 : i32 = arith.constant (  ) {{ ity = s:\"i32\", value = i:0 }}\n    \
             %c1 : i32 = arith.constant (  ) {{ ity = s:\"i32\", value = i:1 }}\n    \
             %c4 : i32 = arith.constant (  ) {{ ity = s:\"i32\", value = i:4 }}\n    \
             %z : vec<f32x16> = arith.constant_vec (  ) {{ elem = s:\"f32\", fill = f:0.0, vec = i:16 }}\n    \
             %z2 : vec<f32x16> = arith.constant_vec (  ) {{ elem = s:\"f32\", fill = f:0.0, vec = i:16 }}\n    \
             tile.s_waitcnt (  ) {{ expcnt = i:-1, lgkmcnt = i:0, vmcnt = i:-1 }}\n    \
             tile.s_barrier_bare (  )\n    \
             %r : vec<f32x16>, %r2 : vec<f32x16> = scf.for ( %c0, %n, %c1, %z, %z2 ) {{ iter_args = l:[ {{ name = s:\"%acc\", type = s:\"vec<f32x16>\" }}, \
             {{ name = s:\"%acc2\", type = s:\"vec<f32x16>\" }} ], iv = s:\"%k\", iv_type = s:\"i32\", num_iter_args = i:2, unroll = b:false }}\n      region @body {{\n    \
             %t : i32 = arith.add ( %k, %tid )\n    %o : i32 = arith.mul ( %t, %c4 )\n    \
             %x : vec<f32x4> = memref.global_load_vN ( %X, %o ) {{ align = i:16, elem_type = s:\"f32\", vec = i:4 }}\n    \
             %a : vec<f16x8> = arith.bitcast ( %x ) {{ target = s:\"vec<f16x8>\" }}\n    \
             %d : vec<f32x16> = tile.mma ( %a, %a, %acc ) {{ op_id = s:\"mfma_f32_32x32x16_f16\" }}\n    \
             %d2 : vec<f32x16> = tile.mma ( %a, %a, %acc2 ) {{ op_id = s:\"mfma_f32_32x32x16_f16\" }}\n    \
             scf.yield ( %d, %d2 ) {{ num = i:2 }}\n      }}\n    \
             %p : f32 = vector.extract ( %r ) {{ index = i:15 }}\n    %p2 : f32 = vector.extract ( %r2 ) {{ index = i:15 }}\n    \
             %s : f32 = arith.fadd ( %p, %p2 )\n    \
             memref.global_store_typed ( %Y, %tid, %s ) {{ align = i:4, elem_type = s:\"f32\" }}\n    cf.return (  )\n  }}\n}}\n"
        )
    }

    #[test]
    fn acc_init_keep_sets_the_carried_zeros_where_the_constant_is() {
        // Moves into VGPRs or AGPRs before and after the barrier.
        let moves = |attrs: &str| {
            let compiled = super::super::compile_any_target(&zero_carried(attrs), Target::Gfx950).unwrap_or_else(|e| panic!("{e}"));
            let listing = compiled.listing();
            let lines: Vec<&str> = listing.lines().map(str::trim_start).collect();
            let bar = lines.iter().position(|l| l.starts_with("s_barrier")).unwrap_or_else(|| panic!("{listing}"));
            let is_move = |l: &&&str| l.starts_with("v_mov_b32") || l.starts_with("v_accvgpr_write_b32");
            (lines[..bar].iter().filter(is_move).count(), lines[bar..].iter().filter(is_move).count(), listing)
        };
        let (before_off, after_off, off) = moves("");
        let (before_on, after_on, on) = moves(", acc_init_keep = b:true");
        assert!(before_on >= before_off + 16 && after_on + 16 <= after_off, "{off}\n{on}");
        assert_eq!(moves(", acc_init_keep = b:false").2, off);
    }

    /// An f16 read from LDS (`ds_read_u16`), its bits zero-extended to i32
    /// and stored.
    fn u16_widened(attrs: &str) -> String {
        format!(
            "ckdsl.ir v1\nkernel @zext {{\n  attrs {{ max_workgroup_size = i:64{attrs} }}\n  params {{\n    %Y : ptr<i32,global>\n  }}\n  \
             region @entry {{\n    %tid : i32 = gpu.thread_id (  ) {{ axis = s:\"x\" }}\n    \
             %lds : smem<f16, [64]> = tile.smem_alloc (  )\n    \
             %h : vec<f16x1> = tile.smem_load_vN ( %lds, %tid ) {{ elem_type = s:\"f16\", rank = i:1, vec = i:1 }}\n    \
             %e : f16 = vector.extract ( %h ) {{ index = i:0 }}\n    \
             %b : i16 = arith.bitcast ( %e ) {{ target = s:\"i16\" }}\n    \
             %w : i32 = arith.zext ( %b )\n    \
             memref.global_store_typed ( %Y, %tid, %w ) {{ align = i:4, elem_type = s:\"i32\" }}\n    cf.return (  )\n  }}\n}}\n"
        )
    }

    #[test]
    fn u16_zext_reads_the_zero_extended_lds_load_as_is() {
        let listing = |attrs: &str| super::super::compile_any_target(&u16_widened(attrs), Target::Gfx950).unwrap_or_else(|e| panic!("{e}")).listing();
        let and16 = |l: &str| l.lines().any(|x| x.trim_start().starts_with("v_and_b32") && x.contains("0xffff"));
        let (off, on) = (listing(""), listing(", u16_zext = b:true"));
        assert!(off.contains("ds_read_u16") && and16(&off), "{off}");
        assert!(on.contains("ds_read_u16") && !and16(&on), "{on}");
    }

    /// A one-wave kernel storing 1.0 at `tid` after `body` (selected for both targets).
    fn returning(body: &str) -> String {
        format!(
            "ckdsl.ir v1\nkernel @early {{\n  attrs {{ max_workgroup_size = i:64 }}\n  params {{\n    %Y : ptr<f32,global>\n    %n : i32\n    %ub : i32\n  }}\n  \
             region @entry {{\n    %tid : i32 = gpu.thread_id (  ) {{ axis = s:\"x\" }}\n    %bid : i32 = gpu.block_id (  ) {{ axis = s:\"x\" }}\n    \
             %c0 : i32 = arith.constant (  ) {{ ity = s:\"i32\", value = i:0 }}\n    %c1 : i32 = arith.constant (  ) {{ ity = s:\"i32\", value = i:1 }}\n    \
             %one : f32 = arith.constant (  ) {{ ity = s:\"f32\", value = f:1.0 }}\n{body}    \
             memref.global_store_typed ( %Y, %tid, %one ) {{ align = i:4, elem_type = s:\"f32\" }}\n    cf.return (  )\n  }}\n}}\n"
        )
    }

    fn listings(text: &str) -> Vec<String> {
        [Target::Gfx1151, Target::Gfx950]
            .into_iter()
            .map(|t| super::super::compile_any_target(text, t).unwrap_or_else(|e| panic!("{t:?}: {e}\n{text}")).listing())
            .collect()
    }

    fn count(listing: &str, mnemonic: &str) -> usize {
        listing.lines().filter(|l| l.trim_start().starts_with(mnemonic)).count()
    }

    const EARLY_IF: &str = "    %c : i1 = arith.cmp ( {cond}, %n ) { pred = s:\"ge\" }\n    scf.if ( %c )\n      region @then {\n        cf.return (  )\n      }\n";

    /// A return under a divergent `scf.if` takes the lanes it covers out of EXEC for the rest of the kernel and
    /// ends the wave when none is left; a return under a uniform one still just ends the wave.
    #[test]
    fn a_divergent_early_return_masks_the_lanes() {
        for l in listings(&returning(&EARLY_IF.replace("{cond}", "%tid"))) {
            assert_eq!((count(&l, "s_cbranch_execnz"), count(&l, "s_endpgm")), (1, 2), "{l}");
            assert!(count(&l, "s_and_not1") + count(&l, "s_andn2") >= 1, "{l}");
        }
        for l in listings(&returning(&EARLY_IF.replace("{cond}", "%bid"))) {
            assert_eq!((count(&l, "s_cbranch_execnz"), count(&l, "s_endpgm")), (0, 2), "{l}");
            assert_eq!(count(&l, "s_and_not1") + count(&l, "s_andn2"), 0, "{l}");
        }
    }

    /// The wave ends only where no lane is waiting to rejoin: once, after the outermost divergent region, however
    /// the returns nest in `scf.if` regions (either arm) and loops with per-lane bounds.
    #[test]
    fn divergent_returns_in_nested_regions_end_the_wave_once() {
        let nested_if = format!(
            "    %a : i1 = arith.cmp ( %tid, %ub ) {{ pred = s:\"lt\" }}\n    scf.if ( %a )\n      region @then {{\n{}      }}\n",
            EARLY_IF.replace("{cond}", "%tid")
        );
        let else_arm = "    %a : i1 = arith.cmp ( %tid, %n ) { pred = s:\"lt\" }\n    scf.if_else ( %a )\n      region @then {\n        %x : i32 = arith.add ( %tid, %c1 )\n      }\n      region @else {\n        cf.return (  )\n      }\n";
        let in_loop = "    scf.for ( %c0, %tid, %c1 ) { iv = s:\"%i\", iv_type = s:\"i32\" }\n      region @body {\n        %q : i1 = arith.cmp ( %i, %n ) { pred = s:\"ge\" }\n        scf.if ( %q )\n          region @then {\n            cf.return (  )\n          }\n        scf.yield (  )\n      }\n";
        for body in [nested_if.as_str(), else_arm, in_loop] {
            for l in listings(&returning(body)) {
                assert_eq!(count(&l, "s_cbranch_execnz"), 1, "{body}\n{l}");
                assert!(count(&l, "s_and_not1") + count(&l, "s_andn2") >= 1, "{body}\n{l}");
            }
        }
    }

    /// `arith.sitofp_f32` of a uniform value is uniform (read back into an SGPR), so what is computed from it
    /// (here a loop bound and a return condition: the `floor(log2(n))` idiom) stays scalar.
    #[test]
    fn uniform_int_to_float_conversion_is_uniform() {
        let body = "    %f : f32 = arith.sitofp_f32 ( %n )\n    %b : i32 = arith.bitcast ( %f ) { target = s:\"i32\" }\n    \
                    %e : i32 = arith.lshr ( %b, %c1 )\n    %c : i1 = arith.cmp ( %e, %ub ) { pred = s:\"ge\" }\n    scf.if ( %c )\n      region @then {\n        cf.return (  )\n      }\n";
        for l in listings(&returning(body)) {
            assert_eq!((count(&l, "s_cbranch_execnz"), count(&l, "s_and_not1") + count(&l, "s_andn2"), count(&l, "s_endpgm")), (0, 0, 2), "{l}");
            assert!(count(&l, "v_readfirstlane") >= 1, "{l}");
        }
    }
}

/// f16 conversions of f32 products and FMAs that `gfx9::trunc_mix` marks round once (`v_fma_mixlo_f16`), as LLVM
/// selects them: an f32 FMA followed by `v_cvt_f16_f32` rounds twice, which differs by one f16 ulp on about 1
/// element in 10^5.
#[cfg(test)]
mod f16_single_rounding_tests {
    use super::{Opc, Opnd, M_NEG2};
    use crate::target::Target;

    /// A kernel storing the f16 conversion of the f32 `%m` (computed from three f32 loads `%a`, `%b`, `%c`) with
    /// a plain store; `extra` is more IR after it.
    fn kernel(m: &str, convert: &str, extra: &str) -> String {
        format!(
            "ckdsl.ir v1\nkernel @round {{\n  attrs {{ max_workgroup_size = i:64 }}\n  params {{\n    %X : ptr<f32,global>\n    \
             %Y : ptr<f16,global>\n    %Z : ptr<f32,global>\n  }}\n  region @entry {{\n    \
             %tid : i32 = gpu.thread_id (  ) {{ axis = s:\"x\" }}\n    \
             %c64 : i32 = arith.constant (  ) {{ ity = s:\"i32\", value = i:64 }}\n    \
             %c128 : i32 = arith.constant (  ) {{ ity = s:\"i32\", value = i:128 }}\n    \
             %t1 : i32 = arith.add ( %tid, %c64 )\n    %t2 : i32 = arith.add ( %tid, %c128 )\n    \
             %a : f32 = memref.global_load_typed ( %X, %tid ) {{ align = i:4, elem_type = s:\"f32\" }}\n    \
             %b : f32 = memref.global_load_typed ( %X, %t1 ) {{ align = i:4, elem_type = s:\"f32\" }}\n    \
             %c : f32 = memref.global_load_typed ( %X, %t2 ) {{ align = i:4, elem_type = s:\"f32\" }}\n    \
             {m}\n    {convert}\n    \
             memref.global_store_typed ( %Y, %tid, %h ) {{ align = i:2, elem_type = s:\"f16\" }}\n    {extra}\n    \
             cf.return (  )\n  }}\n}}\n"
        )
    }

    fn listing(text: &str, target: Target) -> String {
        crate::rir::compile_any_target(text, target).unwrap_or_else(|e| panic!("{e}")).listing()
    }

    fn count(listing: &str, mnemonic: &str) -> usize {
        listing.lines().filter(|l| l.trim_start().starts_with(mnemonic)).count()
    }

    const TRUNC: &str = "%h : f16 = arith.trunc_f32_to_f16 ( %m )";
    const CAST: &str = "%h : f16 = arith.cast_f32_to ( %m ) { target = s:\"f16\" }";
    const FMA: &str = "%m : f32 = arith.fma ( %a, %b, %c )";
    const FMUL: &str = "%m : f32 = arith.fmul ( %a, %b )";

    #[test]
    fn an_fma_converted_to_f16_is_one_mixlo() {
        for convert in [TRUNC, CAST] {
            let l = listing(&kernel(FMA, convert, ""), Target::Gfx950);
            assert_eq!(count(&l, "v_fma_mixlo_f16"), 1, "{convert}\n{l}");
            assert_eq!((count(&l, "v_fma_f32"), count(&l, "v_cvt_f16_f32")), (0, 0), "{convert}\n{l}");
        }
    }

    #[test]
    fn a_product_converted_to_f16_is_one_mixlo_with_a_negative_zero_addend() {
        for convert in [TRUNC, CAST] {
            let text = kernel(FMUL, convert, "");
            let l = listing(&text, Target::Gfx950);
            assert_eq!(count(&l, "v_fma_mixlo_f16"), 1, "{convert}\n{l}");
            assert_eq!((count(&l, "v_mul_f32"), count(&l, "v_cvt_f16_f32")), (0, 0), "{convert}\n{l}");
            // the addend is -0.0 (0 with its negation modifier), so a negative zero product stays negative
            let c = crate::rir::compile_for(&text, Target::Gfx950).unwrap_or_else(|e| panic!("{e}"));
            let mix = c.func.blocks.iter().flat_map(|b| &b.insts).find(|i| i.op == Opc::VFmaMixloF16).expect("a mixlo");
            assert_eq!((mix.uses[2], mix.mods & M_NEG2), (Opnd::Imm(0), M_NEG2), "{l}");
        }
    }

    #[test]
    fn a_product_read_elsewhere_is_computed_again_inside_the_mixlo() {
        // LLVM does the same: the f32 product stays for its other reader, the f16 is rounded from the exact one.
        let extra = "memref.global_store_typed ( %Z, %tid, %m ) { align = i:4, elem_type = s:\"f32\" }";
        let l = listing(&kernel(FMUL, TRUNC, extra), Target::Gfx950);
        assert_eq!((count(&l, "v_mul_f32"), count(&l, "v_fma_mixlo_f16"), count(&l, "v_cvt_f16_f32")), (1, 1, 0), "{l}");
    }

    #[test]
    fn two_stored_conversions_are_left_to_the_slp_vectorizer_model() {
        // LLVM vectorizes two stored products (a multiply and `v_cvt_pk_f16_f32`): no mixlo, as before.
        let extra = "%m2 : f32 = arith.fmul ( %b, %c )\n    %h2 : f16 = arith.trunc_f32_to_f16 ( %m2 )\n    \
                     memref.global_store_typed ( %Y, %t1, %h2 ) { align = i:2, elem_type = s:\"f16\" }";
        let l = listing(&kernel(FMUL, TRUNC, extra), Target::Gfx950);
        assert_eq!(count(&l, "v_fma_mixlo_f16"), 0, "{l}");
    }

    #[test]
    fn other_f32_values_still_convert_with_cvt() {
        let l = listing(&kernel("%m : f32 = arith.fadd ( %a, %b )", TRUNC, ""), Target::Gfx950);
        assert_eq!((count(&l, "v_add_f32"), count(&l, "v_cvt_f16_f32"), count(&l, "v_fma_mixlo_f16")), (1, 1, 0), "{l}");
    }

    #[test]
    fn gfx1151_keeps_the_conversion() {
        let l = listing(&kernel(FMA, TRUNC, ""), Target::Gfx1151);
        assert_eq!(count(&l, "v_fma_mixlo_f16"), 0, "{l}");
    }
}

/// `scf.if_else` with results: each branch yields one value per result, which the join reads.
#[cfg(test)]
mod if_results_tests {
    use crate::target::Target;

    /// A one-wave kernel storing the f32 `%r` that `body` defines at `tid`. `%n` and `%ub` are kernel arguments,
    /// `%two` is 2.0, `%c0`/`%c1` are 0 and 1.
    fn storing(body: &str) -> String {
        format!(
            "ckdsl.ir v1\nkernel @ifres {{\n  attrs {{ max_workgroup_size = i:64 }}\n  params {{\n    %Y : ptr<f32,global>\n    \
             %n : i32\n    %ub : i32\n  }}\n  region @entry {{\n    \
             %tid : i32 = gpu.thread_id (  ) {{ axis = s:\"x\" }}\n    \
             %c0 : i32 = arith.constant (  ) {{ ity = s:\"i32\", value = i:0 }}\n    \
             %c1 : i32 = arith.constant (  ) {{ ity = s:\"i32\", value = i:1 }}\n    \
             %two : f32 = arith.constant (  ) {{ ity = s:\"f32\", value = f:2.0 }}\n{body}    \
             memref.global_store_typed ( %Y, %tid, %r ) {{ align = i:4, elem_type = s:\"f32\" }}\n    cf.return (  )\n  }}\n}}\n"
        )
    }

    fn listing(body: &str) -> String {
        super::super::compile_any_target(&storing(body), Target::Gfx950).unwrap_or_else(|e| panic!("{e}\n{body}")).listing()
    }

    fn rejected(body: &str) -> (&'static str, String) {
        match super::super::compile_any_target(&storing(body), Target::Gfx950) {
            Ok(_) => panic!("accepted:\n{body}"),
            Err(e) => (e.kind, e.message),
        }
    }

    fn count(listing: &str, mnemonic: &str) -> usize {
        listing.lines().filter(|l| l.trim_start().starts_with(mnemonic)).count()
    }

    /// Both arms of a uniform condition: one branch on SCC, no lane mask, and the value the taken arm yields.
    #[test]
    fn uniform_f32_if_else_branches_on_scc() {
        let body = "    %c : i1 = arith.cmp ( %n, %ub ) { pred = s:\"lt\" }\n    \
                    %r : f32 = scf.if_else ( %c )\n      region @then {\n        %a : f32 = arith.fmul ( %two, %two )\n        scf.yield ( %a )\n      }\n      \
                    region @else {\n        scf.yield ( %two )\n      }\n";
        let l = listing(body);
        assert!(count(&l, "s_cbranch_scc") >= 1, "{l}");
        assert_eq!(count(&l, "s_and_saveexec"), 0, "{l}");
    }

    /// An `scf.if_else` with an i32 result, a vector result and an f32 result: the join reads each of them.
    #[test]
    fn uniform_if_else_with_vector_and_i32_results() {
        let body = "    %c : i1 = arith.cmp ( %n, %ub ) { pred = s:\"lt\" }\n    \
                    %v : vec<f32x4>, %k : i32 = scf.if_else ( %c )\n      region @then {\n        \
                    %vt : vec<f32x4> = arith.constant_vec (  ) { elem = s:\"f32\", fill = f:1.0, vec = i:4 }\n        \
                    scf.yield ( %vt, %c1 )\n      }\n      region @else {\n        \
                    %ve : vec<f32x4> = arith.constant_vec (  ) { elem = s:\"f32\", fill = f:0.0, vec = i:4 }\n        \
                    scf.yield ( %ve, %c0 )\n      }\n    \
                    %e : f32 = vector.extract ( %v ) { index = i:2 }\n    \
                    %kf : f32 = arith.sitofp_f32 ( %k )\n    %r : f32 = arith.fadd ( %e, %kf )\n";
        let l = listing(body);
        assert!(count(&l, "s_cbranch_scc") >= 1, "{l}");
        assert_eq!(count(&l, "s_and_saveexec"), 0, "{l}");
    }

    /// A divergent condition: each result is a VGPR written under EXEC by each arm, and the else arm runs on the
    /// lanes the then arm left (`s_and_not1`/`s_andn2`). A uniform value yielded into it is copied as well.
    #[test]
    fn divergent_if_else_results_are_vgprs_written_per_arm() {
        let body = "    %c : i1 = arith.cmp ( %tid, %n ) { pred = s:\"lt\" }\n    \
                    %r : f32 = scf.if_else ( %c )\n      region @then {\n        %a : f32 = arith.fadd ( %two, %two )\n        \
                    scf.yield ( %a )\n      }\n      region @else {\n        %t : f32 = arith.sitofp_f32 ( %tid )\n        \
                    scf.yield ( %t )\n      }\n";
        let l = listing(body);
        assert!(count(&l, "s_and_saveexec") >= 1, "{l}");
        assert!(count(&l, "s_and_not1") + count(&l, "s_andn2") >= 1, "{l}");
        // Both arms write the result's VGPR (the then arm's constant add and the else arm's conversion).
        let dst = |mnemonic: &str| l.lines().find(|x| x.trim_start().starts_with(mnemonic)).and_then(|x| x.split_whitespace().nth(1).map(str::to_owned));
        assert!(dst("v_add_f32").is_some() && dst("v_add_f32") == dst("v_cvt_f32_i32"), "{l}");
    }

    /// Nested if/else: the inner result is yielded by the outer then arm (a uniform outer condition around a
    /// divergent inner one), and the outer result is the join of both.
    #[test]
    fn nested_if_else_results() {
        let body = "    %c : i1 = arith.cmp ( %n, %ub ) { pred = s:\"lt\" }\n    %d : i1 = arith.cmp ( %tid, %n ) { pred = s:\"lt\" }\n    \
                    %r : f32 = scf.if_else ( %c )\n      region @then {\n        \
                    %in : f32 = scf.if_else ( %d )\n          region @then {\n            scf.yield ( %two )\n          }\n          \
                    region @else {\n            %t : f32 = arith.sitofp_f32 ( %tid )\n            scf.yield ( %t )\n          }\n        \
                    scf.yield ( %in )\n      }\n      region @else {\n        scf.yield ( %two )\n      }\n";
        let l = listing(body);
        assert!(count(&l, "s_cbranch_scc") >= 1, "{l}");
        assert!(count(&l, "s_and_saveexec") >= 1, "{l}");
    }

    /// Results of an `scf.if_else` in a loop feed the iteration arguments of the next trip.
    #[test]
    fn if_else_results_feed_scf_for_iter_args() {
        let body = "    %c : i1 = arith.cmp ( %n, %ub ) { pred = s:\"lt\" }\n    \
                    %r : f32 = scf.for ( %c0, %ub, %c1, %two ) { iter_args = l:[ { name = s:\"%acc\", type = s:\"f32\" } ], \
                    iv = s:\"%i\", iv_type = s:\"i32\", num_iter_args = i:1 }\n      region @body {\n        \
                    %q : f32 = scf.if_else ( %c )\n          region @then {\n            %s : f32 = arith.fadd ( %acc, %two )\n            \
                    scf.yield ( %s )\n          }\n          region @else {\n            scf.yield ( %acc )\n          }\n        \
                    scf.yield ( %q )\n      }\n";
        let l = listing(body);
        assert!(count(&l, "s_cbranch_scc") >= 2, "{l}");
    }

    /// A pure op that reads an `scf.if_else` result stays in the loop body, after the join: hoisting it above the
    /// branch would read the result before it is selected.
    #[test]
    fn loop_invariant_code_does_not_hoist_past_an_if_else_join() {
        let body = "    %c : i1 = arith.cmp ( %n, %ub ) { pred = s:\"lt\" }\n    \
                    %r : f32 = scf.for ( %c0, %ub, %c1, %two ) { iter_args = l:[ { name = s:\"%acc\", type = s:\"f32\" } ], \
                    iv = s:\"%i\", iv_type = s:\"i32\", num_iter_args = i:1 }\n      region @body {\n        \
                    %q : f32 = scf.if_else ( %c )\n          region @then {\n            scf.yield ( %two )\n          }\n          \
                    region @else {\n            %z : f32 = arith.fmul ( %two, %two )\n            scf.yield ( %z )\n          }\n        \
                    %u : f32 = arith.fadd ( %q, %two )\n        %s : f32 = arith.fadd ( %acc, %u )\n        scf.yield ( %s )\n      }\n";
        listing(body);
    }

    /// A constant condition takes its branch at compile time: the results are the taken yields, no branch remains.
    #[test]
    fn constant_condition_folds_to_the_taken_yields() {
        let body = "    %c : i1 = arith.cmp ( %c1, %c1 ) { pred = s:\"eq\" }\n    \
                    %r : f32 = scf.if_else ( %c )\n      region @then {\n        %a : f32 = arith.fadd ( %two, %two )\n        \
                    scf.yield ( %a )\n      }\n      region @else {\n        scf.yield ( %two )\n      }\n";
        let l = listing(body);
        assert_eq!(count(&l, "s_cbranch"), 0, "{l}");
        assert_eq!(count(&l, "s_and_saveexec"), 0, "{l}");
    }

    /// `scf.if` takes no results: a result needs the else arm that yields it.
    #[test]
    fn scf_if_with_a_result_is_refused() {
        let body = "    %c : i1 = arith.cmp ( %n, %ub ) { pred = s:\"lt\" }\n    \
                    %r : f32 = scf.if ( %c )\n      region @then {\n        scf.yield ( %two )\n      }\n";
        let (kind, message) = rejected(body);
        assert_eq!(kind, "ROCKE_DIRECT_MALFORMED", "{message}");
    }

    /// Each branch yields the results' types and count: a mismatch in either is refused.
    #[test]
    fn if_else_yields_must_match_the_results() {
        let wrong_type = "    %c : i1 = arith.cmp ( %n, %ub ) { pred = s:\"lt\" }\n    \
                          %r : f32 = scf.if_else ( %c )\n      region @then {\n        scf.yield ( %c1 )\n      }\n      \
                          region @else {\n        scf.yield ( %two )\n      }\n";
        let wrong_count = "    %c : i1 = arith.cmp ( %n, %ub ) { pred = s:\"lt\" }\n    \
                           %r : f32 = scf.if_else ( %c )\n      region @then {\n        scf.yield ( %two, %two )\n      }\n      \
                           region @else {\n        scf.yield ( %two )\n      }\n";
        let missing = "    %c : i1 = arith.cmp ( %n, %ub ) { pred = s:\"lt\" }\n    \
                       %r : f32 = scf.if_else ( %c )\n      region @then {\n        %a : f32 = arith.fadd ( %two, %two )\n      }\n      \
                       region @else {\n        scf.yield ( %two )\n      }\n";
        for body in [wrong_type, wrong_count, missing] {
            let (kind, message) = rejected(body);
            assert_eq!(kind, "ROCKE_DIRECT_MALFORMED", "{message}");
        }
    }

    /// An i1 result under a divergent condition would need a per-lane merge of masks, which is not selected.
    #[test]
    fn divergent_i1_result_is_unsupported() {
        let body = "    %c : i1 = arith.cmp ( %tid, %n ) { pred = s:\"lt\" }\n    %d : i1 = arith.cmp ( %n, %ub ) { pred = s:\"lt\" }\n    \
                    %m : i1 = scf.if_else ( %c )\n      region @then {\n        scf.yield ( %d )\n      }\n      \
                    region @else {\n        scf.yield ( %c )\n      }\n    \
                    %t : f32 = arith.sitofp_f32 ( %tid )\n    %r : f32 = arith.select ( %m, %two, %t )\n";
        let (kind, message) = rejected(body);
        assert_eq!(kind, "ROCKE_DIRECT_UNSUPPORTED", "{message}");
    }

    /// A value yielded by an `scf.if_else` without results, or outside a branch, is refused.
    #[test]
    fn yield_with_values_outside_a_result_branch_is_refused() {
        let body = "    %c : i1 = arith.cmp ( %n, %ub ) { pred = s:\"lt\" }\n    \
                    scf.if ( %c )\n      region @then {\n        scf.yield ( %two )\n      }\n    %r : f32 = arith.fadd ( %two, %two )\n";
        let (kind, message) = rejected(body);
        assert_eq!(kind, "ROCKE_DIRECT_MALFORMED", "{message}");
    }
}

/// `scf.index_switch` on gfx950: a computed jump through a table of `s_branch` entries, one per index.
#[cfg(test)]
mod index_switch_tests {
    use crate::target::Target;

    /// A one-wave kernel storing the f32 `%r` that `body` defines at `tid`. `%n` is a uniform i32 kernel argument.
    fn kernel(body: &str) -> String {
        format!(
            "ckdsl.ir v1\nkernel @ijump {{\n  attrs {{ max_workgroup_size = i:64 }}\n  params {{\n    %Y : ptr<f32,global>\n    \
             %X : ptr<f32,global>\n    %n : i32\n  }}\n  region @entry {{\n    \
             %tid : i32 = gpu.thread_id (  ) {{ axis = s:\"x\" }}\n    \
             %c1 : i32 = arith.constant (  ) {{ ity = s:\"i32\", value = i:1 }}\n    \
             %two : f32 = arith.constant (  ) {{ ity = s:\"f32\", value = f:2.0 }}\n{body}    \
             memref.global_store_typed ( %Y, %tid, %r ) {{ align = i:4, elem_type = s:\"f32\" }}\n    cf.return (  )\n  }}\n}}\n"
        )
    }

    /// The index `index` selects `cases` regions (region i yields i + 1.0), plus a default yielding 0.0 when `default`.
    fn switch(index: &str, cases: usize, default: bool) -> String {
        // The serializer's form (`ck.dsl.ir/v1`, `ir_serialize.serialize`): attributes sorted by key, `default`
        // always present, regions labelled `case<i>` and `default`.
        let mut text = format!("    %r : f32 = scf.index_switch ( {index} ) {{ default = b:{default}, num_cases = i:{cases} }}\n");
        let regions = cases + default as usize;
        for i in 0..regions {
            let value = if i < cases { i as f32 + 1.0 } else { 0.0 };
            let label = if i < cases { format!("case{i}") } else { "default".to_string() };
            text += &format!(
                "      region @{label} {{\n        %v{i} : f32 = arith.constant (  ) {{ ity = s:\"f32\", value = f:{value:?} }}\n        scf.yield ( %v{i} )\n      }}\n"
            );
        }
        text
    }

    fn listing(text: &str) -> String {
        super::super::compile_any_target(text, Target::Gfx950).unwrap_or_else(|e| panic!("{e}\n{text}")).listing()
    }

    fn rejected(text: &str) -> (&'static str, String) {
        match super::super::compile_any_target(text, Target::Gfx950) {
            Ok(_) => panic!("accepted:\n{text}"),
            Err(e) => (e.kind, e.message),
        }
    }

    /// The `s_branch` lines right after the computed jump (listed as `JUMP_TABLE`): the table's entries.
    fn table(listing: &str) -> Vec<String> {
        let lines: Vec<&str> = listing.lines().map(str::trim_start).collect();
        let jump = lines.iter().position(|l| l.starts_with("JUMP_TABLE")).expect(listing);
        let entries = lines[jump + 1..].iter().filter(|l| !(l.starts_with("bb") && l.ends_with(':')));
        entries.take_while(|l| l.starts_with("s_branch")).map(|l| l.to_string()).collect()
    }

    const MASKED: &str = "    %m : i32 = arith.and ( %n, %c3 )\n";

    #[test]
    fn k_way_switch_is_a_jump_through_k_entries() {
        for k in [2, 4, 16] {
            let body = format!("    %c3 : i32 = arith.constant (  ) {{ ity = s:\"i32\", value = i:15 }}\n{MASKED}{}", switch("%m", k, false));
            let l = listing(&kernel(&body));
            assert_eq!(l.lines().filter(|x| x.trim_start().starts_with("JUMP_TABLE")).count(), 1, "{l}");
            assert_eq!(table(&l).len(), k, "k = {k}\n{l}");
        }
    }

    #[test]
    fn default_region_is_one_more_entry() {
        let body = format!("    %c3 : i32 = arith.constant (  ) {{ ity = s:\"i32\", value = i:15 }}\n{MASKED}{}", switch("%m", 2, true));
        let l = listing(&kernel(&body));
        assert_eq!(table(&l).len(), 3, "{l}");
    }

    #[test]
    fn index_is_clamped_to_the_table() {
        // The uniform index is bounded by the table: one s_min_u32 before the offset is formed.
        let body = format!("    %c3 : i32 = arith.constant (  ) {{ ity = s:\"i32\", value = i:15 }}\n{MASKED}{}", switch("%m", 4, false));
        let l = listing(&kernel(&body));
        let before_jump = &l[..l.find("JUMP_TABLE").expect(&l)];
        assert!(before_jump.contains("s_min_u32"), "{l}");
    }

    #[test]
    fn divergent_index_is_refused() {
        let body = format!("    %c3 : i32 = arith.constant (  ) {{ ity = s:\"i32\", value = i:3 }}\n    %k : i32 = arith.and ( %tid, %c3 )\n{}", switch("%k", 2, false));
        let (kind, message) = rejected(&kernel(&body));
        assert_eq!(kind, "ROCKE_DIRECT_UNSUPPORTED", "{message}");
        assert!(message.contains("divergent index"), "{message}");
    }

    #[test]
    fn switch_inside_a_loop_loops_back_after_the_join() {
        // Each trip selects by the (uniform) induction variable and accumulates the selected value.
        let body = format!(
            "    %c0 : i32 = arith.constant (  ) {{ ity = s:\"i32\", value = i:0 }}\n    \
             %c3 : i32 = arith.constant (  ) {{ ity = s:\"i32\", value = i:3 }}\n    \
             %z : f32 = arith.constant (  ) {{ ity = s:\"f32\", value = f:0.0 }}\n    \
             %r : f32 = scf.for ( %c0, %n, %c1, %z ) {{ iter_args = l:[ {{ name = s:\"%acc\", type = s:\"f32\" }} ], \
             iv = s:\"%i\", iv_type = s:\"i32\", num_iter_args = i:1, unroll = b:false }}\n      region @body {{\n        \
             %m : i32 = arith.and ( %i, %c3 )\n{}        %a2 : f32 = arith.fadd ( %acc, %s )\n        scf.yield ( %a2 )\n      }}\n",
            switch("%m", 4, false).replace("%r :", "%s :")
        );
        let l = listing(&kernel(&body));
        assert_eq!(table(&l).len(), 4, "{l}");
        assert!(l.contains("s_cbranch_scc") || l.contains("s_branch"), "{l}");
    }

    #[test]
    fn a_load_into_one_case_is_waited_for_after_the_join() {
        // Only case 0 has a load outstanding at the join: the merged waitcnt state must still wait before the store.
        let body = format!(
            "    %c3 : i32 = arith.constant (  ) {{ ity = s:\"i32\", value = i:3 }}\n{MASKED}    \
             %r : f32 = scf.index_switch ( %m ) {{ default = b:false, num_cases = i:2 }}\n      \
             region @case0 {{\n        %x : f32 = memref.global_load_typed ( %X, %tid ) {{ align = i:4, elem_type = s:\"f32\" }}\n        scf.yield ( %x )\n      }}\n      \
             region @case1 {{\n        scf.yield ( %two )\n      }}\n"
        );
        let l = listing(&kernel(&body));
        let jump = l.find("JUMP_TABLE").expect(&l);
        let load = l[jump..].find("global_load").map(|at| at + jump);
        assert!(load.is_some(), "{l}");
        let after_load = &l[load.unwrap()..];
        assert!(after_load.contains("s_waitcnt"), "{l}");
    }
}
