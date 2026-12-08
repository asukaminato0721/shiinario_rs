//! Static-register-mapped AArch64 + NEON template JIT compiler powered by `dynasm-rs`.
//!
//! Host register allocation (AAPCS64 — Linux, Android, macOS, Windows ARM64):
//! - Guest EAX..EDI    -> W19..W26 (X19..X26 callee-saved; upper 32 bits always zero)
//! - Guest MM0..MM7    -> D8..D15  (V8..V15 low 64 bits are callee-saved!)
//! - `&mut JitContext` -> X27 (callee-saved)
//! - `steps_remaining` -> X28 (callee-saved)
//! - Lazy flag temps   -> W14 (32-bit result for PF), W15 (`lhs ^ rhs` for AF)
//! - Scratch GPRs      -> X0..X7, X9..X13 (X18 is NEVER touched — reserved on macOS/Windows)
//! - Scratch SIMD      -> V0, V1
use super::ir::{
    BlockId, CompiledBlock, Cond, IntWidth, LoopKind, MemAddr, MicroOp, MmxSlot, Operand, REG_NONE,
    RegSlot, ShiftOp, SimdOp, Terminator,
};
use super::jit::{
    ExecBuffer, JitRegion, OFF_EFLAGS, OFF_EXIT_IP, OFF_MMX, OFF_REGS, OFF_STATUS, OFF_STEPS,
    OFF_TLB, STATUS_CONTINUE, STATUS_RETURNED, STATUS_SMC, STATUS_STEP_LIMIT,
    block_may_read_entry_flags, helper_cold, helper_read, helper_read_reg_view, helper_shift_flags,
    helper_trap, helper_write,
};
use super::memory::Width;
use super::{CF, OF, PF, RETURN, SF, ZF};
use anyhow::{Result, anyhow};
use dynasm::dynasm;
use dynasmrt::{DynamicLabel, DynasmApi, DynasmLabelApi, aarch64::Assembler};
use std::collections::HashMap;

macro_rules! asm {
    ($ops:expr; $($t:tt)*) => {
        dynasm!($ops ; .arch aarch64 ; $($t)*)
    };
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct A64Reg(u8);
impl A64Reg {
    const W0: Self = Self(0);
    const W9: Self = Self(9);

    #[inline(always)]
    const fn raw(self) -> u8 {
        self.0
    }
    #[inline(always)]
    const fn from_guest(slot: RegSlot) -> Self {
        Self(19 + slot.raw())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct A64Vec(u8);
impl A64Vec {
    const V1: Self = Self(1);

    #[inline(always)]
    const fn raw(self) -> u8 {
        self.0
    }
    #[inline(always)]
    const fn from_guest(slot: MmxSlot) -> Self {
        Self(8 + slot.index() as u8)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum A64Flags {
    /// Canonical x86 EFLAGS live in `[x27 + OFF_EFLAGS]`.
    InMemory,
    /// Last flag-setting op was `ADDS`: `N=SF, Z=ZF, C=CF, V=OF`; `w14=res`, `w15=lhs^rhs`.
    Add,
    /// Last flag-setting op was `SUBS`/`CMP`: `N=SF, Z=ZF, !C=CF, V=OF`; `w14=res`, `w15=lhs^rhs`.
    Sub,
    /// Last flag-setting op was bitwise logic/test: `N=SF, Z=ZF, CF=OF=AF=0`; `w14=res`.
    Logic,
    /// Last flag-setting op was `INC`/`DEC`: `N=SF, Z=ZF, V=OF`; `w14=res`, `w15=old^1`; CF stays in memory.
    IncDec,
}

enum SlowStub {
    Read {
        slow_label: DynamicLabel,
        done_label: DynamicLabel,
        width: Width,
        fault_ip: u32,
        dest: ReadDest,
    },
    Write {
        slow_label: DynamicLabel,
        done_label: DynamicLabel,
        width: Width,
        fault_ip: u32,
        smc_next_ip: Option<u32>,
        smc_step_refund: i32,
        src: WriteSrc,
    },
    StepLimit {
        label: DynamicLabel,
        block_ip: u32,
        step_refund: i32,
    },
    Rmw32 {
        slow_label: DynamicLabel,
        done_label: DynamicLabel,
        kind: Rmw32Kind,
        flags: bool,
        fault_ip: u32,
        smc_next_ip: u32,
        smc_step_refund: i32,
    },
}

#[derive(Clone, Copy)]
enum Rmw32Kind {
    Add(A64Reg),
    Sub(A64Reg),
    Inc,
    Dec,
}

#[derive(Clone, Copy)]
enum ReadDest {
    Gpr32(A64Reg),
    Simd32(A64Vec),
    Simd64(A64Vec),
    SimdOp64(SimdOp, A64Vec),
}

#[derive(Clone, Copy)]
enum WriteSrc {
    Gpr32(A64Reg),
    Imm32(u32),
    Simd32(A64Vec),
    Simd64(A64Vec),
}

struct RegionCompiler {
    ops: Assembler,
    epilogue: DynamicLabel,
    trampoline_io: DynamicLabel,
    trampoline_cold: DynamicLabel,
    stubs: Vec<SlowStub>,
    host_flags: A64Flags,
}
impl RegionCompiler {
    fn new() -> Result<Self> {
        let mut ops = Assembler::new()?;
        let epilogue = ops.new_dynamic_label();
        let trampoline_io = ops.new_dynamic_label();
        let trampoline_cold = ops.new_dynamic_label();
        Ok(Self {
            ops,
            epilogue,
            trampoline_io,
            trampoline_cold,
            stubs: Vec::new(),
            host_flags: A64Flags::InMemory,
        })
    }

    fn emit_mov_w(&mut self, reg: u8, imm: u32) {
        let lo = imm & 0xffff;
        let hi = (imm >> 16) & 0xffff;
        if hi == 0 {
            asm!(self.ops; movz W(reg), #lo);
        } else if lo == 0 {
            asm!(self.ops; movz W(reg), #hi, lsl #16);
        } else {
            asm!(self.ops;
                movz W(reg), #lo
                ; movk W(reg), #hi, lsl #16
            );
        }
    }

    fn emit_mov_x(&mut self, reg: u8, imm: u64) {
        let h0 = (imm & 0xffff) as u32;
        let h1 = ((imm >> 16) & 0xffff) as u32;
        let h2 = ((imm >> 32) & 0xffff) as u32;
        let h3 = ((imm >> 48) & 0xffff) as u32;
        let mut started = false;
        if h0 != 0 || (h1 == 0 && h2 == 0 && h3 == 0) {
            asm!(self.ops; movz X(reg), #h0);
            started = true;
        }
        if h1 != 0 {
            if started {
                asm!(self.ops; movk X(reg), #h1, lsl #16);
            } else {
                asm!(self.ops; movz X(reg), #h1, lsl #16);
                started = true;
            }
        }
        if h2 != 0 {
            if started {
                asm!(self.ops; movk X(reg), #h2, lsl #32);
            } else {
                asm!(self.ops; movz X(reg), #h2, lsl #32);
                started = true;
            }
        }
        if h3 != 0 {
            if started {
                asm!(self.ops; movk X(reg), #h3, lsl #48);
            } else {
                asm!(self.ops; movz X(reg), #h3, lsl #48);
            }
        }
    }

    /// Emit `W(dst) = W(src).wrapping_add(imm)` without touching NZCV or `w14`/`w15`.
    fn emit_add_w_imm(&mut self, dst: u8, src: u8, imm: u32) {
        if imm == 0 {
            if dst != src {
                asm!(self.ops; mov W(dst), W(src));
            }
        } else if imm <= 4095 {
            asm!(self.ops; add WSP(dst), WSP(src), #imm);
        } else if imm.wrapping_neg() <= 4095 {
            let neg = imm.wrapping_neg();
            asm!(self.ops; sub WSP(dst), WSP(src), #neg);
        } else {
            self.emit_mov_w(9, imm);
            asm!(self.ops; add W(dst), W(src), w9);
        }
    }

    /// Emit `W(dst) = W(src).wrapping_sub(imm)` without touching NZCV or `w14`/`w15`.
    fn emit_sub_w_imm(&mut self, dst: u8, src: u8, imm: u32) {
        self.emit_add_w_imm(dst, src, imm.wrapping_neg());
    }

    fn emit_prologue(&mut self) {
        asm!(self.ops;
            stp x29, x30, [sp, #-160]!
            ; mov x29, sp
            ; stp x19, x20, [sp, #16]
            ; stp x21, x22, [sp, #32]
            ; stp x23, x24, [sp, #48]
            ; stp x25, x26, [sp, #64]
            ; stp x27, x28, [sp, #80]
            ; stp d8, d9, [sp, #96]
            ; stp d10, d11, [sp, #112]
            ; stp d12, d13, [sp, #128]
            ; stp d14, d15, [sp, #144]
            ; mov x27, x0
        );
        for i in 0..8u8 {
            let off = (OFF_REGS + i32::from(i) * 4) as u32;
            asm!(self.ops; ldr W(19 + i), [x27, off]);
        }
        for i in 0..8u8 {
            let off = (OFF_MMX + i32::from(i) * 8) as u32;
            asm!(self.ops; ldr D(8 + i), [x27, off]);
        }
        let off_steps = OFF_STEPS as u32;
        asm!(self.ops; ldr x28, [x27, off_steps]);
    }

    fn emit_epilogue_and_trampolines(&mut self) {
        // --- Shared Epilogue ---
        asm!(self.ops; =>self.epilogue);
        for i in 0..8u8 {
            let off = (OFF_REGS + i32::from(i) * 4) as u32;
            asm!(self.ops; str W(19 + i), [x27, off]);
        }
        for i in 0..8u8 {
            let off = (OFF_MMX + i32::from(i) * 8) as u32;
            asm!(self.ops; str D(8 + i), [x27, off]);
        }
        let off_steps = OFF_STEPS as u32;
        asm!(self.ops;
            str x28, [x27, off_steps]
            ; ldp d14, d15, [sp, #144]
            ; ldp d12, d13, [sp, #128]
            ; ldp d10, d11, [sp, #112]
            ; ldp d8, d9, [sp, #96]
            ; ldp x27, x28, [sp, #80]
            ; ldp x25, x26, [sp, #64]
            ; ldp x23, x24, [sp, #48]
            ; ldp x21, x22, [sp, #32]
            ; ldp x19, x20, [sp, #16]
            ; ldp x29, x30, [sp], #160
            ; ret
        );

        // --- Shared IO Trampoline ---
        // Input: X9 = helper_fn, X1 = arg1, X2 = arg2, X3 = arg3.
        // All guest GPRs (X19..X26), MMX regs (D8..D15), CTX (X27), and STEPS (X28)
        // are AAPCS64 callee-saved, so no guest register spilling is needed!
        asm!(self.ops;
            =>self.trampoline_io
            ; str x30, [sp, #-16]!
            ; mov x0, x27
            ; blr x9
            ; ldr x30, [sp], #16
            ; ret
        );

        // --- Shared Cold Trampoline ---
        // Syncs all 8 guest GPRs, 8 MMX regs, and STEPS around helper(CTX, arg1, arg2, arg3).
        asm!(self.ops;
            =>self.trampoline_cold
            ; str x30, [sp, #-16]!
        );
        for i in 0..8u8 {
            let off = (OFF_REGS + i32::from(i) * 4) as u32;
            asm!(self.ops; str W(19 + i), [x27, off]);
        }
        for i in 0..8u8 {
            let off = (OFF_MMX + i32::from(i) * 8) as u32;
            asm!(self.ops; str D(8 + i), [x27, off]);
        }
        asm!(self.ops;
            str x28, [x27, off_steps]
            ; mov x0, x27
            ; blr x9
        );
        for i in 0..8u8 {
            let off = (OFF_REGS + i32::from(i) * 4) as u32;
            asm!(self.ops; ldr W(19 + i), [x27, off]);
        }
        for i in 0..8u8 {
            let off = (OFF_MMX + i32::from(i) * 8) as u32;
            asm!(self.ops; ldr D(8 + i), [x27, off]);
        }
        asm!(self.ops;
            ldr x28, [x27, off_steps]
            ; ldr x30, [sp], #16
            ; ret
        );
    }

    /// Materialize exact x86 EFLAGS (`CF | PF | AF | ZF | SF | OF`) into `[x27 + OFF_EFLAGS]`.
    fn flush_flags(&mut self) {
        let mode = self.host_flags;
        if mode == A64Flags::InMemory {
            return;
        }
        let off_eflags = OFF_EFLAGS as u32;
        // Start with ZF (bit 6) and SF (bit 7) from hardware NZCV.
        asm!(self.ops;
            cset w9, eq
            ; lsl w9, w9, #6
            ; cset w10, mi
            ; orr w9, w9, w10, lsl #7
        );
        match mode {
            A64Flags::Add => {
                asm!(self.ops;
                    cset w10, cs
                    ; orr w9, w9, w10
                    ; cset w10, vs
                    ; orr w9, w9, w10, lsl #11
                    ; eor w10, w15, w14
                    ; and w10, w10, #0x10
                    ; orr w9, w9, w10
                );
            }
            A64Flags::Sub => {
                // On AArch64 SUBS/CMP, C=1 means NO borrow -> x86 CF = !C (`cc`).
                asm!(self.ops;
                    cset w10, cc
                    ; orr w9, w9, w10
                    ; cset w10, vs
                    ; orr w9, w9, w10, lsl #11
                    ; eor w10, w15, w14
                    ; and w10, w10, #0x10
                    ; orr w9, w9, w10
                );
            }
            A64Flags::IncDec => {
                // Preserve existing CF from `[x27 + OFF_EFLAGS]`.
                asm!(self.ops;
                    cset w10, vs
                    ; orr w9, w9, w10, lsl #11
                    ; ldr w10, [x27, off_eflags]
                    ; and w10, w10, #1
                    ; orr w9, w9, w10
                    ; eor w10, w15, w14
                    ; and w10, w10, #0x10
                    ; orr w9, w9, w10
                );
            }
            A64Flags::Logic => {
                // CF = OF = AF = 0.
            }
            A64Flags::InMemory => unreachable!(),
        }
        // Compute even parity PF (bit 2) of low byte of `w14`.
        asm!(self.ops;
            and w10, w14, #0xff
            ; eor w10, w10, w10, lsr #4
            ; eor w10, w10, w10, lsr #2
            ; eor w10, w10, w10, lsr #1
            ; mvn w10, w10
            ; and w10, w10, #1
            ; orr w9, w9, w10, lsl #2
            ; str w9, [x27, off_eflags]
        );
        self.host_flags = A64Flags::InMemory;
    }

    /// Evaluate guest 32-bit `MemAddr` into `dst` (zero-extended) WITHOUT clobbering NZCV or `w14`/`w15`.
    fn emit_eval_addr(&mut self, dst: A64Reg, addr: MemAddr) {
        let d = dst.raw();
        let base = addr.base_raw();
        let index = addr.index_raw();
        let disp = addr.displacement_raw();
        let shift = addr.scale_shift_raw();
        match (base != REG_NONE, index != REG_NONE) {
            (false, false) => self.emit_mov_w(d, disp),
            (true, false) => {
                let b = 19 + base;
                self.emit_add_w_imm(d, b, disp);
            }
            (false, true) => {
                let idx = 19 + index;
                if shift == 0 {
                    self.emit_add_w_imm(d, idx, disp);
                } else {
                    let s = u32::from(shift);
                    asm!(self.ops; lsl W(d), W(idx), s);
                    if disp != 0 {
                        self.emit_add_w_imm(d, d, disp);
                    }
                }
            }
            (true, true) => {
                let b = 19 + base;
                let idx = 19 + index;
                let s = u32::from(shift);
                asm!(self.ops; add W(d), W(b), W(idx), lsl s);
                if disp != 0 {
                    self.emit_add_w_imm(d, d, disp);
                }
            }
        }
    }

    /// Direct-mapped software TLB probe.
    /// Precondition: `self.host_flags == A64Flags::InMemory`, guest addr in `w0` (zero-extended in `x0`).
    /// Fast path postcondition: `x10 = entry.host_ptr`, `x1 = offset` (zero-extended u32).
    /// Slow path (`slow_label`): guest addr is STILL intact in `w0`.
    fn emit_tlb_probe_clean(&mut self, width: Width, for_write: bool, slow_label: DynamicLabel) {
        debug_assert!(self.host_flags == A64Flags::InMemory);
        let width_bytes = width.bytes() as u32;
        let off_tlb = OFF_TLB as u32;
        self.emit_mov_w(12, 0x9e37_79b9);
        asm!(self.ops;
            lsr w11, w0, #12
            ; mul w12, w11, w12
            ; lsr w12, w12, #24
            ; ldr x10, [x27, off_tlb]
            ; add x10, x10, x12, lsl #5
            ; ldr w12, [x10]
            ; cmp w12, w11
            ; b.ne =>slow_label
        );
        if for_write {
            asm!(self.ops;
                ldr w12, [x10, #4]
                ; cbz w12, =>slow_label
            );
        }
        asm!(self.ops;
            ldr w12, [x10, #8]
            ; sub w1, w0, w12
            ; add x11, x1, width_bytes
            ; ldr w12, [x10, #12]
            ; cmp x11, x12
            ; b.hi =>slow_label
            ; ldr x10, [x10, #16]
        );
    }

    /// Emit direct hardware branch when `self.host_flags` can evaluate `cond` without flushing.
    fn try_emit_direct_hw_jcc(&mut self, cond: Cond, target: DynamicLabel) -> bool {
        let mode = self.host_flags;
        if mode == A64Flags::InMemory || matches!(cond, Cond::P | Cond::Np | Cond::Ecxz | Cond::Cxz)
        {
            return false;
        }
        match cond {
            Cond::E => asm!(self.ops; b.eq =>target),
            Cond::Ne => asm!(self.ops; b.ne =>target),
            Cond::S => asm!(self.ops; b.mi =>target),
            Cond::Ns => asm!(self.ops; b.pl =>target),
            Cond::O => {
                if mode == A64Flags::Logic {
                    return false;
                }
                asm!(self.ops; b.vs =>target);
            }
            Cond::No => {
                if mode == A64Flags::Logic {
                    return false;
                }
                asm!(self.ops; b.vc =>target);
            }
            Cond::L => {
                if mode == A64Flags::Logic {
                    // Logic clears OF=0, so SF!=OF <=> SF==1 (`mi`).
                    asm!(self.ops; b.mi =>target);
                } else {
                    asm!(self.ops; b.lt =>target);
                }
            }
            Cond::Ge => {
                if mode == A64Flags::Logic {
                    asm!(self.ops; b.pl =>target);
                } else {
                    asm!(self.ops; b.ge =>target);
                }
            }
            Cond::Le => {
                if mode == A64Flags::Logic {
                    return false;
                }
                asm!(self.ops; b.le =>target);
            }
            Cond::G => {
                if mode == A64Flags::Logic {
                    return false;
                }
                asm!(self.ops; b.gt =>target);
            }
            Cond::B => match mode {
                A64Flags::Add => asm!(self.ops; b.cs =>target),
                A64Flags::Sub => asm!(self.ops; b.cc =>target),
                A64Flags::Logic | A64Flags::IncDec | A64Flags::InMemory => return false,
            },
            Cond::Ae => match mode {
                A64Flags::Add => asm!(self.ops; b.cc =>target),
                A64Flags::Sub => asm!(self.ops; b.cs =>target),
                A64Flags::Logic | A64Flags::IncDec | A64Flags::InMemory => return false,
            },
            Cond::Be => match mode {
                A64Flags::Sub => asm!(self.ops; b.ls =>target),
                A64Flags::Add | A64Flags::Logic | A64Flags::IncDec | A64Flags::InMemory => {
                    return false;
                }
            },
            Cond::A => match mode {
                A64Flags::Sub => asm!(self.ops; b.hi =>target),
                A64Flags::Add | A64Flags::Logic | A64Flags::IncDec | A64Flags::InMemory => {
                    return false;
                }
            },
            Cond::P | Cond::Np | Cond::Ecxz | Cond::Cxz => unreachable!(),
        }
        true
    }

    /// Branch to `target` by testing canonical x86 EFLAGS in `[x27 + OFF_EFLAGS]`.
    fn emit_mem_flags_jcc(&mut self, cond: Cond, target: DynamicLabel) {
        debug_assert!(self.host_flags == A64Flags::InMemory);
        let off_eflags = OFF_EFLAGS as u32;
        asm!(self.ops; ldr w9, [x27, off_eflags]);
        match cond {
            Cond::E => asm!(self.ops; tst w9, ZF ; b.ne =>target),
            Cond::Ne => asm!(self.ops; tst w9, ZF ; b.eq =>target),
            Cond::B => asm!(self.ops; tst w9, CF ; b.ne =>target),
            Cond::Ae => asm!(self.ops; tst w9, CF ; b.eq =>target),
            Cond::S => asm!(self.ops; tst w9, SF ; b.ne =>target),
            Cond::Ns => asm!(self.ops; tst w9, SF ; b.eq =>target),
            Cond::O => asm!(self.ops; tst w9, OF ; b.ne =>target),
            Cond::No => asm!(self.ops; tst w9, OF ; b.eq =>target),
            Cond::P => asm!(self.ops; tst w9, PF ; b.ne =>target),
            Cond::Np => asm!(self.ops; tst w9, PF ; b.eq =>target),
            Cond::Be => {
                self.emit_mov_w(10, CF | ZF);
                asm!(self.ops; tst w9, w10 ; b.ne =>target);
            }
            Cond::A => {
                self.emit_mov_w(10, CF | ZF);
                asm!(self.ops; tst w9, w10 ; b.eq =>target);
            }
            Cond::L => asm!(self.ops;
                ubfx w10, w9, #7, #1
                ; ubfx w11, w9, #11, #1
                ; cmp w10, w11
                ; b.ne =>target
            ),
            Cond::Ge => asm!(self.ops;
                ubfx w10, w9, #7, #1
                ; ubfx w11, w9, #11, #1
                ; cmp w10, w11
                ; b.eq =>target
            ),
            Cond::Le => asm!(self.ops;
                ubfx w10, w9, #7, #1
                ; eor w10, w10, w9, lsr #11
                ; orr w10, w10, w9, lsr #6
                ; tst w10, #1
                ; b.ne =>target
            ),
            Cond::G => asm!(self.ops;
                ubfx w10, w9, #7, #1
                ; eor w10, w10, w9, lsr #11
                ; orr w10, w10, w9, lsr #6
                ; tst w10, #1
                ; b.eq =>target
            ),
            Cond::Ecxz | Cond::Cxz => unreachable!("non-flag branch condition"),
        }
    }

    fn emit_simd_rr(&mut self, op: SimdOp, dst: A64Vec, src: A64Vec) {
        use SimdOp::*;
        let d = dst.raw();
        let s = src.raw();
        match op {
            Pxor => asm!(self.ops; eor V(d).b8, V(d).b8, V(s).b8),
            Por => asm!(self.ops; orr V(d).b8, V(d).b8, V(s).b8),
            Pand => asm!(self.ops; and V(d).b8, V(d).b8, V(s).b8),
            // MMX `pandn dst, src` computes `(!dst) & src` == ARM `bic dst, src, dst`.
            Pandn => asm!(self.ops; bic V(d).b8, V(s).b8, V(d).b8),
            Paddb => asm!(self.ops; add V(d).b8, V(d).b8, V(s).b8),
            Paddw => asm!(self.ops; add V(d).h4, V(d).h4, V(s).h4),
            Paddd => asm!(self.ops; add V(d).s2, V(d).s2, V(s).s2),
            Psubb => asm!(self.ops; sub V(d).b8, V(d).b8, V(s).b8),
            Psubw => asm!(self.ops; sub V(d).h4, V(d).h4, V(s).h4),
            Psubd => asm!(self.ops; sub V(d).s2, V(d).s2, V(s).s2),
            Pmullw => asm!(self.ops; mul V(d).h4, V(d).h4, V(s).h4),
            Pmulhw => asm!(self.ops;
                smull v0.s4, V(d).h4, V(s).h4
                ; shrn V(d).h4, v0.s4, #16
            ),
            Pmulhuw => asm!(self.ops;
                umull v0.s4, V(d).h4, V(s).h4
                ; shrn V(d).h4, v0.s4, #16
            ),
            Punpcklbw => asm!(self.ops; zip1 V(d).b8, V(d).b8, V(s).b8),
            Punpcklwd => asm!(self.ops; zip1 V(d).h4, V(d).h4, V(s).h4),
            Punpckldq => asm!(self.ops; zip1 V(d).s2, V(d).s2, V(s).s2),
            Punpckhbw => asm!(self.ops; zip2 V(d).b8, V(d).b8, V(s).b8),
            Punpckhwd => asm!(self.ops; zip2 V(d).h4, V(d).h4, V(s).h4),
            Punpckhdq => asm!(self.ops; zip2 V(d).s2, V(d).s2, V(s).s2),
            Packuswb => asm!(self.ops;
                mov v0.d[0], V(d).d[0]
                ; mov v0.d[1], V(s).d[0]
                ; sqxtun V(d).b8, v0.h8
            ),
            Packsswb => asm!(self.ops;
                mov v0.d[0], V(d).d[0]
                ; mov v0.d[1], V(s).d[0]
                ; sqxtn V(d).b8, v0.h8
            ),
            Packssdw => asm!(self.ops;
                mov v0.d[0], V(d).d[0]
                ; mov v0.d[1], V(s).d[0]
                ; sqxtn V(d).h4, v0.s4
            ),
            Psrlw | Psrld | Psllw | Pslld => {
                self.flush_flags();
                let limit = if matches!(op, Psrlw | Psllw) { 16u32 } else { 32u32 };
                let zero_lbl = self.ops.new_dynamic_label();
                let done_lbl = self.ops.new_dynamic_label();
                asm!(self.ops;
                    fmov x9, D(s)
                    ; cmp x9, limit
                    ; b.hs =>zero_lbl
                );
                match op {
                    Psrlw => asm!(self.ops;
                        neg w9, w9
                        ; dup v0.h4, w9
                        ; ushl V(d).h4, V(d).h4, v0.h4
                    ),
                    Psrld => asm!(self.ops;
                        neg w9, w9
                        ; dup v0.s2, w9
                        ; ushl V(d).s2, V(d).s2, v0.s2
                    ),
                    Psllw => asm!(self.ops;
                        dup v0.h4, w9
                        ; ushl V(d).h4, V(d).h4, v0.h4
                    ),
                    Pslld => asm!(self.ops;
                        dup v0.s2, w9
                        ; ushl V(d).s2, V(d).s2, v0.s2
                    ),
                    _ => unreachable!(),
                }
                asm!(self.ops;
                    b =>done_lbl
                    ; =>zero_lbl
                    ; movi D(d), #0
                    ; =>done_lbl
                );
            }
            Psrlq => {
                self.flush_flags();
                asm!(self.ops;
                    fmov x9, D(s)
                    ; fmov x10, D(d)
                    ; lsr x11, x10, x9
                    ; cmp x9, #64
                    ; csel x10, xzr, x11, hs
                    ; fmov D(d), x10
                );
            }
            Psllq => {
                self.flush_flags();
                asm!(self.ops;
                    fmov x9, D(s)
                    ; fmov x10, D(d)
                    ; lsl x11, x10, x9
                    ; cmp x9, #64
                    ; csel x10, xzr, x11, hs
                    ; fmov D(d), x10
                );
            }
            Psraw => {
                self.flush_flags();
                asm!(self.ops;
                    fmov x9, D(s)
                    ; movz x10, #15
                    ; cmp x9, x10
                    ; csel x9, x10, x9, hi
                    ; neg w9, w9
                    ; dup v0.h4, w9
                    ; sshl V(d).h4, V(d).h4, v0.h4
                );
            }
            Psrad => {
                self.flush_flags();
                asm!(self.ops;
                    fmov x9, D(s)
                    ; movz x10, #31
                    ; cmp x9, x10
                    ; csel x9, x10, x9, hi
                    ; neg w9, w9
                    ; dup v0.s2, w9
                    ; sshl V(d).s2, V(d).s2, v0.s2
                );
            }
        }
    }

    fn emit_simd_imm(&mut self, op: SimdOp, dst: A64Vec, imm: u8) {
        use SimdOp::*;
        let d = dst.raw();
        let c = u32::from(imm);
        match op {
            Psrlw => {
                if c >= 16 {
                    asm!(self.ops; movi D(d), #0);
                } else if c > 0 {
                    asm!(self.ops; ushr V(d).h4, V(d).h4, c);
                }
            }
            Psrld => {
                if c >= 32 {
                    asm!(self.ops; movi D(d), #0);
                } else if c > 0 {
                    asm!(self.ops; ushr V(d).s2, V(d).s2, c);
                }
            }
            Psrlq => {
                if c >= 64 {
                    asm!(self.ops; movi D(d), #0);
                } else if c > 0 {
                    asm!(self.ops; ushr D(d), D(d), c);
                }
            }
            Psllw => {
                if c >= 16 {
                    asm!(self.ops; movi D(d), #0);
                } else if c > 0 {
                    asm!(self.ops; shl V(d).h4, V(d).h4, c);
                }
            }
            Pslld => {
                if c >= 32 {
                    asm!(self.ops; movi D(d), #0);
                } else if c > 0 {
                    asm!(self.ops; shl V(d).s2, V(d).s2, c);
                }
            }
            Psllq => {
                if c >= 64 {
                    asm!(self.ops; movi D(d), #0);
                } else if c > 0 {
                    asm!(self.ops; shl D(d), D(d), c);
                }
            }
            Psraw => {
                if c > 0 {
                    let clamped = c.min(15);
                    asm!(self.ops; sshr V(d).h4, V(d).h4, clamped);
                }
            }
            Psrad => {
                if c > 0 {
                    let clamped = c.min(31);
                    asm!(self.ops; sshr V(d).s2, V(d).s2, clamped);
                }
            }
            _ => {
                self.emit_mov_w(9, c);
                asm!(self.ops; fmov d1, x9);
                self.emit_simd_rr(op, dst, A64Vec::V1);
            }
        }
    }

    fn emit_mem_read(
        &mut self,
        addr: MemAddr,
        width: Width,
        fault_ip: u32,
        dest: ReadDest,
    ) {
        let slow = self.ops.new_dynamic_label();
        let done = self.ops.new_dynamic_label();
        self.flush_flags();
        self.emit_eval_addr(A64Reg::W0, addr);
        self.emit_tlb_probe_clean(width, false, slow);
        match (width, dest) {
            (Width::Byte, ReadDest::Gpr32(dst)) => {
                asm!(self.ops; ldrb W(dst.raw()), [x10, x1]);
            }
            (Width::Word, ReadDest::Gpr32(dst)) => {
                asm!(self.ops; ldrh W(dst.raw()), [x10, x1]);
            }
            (Width::Dword, ReadDest::Gpr32(dst)) => {
                asm!(self.ops; ldr W(dst.raw()), [x10, x1]);
            }
            (Width::Dword, ReadDest::Simd32(dst)) => {
                // `ldr S(d)` zeroes upper 96 bits -> exact match for `movd mm, m32`.
                asm!(self.ops; ldr S(dst.raw()), [x10, x1]);
            }
            (Width::Qword, ReadDest::Simd64(dst)) => {
                asm!(self.ops; ldr D(dst.raw()), [x10, x1]);
            }
            (Width::Qword, ReadDest::SimdOp64(op, dst)) => {
                asm!(self.ops; ldr d1, [x10, x1]);
                self.emit_simd_rr(op, dst, A64Vec::V1);
            }
            _ => unreachable!("matched width/dest"),
        }
        asm!(self.ops; =>done);
        self.stubs.push(SlowStub::Read {
            slow_label: slow,
            done_label: done,
            width,
            fault_ip,
            dest,
        });
    }

    fn emit_mem_write(
        &mut self,
        addr: MemAddr,
        width: Width,
        fault_ip: u32,
        smc_next_ip: Option<u32>,
        smc_step_refund: i32,
        src: WriteSrc,
    ) {
        let slow = self.ops.new_dynamic_label();
        let done = self.ops.new_dynamic_label();
        self.flush_flags();
        self.emit_eval_addr(A64Reg::W0, addr);
        self.emit_tlb_probe_clean(width, true, slow);
        match (width, src) {
            (Width::Dword, WriteSrc::Gpr32(reg)) => {
                asm!(self.ops; str W(reg.raw()), [x10, x1]);
            }
            (Width::Dword, WriteSrc::Imm32(imm)) => {
                self.emit_mov_w(9, imm);
                asm!(self.ops; str w9, [x10, x1]);
            }
            (Width::Dword, WriteSrc::Simd32(vec)) => {
                asm!(self.ops; str S(vec.raw()), [x10, x1]);
            }
            (Width::Qword, WriteSrc::Simd64(vec)) => {
                asm!(self.ops; str D(vec.raw()), [x10, x1]);
            }
            (Width::Byte, WriteSrc::Gpr32(reg)) => {
                asm!(self.ops; strb W(reg.raw()), [x10, x1]);
            }
            (Width::Word, WriteSrc::Gpr32(reg)) => {
                asm!(self.ops; strh W(reg.raw()), [x10, x1]);
            }
            _ => unreachable!("matched width/src"),
        }
        asm!(self.ops; =>done);
        self.stubs.push(SlowStub::Write {
            slow_label: slow,
            done_label: done,
            width,
            fault_ip,
            smc_next_ip,
            smc_step_refund,
            src,
        });
    }

    fn emit_mem_rmw32(
        &mut self,
        addr: MemAddr,
        kind: Rmw32Kind,
        flags: bool,
        fault_ip: u32,
        smc_next_ip: u32,
        smc_step_refund: i32,
    ) {
        let slow = self.ops.new_dynamic_label();
        let done = self.ops.new_dynamic_label();
        self.flush_flags();
        self.emit_eval_addr(A64Reg::W0, addr);
        self.emit_tlb_probe_clean(Width::Dword, true, slow);
        asm!(self.ops; ldr w9, [x10, x1]);
        match kind {
            Rmw32Kind::Add(src) => {
                let s = src.raw();
                if flags {
                    asm!(self.ops;
                        eor w15, w9, W(s)
                        ; adds w9, w9, W(s)
                        ; mov w14, w9
                    );
                    self.host_flags = A64Flags::Add;
                } else {
                    asm!(self.ops; add w9, w9, W(s));
                }
            }
            Rmw32Kind::Sub(src) => {
                let s = src.raw();
                if flags {
                    asm!(self.ops;
                        eor w15, w9, W(s)
                        ; subs w9, w9, W(s)
                        ; mov w14, w9
                    );
                    self.host_flags = A64Flags::Sub;
                } else {
                    asm!(self.ops; sub w9, w9, W(s));
                }
            }
            Rmw32Kind::Inc => {
                if flags {
                    asm!(self.ops;
                        eor w15, w9, #1
                        ; adds w9, w9, #1
                        ; mov w14, w9
                    );
                    self.host_flags = A64Flags::IncDec;
                } else {
                    asm!(self.ops; add w9, w9, #1);
                }
            }
            Rmw32Kind::Dec => {
                if flags {
                    asm!(self.ops;
                        eor w15, w9, #1
                        ; subs w9, w9, #1
                        ; mov w14, w9
                    );
                    self.host_flags = A64Flags::IncDec;
                } else {
                    asm!(self.ops; sub w9, w9, #1);
                }
            }
        }
        asm!(self.ops; str w9, [x10, x1]);
        // Keep fast and slow paths identical at `done`: always leave flags in memory.
        self.flush_flags();
        asm!(self.ops; =>done);
        self.stubs.push(SlowStub::Rmw32 {
            slow_label: slow,
            done_label: done,
            kind,
            flags,
            fault_ip,
            smc_next_ip,
            smc_step_refund,
        });
    }

    fn emit_micro(
        &mut self,
        op: MicroOp,
        fault_ip: u32,
        next_ip: u32,
        smc_step_refund: i32,
        cold_base: usize,
    ) {
        match op {
            MicroOp::Nop => {}
            MicroOp::MovR32R32 { dst, src } => {
                let (d, s) = (A64Reg::from_guest(dst).raw(), A64Reg::from_guest(src).raw());
                asm!(self.ops; mov W(d), W(s));
            }
            MicroOp::MovR32Imm { dst, imm } => {
                self.emit_mov_w(A64Reg::from_guest(dst).raw(), imm);
            }
            MicroOp::MovR32Mem32 { dst, addr } => {
                self.emit_mem_read(
                    addr,
                    Width::Dword,
                    fault_ip,
                    ReadDest::Gpr32(A64Reg::from_guest(dst)),
                );
            }
            MicroOp::MovMem32R32 { addr, src } => {
                self.emit_mem_write(
                    addr,
                    Width::Dword,
                    fault_ip,
                    Some(next_ip),
                    smc_step_refund,
                    WriteSrc::Gpr32(A64Reg::from_guest(src)),
                );
            }
            MicroOp::MovMem32Imm { addr, imm } => {
                self.emit_mem_write(
                    addr,
                    Width::Dword,
                    fault_ip,
                    Some(next_ip),
                    smc_step_refund,
                    WriteSrc::Imm32(imm),
                );
            }
            MicroOp::MovzxR32Mem8 { dst, addr } => {
                self.emit_mem_read(
                    addr,
                    Width::Byte,
                    fault_ip,
                    ReadDest::Gpr32(A64Reg::from_guest(dst)),
                );
            }
            MicroOp::MovzxR32Mem16 { dst, addr } => {
                self.emit_mem_read(
                    addr,
                    Width::Word,
                    fault_ip,
                    ReadDest::Gpr32(A64Reg::from_guest(dst)),
                );
            }
            MicroOp::Lea32 { dst, addr } => {
                self.emit_eval_addr(A64Reg::from_guest(dst), addr);
            }
            MicroOp::PushR32(src) => {
                let esp = A64Reg::from_guest(RegSlot::ESP).raw();
                asm!(self.ops; sub WSP(esp), WSP(esp), #4);
                let esp_addr = MemAddr::new(Some(RegSlot::ESP), None, 1, 0).unwrap();
                self.emit_mem_write(
                    esp_addr,
                    Width::Dword,
                    fault_ip,
                    Some(next_ip),
                    smc_step_refund,
                    WriteSrc::Gpr32(A64Reg::from_guest(src)),
                );
            }
            MicroOp::PopR32(dst) => {
                let esp_addr = MemAddr::new(Some(RegSlot::ESP), None, 1, 0).unwrap();
                self.emit_mem_read(
                    esp_addr,
                    Width::Dword,
                    fault_ip,
                    ReadDest::Gpr32(A64Reg::W9),
                );
                let esp = A64Reg::from_guest(RegSlot::ESP).raw();
                let d = A64Reg::from_guest(dst).raw();
                asm!(self.ops;
                    add WSP(esp), WSP(esp), #4
                    ; mov W(d), w9
                );
            }
            MicroOp::MovdMmR32 { dst, src } => {
                let (d, s) = (A64Vec::from_guest(dst).raw(), A64Reg::from_guest(src).raw());
                // `fmov S(d), W(s)` zero-extends into upper 96 bits of V(d)!
                asm!(self.ops; fmov S(d), W(s));
            }
            MicroOp::MovdR32Mm { dst, src } => {
                let (d, s) = (A64Reg::from_guest(dst).raw(), A64Vec::from_guest(src).raw());
                asm!(self.ops; fmov W(d), S(s));
            }
            MicroOp::MovdMmMem32 { dst, addr } => {
                self.emit_mem_read(
                    addr,
                    Width::Dword,
                    fault_ip,
                    ReadDest::Simd32(A64Vec::from_guest(dst)),
                );
            }
            MicroOp::MovdMem32Mm { addr, src } => {
                self.emit_mem_write(
                    addr,
                    Width::Dword,
                    fault_ip,
                    Some(next_ip),
                    smc_step_refund,
                    WriteSrc::Simd32(A64Vec::from_guest(src)),
                );
            }
            MicroOp::MovqMmMm { dst, src } => {
                let (d, s) = (A64Vec::from_guest(dst).raw(), A64Vec::from_guest(src).raw());
                asm!(self.ops; fmov D(d), D(s));
            }
            MicroOp::MovqMmMem64 { dst, addr } => {
                self.emit_mem_read(
                    addr,
                    Width::Qword,
                    fault_ip,
                    ReadDest::Simd64(A64Vec::from_guest(dst)),
                );
            }
            MicroOp::MovqMem64Mm { addr, src } => {
                self.emit_mem_write(
                    addr,
                    Width::Qword,
                    fault_ip,
                    Some(next_ip),
                    smc_step_refund,
                    WriteSrc::Simd64(A64Vec::from_guest(src)),
                );
            }
            MicroOp::SimdMmMm { op, dst, src } => {
                self.emit_simd_rr(op, A64Vec::from_guest(dst), A64Vec::from_guest(src));
            }
            MicroOp::SimdMmMem { op, dst, addr } => {
                self.emit_mem_read(
                    addr,
                    Width::Qword,
                    fault_ip,
                    ReadDest::SimdOp64(op, A64Vec::from_guest(dst)),
                );
            }
            MicroOp::SimdMmImm { op, dst, imm } => {
                self.emit_simd_imm(op, A64Vec::from_guest(dst), imm);
            }
            MicroOp::AddR32R32 { dst, src, flags } => {
                let (d, s) = (A64Reg::from_guest(dst).raw(), A64Reg::from_guest(src).raw());
                if flags {
                    asm!(self.ops;
                        eor w15, W(d), W(s)
                        ; adds W(d), W(d), W(s)
                        ; mov w14, W(d)
                    );
                    self.host_flags = A64Flags::Add;
                } else {
                    asm!(self.ops; add W(d), W(d), W(s));
                }
            }
            MicroOp::AddR32Imm { dst, imm, flags } => {
                let d = A64Reg::from_guest(dst).raw();
                if flags {
                    self.emit_mov_w(9, imm);
                    asm!(self.ops;
                        eor w15, W(d), w9
                        ; adds W(d), W(d), w9
                        ; mov w14, W(d)
                    );
                    self.host_flags = A64Flags::Add;
                } else {
                    self.emit_add_w_imm(d, d, imm);
                }
            }
            MicroOp::AddR32Mem32 { dst, addr, flags } => {
                self.emit_mem_read(addr, Width::Dword, fault_ip, ReadDest::Gpr32(A64Reg::W9));
                let d = A64Reg::from_guest(dst).raw();
                if flags {
                    asm!(self.ops;
                        eor w15, W(d), w9
                        ; adds W(d), W(d), w9
                        ; mov w14, W(d)
                    );
                    self.host_flags = A64Flags::Add;
                } else {
                    asm!(self.ops; add W(d), W(d), w9);
                }
            }
            MicroOp::AddMem32R32 { addr, src, flags } => {
                self.emit_mem_rmw32(
                    addr,
                    Rmw32Kind::Add(A64Reg::from_guest(src)),
                    flags,
                    fault_ip,
                    next_ip,
                    smc_step_refund,
                );
            }
            MicroOp::SubR32R32 { dst, src, flags } => {
                let (d, s) = (A64Reg::from_guest(dst).raw(), A64Reg::from_guest(src).raw());
                if flags {
                    asm!(self.ops;
                        eor w15, W(d), W(s)
                        ; subs W(d), W(d), W(s)
                        ; mov w14, W(d)
                    );
                    self.host_flags = A64Flags::Sub;
                } else {
                    asm!(self.ops; sub W(d), W(d), W(s));
                }
            }
            MicroOp::SubR32Imm { dst, imm, flags } => {
                let d = A64Reg::from_guest(dst).raw();
                if flags {
                    self.emit_mov_w(9, imm);
                    asm!(self.ops;
                        eor w15, W(d), w9
                        ; subs W(d), W(d), w9
                        ; mov w14, W(d)
                    );
                    self.host_flags = A64Flags::Sub;
                } else {
                    self.emit_sub_w_imm(d, d, imm);
                }
            }
            MicroOp::SubR32Mem32 { dst, addr, flags } => {
                self.emit_mem_read(addr, Width::Dword, fault_ip, ReadDest::Gpr32(A64Reg::W9));
                let d = A64Reg::from_guest(dst).raw();
                if flags {
                    asm!(self.ops;
                        eor w15, W(d), w9
                        ; subs W(d), W(d), w9
                        ; mov w14, W(d)
                    );
                    self.host_flags = A64Flags::Sub;
                } else {
                    asm!(self.ops; sub W(d), W(d), w9);
                }
            }
            MicroOp::SubMem32R32 { addr, src, flags } => {
                self.emit_mem_rmw32(
                    addr,
                    Rmw32Kind::Sub(A64Reg::from_guest(src)),
                    flags,
                    fault_ip,
                    next_ip,
                    smc_step_refund,
                );
            }
            MicroOp::CmpR32R32 { lhs, rhs } => {
                let (l, r) = (A64Reg::from_guest(lhs).raw(), A64Reg::from_guest(rhs).raw());
                asm!(self.ops;
                    eor w15, W(l), W(r)
                    ; subs w14, W(l), W(r)
                );
                self.host_flags = A64Flags::Sub;
            }
            MicroOp::CmpR32Imm { lhs, imm } => {
                let l = A64Reg::from_guest(lhs).raw();
                self.emit_mov_w(9, imm);
                asm!(self.ops;
                    eor w15, W(l), w9
                    ; subs w14, W(l), w9
                );
                self.host_flags = A64Flags::Sub;
            }
            MicroOp::CmpR32Mem32 { lhs, addr } => {
                self.emit_mem_read(addr, Width::Dword, fault_ip, ReadDest::Gpr32(A64Reg::W9));
                let l = A64Reg::from_guest(lhs).raw();
                asm!(self.ops;
                    eor w15, W(l), w9
                    ; subs w14, W(l), w9
                );
                self.host_flags = A64Flags::Sub;
            }
            MicroOp::IncR32 { dst, flags } => {
                let d = A64Reg::from_guest(dst).raw();
                if flags {
                    // Flush prior CF into memory if needed so `IncDec` preserves x86 CF!
                    if !matches!(self.host_flags, A64Flags::InMemory | A64Flags::IncDec) {
                        self.flush_flags();
                    }
                    asm!(self.ops;
                        eor w15, W(d), #1
                        ; adds W(d), WSP(d), #1
                        ; mov w14, W(d)
                    );
                    self.host_flags = A64Flags::IncDec;
                } else {
                    asm!(self.ops; add WSP(d), WSP(d), #1);
                }
            }
            MicroOp::DecR32 { dst, flags } => {
                let d = A64Reg::from_guest(dst).raw();
                if flags {
                    if !matches!(self.host_flags, A64Flags::InMemory | A64Flags::IncDec) {
                        self.flush_flags();
                    }
                    asm!(self.ops;
                        eor w15, W(d), #1
                        ; subs W(d), WSP(d), #1
                        ; mov w14, W(d)
                    );
                    self.host_flags = A64Flags::IncDec;
                } else {
                    asm!(self.ops; sub WSP(d), WSP(d), #1);
                }
            }
            MicroOp::IncMem32 { addr, flags } => {
                self.emit_mem_rmw32(addr, Rmw32Kind::Inc, flags, fault_ip, next_ip, smc_step_refund);
            }
            MicroOp::DecMem32 { addr, flags } => {
                self.emit_mem_rmw32(addr, Rmw32Kind::Dec, flags, fault_ip, next_ip, smc_step_refund);
            }
            MicroOp::AndR32R32 { dst, src, flags } => {
                let (d, s) = (A64Reg::from_guest(dst).raw(), A64Reg::from_guest(src).raw());
                if flags {
                    asm!(self.ops;
                        ands W(d), W(d), W(s)
                        ; mov w14, W(d)
                    );
                    self.host_flags = A64Flags::Logic;
                } else {
                    asm!(self.ops; and W(d), W(d), W(s));
                }
            }
            MicroOp::AndR32Imm { dst, imm, flags } => {
                let d = A64Reg::from_guest(dst).raw();
                self.emit_mov_w(9, imm);
                if flags {
                    asm!(self.ops;
                        ands W(d), W(d), w9
                        ; mov w14, W(d)
                    );
                    self.host_flags = A64Flags::Logic;
                } else {
                    asm!(self.ops; and W(d), W(d), w9);
                }
            }
            MicroOp::OrR32R32 { dst, src, flags } => {
                let (d, s) = (A64Reg::from_guest(dst).raw(), A64Reg::from_guest(src).raw());
                asm!(self.ops; orr W(d), W(d), W(s));
                if flags {
                    asm!(self.ops;
                        cmp WSP(d), #0
                        ; mov w14, W(d)
                    );
                    self.host_flags = A64Flags::Logic;
                }
            }
            MicroOp::OrR32Imm { dst, imm, flags } => {
                let d = A64Reg::from_guest(dst).raw();
                self.emit_mov_w(9, imm);
                asm!(self.ops; orr W(d), W(d), w9);
                if flags {
                    asm!(self.ops;
                        cmp WSP(d), #0
                        ; mov w14, W(d)
                    );
                    self.host_flags = A64Flags::Logic;
                }
            }
            MicroOp::XorR32R32 { dst, src, flags } => {
                let (d, s) = (A64Reg::from_guest(dst).raw(), A64Reg::from_guest(src).raw());
                asm!(self.ops; eor W(d), W(d), W(s));
                if flags {
                    asm!(self.ops;
                        cmp WSP(d), #0
                        ; mov w14, W(d)
                    );
                    self.host_flags = A64Flags::Logic;
                }
            }
            MicroOp::XorR32Imm { dst, imm, flags } => {
                let d = A64Reg::from_guest(dst).raw();
                self.emit_mov_w(9, imm);
                asm!(self.ops; eor W(d), W(d), w9);
                if flags {
                    asm!(self.ops;
                        cmp WSP(d), #0
                        ; mov w14, W(d)
                    );
                    self.host_flags = A64Flags::Logic;
                }
            }
            MicroOp::TestR32R32 { lhs, rhs } => {
                let (l, r) = (A64Reg::from_guest(lhs).raw(), A64Reg::from_guest(rhs).raw());
                asm!(self.ops; ands w14, W(l), W(r));
                self.host_flags = A64Flags::Logic;
            }
            MicroOp::TestR32Imm { lhs, imm } => {
                let l = A64Reg::from_guest(lhs).raw();
                self.emit_mov_w(9, imm);
                asm!(self.ops; ands w14, W(l), w9);
                self.host_flags = A64Flags::Logic;
            }
            MicroOp::ShlR32Imm { dst, count, flags } => {
                if !flags {
                    let c = u32::from(count & 31);
                    if c != 0 {
                        let d = A64Reg::from_guest(dst).raw();
                        asm!(self.ops; lsl W(d), W(d), c);
                    }
                } else {
                    self.emit_shift_flags_call(ShiftOp::Shl, dst, count);
                }
            }
            MicroOp::ShrR32Imm { dst, count, flags } => {
                if !flags {
                    let c = u32::from(count & 31);
                    if c != 0 {
                        let d = A64Reg::from_guest(dst).raw();
                        asm!(self.ops; lsr W(d), W(d), c);
                    }
                } else {
                    self.emit_shift_flags_call(ShiftOp::Shr, dst, count);
                }
            }
            MicroOp::SarR32Imm { dst, count, flags } => {
                if !flags {
                    let c = u32::from(count & 31);
                    if c != 0 {
                        let d = A64Reg::from_guest(dst).raw();
                        asm!(self.ops; asr W(d), W(d), c);
                    }
                } else {
                    self.emit_shift_flags_call(ShiftOp::Sar, dst, count);
                }
            }
            MicroOp::Cold(idx) => {
                self.flush_flags();
                let global_idx = (cold_base + usize::from(idx)) as u64;
                let helper = helper_cold as *const () as usize as u64;
                let off_status = OFF_STATUS as u32;
                let off_exit = OFF_EXIT_IP as u32;
                let ok_label = self.ops.new_dynamic_label();
                let err_label = self.ops.new_dynamic_label();
                self.emit_mov_x(1, global_idx);
                self.emit_mov_w(2, fault_ip);
                asm!(self.ops; movz x3, #0);
                self.emit_mov_x(9, helper);
                asm!(self.ops;
                    bl =>self.trampoline_cold
                    ; ldr w9, [x27, off_status]
                    ; cbz w9, =>ok_label
                    ; cmp w9, STATUS_SMC
                    ; b.ne =>err_label
                );
                if smc_step_refund != 0 {
                    let refund = smc_step_refund as u32;
                    asm!(self.ops; add x28, x28, refund);
                }
                self.emit_mov_w(9, next_ip);
                asm!(self.ops;
                    str w9, [x27, off_exit]
                    ; =>err_label
                    ; b =>self.epilogue
                    ; =>ok_label
                );
            }
        }
    }

    fn emit_shift_flags_call(&mut self, op: ShiftOp, dst: RegSlot, count: u8) {
        self.flush_flags();
        let packed = u64::from(op as u8) | (u64::from(count) << 8);
        let helper = helper_shift_flags as *const () as usize as u64;
        self.emit_mov_x(1, packed);
        self.emit_mov_w(2, u32::from(dst.raw()));
        asm!(self.ops; movz x3, #0);
        self.emit_mov_x(9, helper);
        asm!(self.ops; bl =>self.trampoline_cold);
    }

    fn emit_exit_to(&mut self, next_ip: u32, target_label: Option<DynamicLabel>) {
        self.flush_flags();
        let off_status = OFF_STATUS as u32;
        let off_exit = OFF_EXIT_IP as u32;
        if next_ip == RETURN {
            self.emit_mov_w(9, STATUS_RETURNED);
            self.emit_mov_w(10, RETURN);
            asm!(self.ops;
                str w9, [x27, off_status]
                ; str w10, [x27, off_exit]
                ; b =>self.epilogue
            );
        } else if let Some(label) = target_label {
            asm!(self.ops; b =>label);
        } else {
            self.emit_mov_w(9, STATUS_CONTINUE);
            self.emit_mov_w(10, next_ip);
            asm!(self.ops;
                str w9, [x27, off_status]
                ; str w10, [x27, off_exit]
                ; b =>self.epilogue
            );
        }
    }

    /// Exit to dynamic target IP in `w9`.
    fn emit_exit_dynamic_w9(&mut self) {
        self.flush_flags();
        let not_ret = self.ops.new_dynamic_label();
        let off_status = OFF_STATUS as u32;
        let off_exit = OFF_EXIT_IP as u32;
        self.emit_mov_w(10, RETURN);
        asm!(self.ops;
            str w9, [x27, off_exit]
            ; cmp w9, w10
            ; b.ne =>not_ret
        );
        self.emit_mov_w(10, STATUS_RETURNED);
        asm!(self.ops;
            str w10, [x27, off_status]
            ; b =>self.epilogue
            ; =>not_ret
        );
        self.emit_mov_w(10, STATUS_CONTINUE);
        asm!(self.ops;
            str w10, [x27, off_status]
            ; b =>self.epilogue
        );
    }

    fn emit_read_operand_to_w9(&mut self, src: Operand, fault_ip: u32) {
        match src {
            Operand::Reg(view) if view.width == IntWidth::Dword => {
                let s = A64Reg::from_guest(view.slot).raw();
                asm!(self.ops; mov w9, W(s));
            }
            Operand::Reg(view) => {
                self.flush_flags();
                let packed = u64::from(view.slot.raw())
                    | (u64::from(view.shift) << 8)
                    | (u64::from(view.width.bytes() as u8) << 16);
                let helper = helper_read_reg_view as *const () as usize as u64;
                self.emit_mov_x(1, packed);
                asm!(self.ops;
                    movz x2, #0
                    ; movz x3, #0
                );
                self.emit_mov_x(9, helper);
                asm!(self.ops;
                    bl =>self.trampoline_cold
                    ; mov w9, w0
                );
            }
            Operand::Mem(addr, width) => {
                self.emit_mem_read(addr, width, fault_ip, ReadDest::Gpr32(A64Reg::W9));
            }
            Operand::Imm(v, _) => {
                self.emit_mov_w(9, v as u32);
            }
            Operand::Mmx(slot) => {
                let s = A64Vec::from_guest(slot).raw();
                asm!(self.ops; fmov w9, S(s));
            }
        }
    }

    fn emit_slow_stubs(&mut self) {
        let stubs = std::mem::take(&mut self.stubs);
        let off_status = OFF_STATUS as u32;
        let off_exit = OFF_EXIT_IP as u32;
        for stub in stubs {
            match stub {
                SlowStub::Read {
                    slow_label,
                    done_label,
                    width,
                    fault_ip,
                    dest,
                } => {
                    let helper = helper_read as *const () as usize as u64;
                    asm!(self.ops;
                        =>slow_label
                        ; mov w1, w0
                    );
                    self.emit_mov_w(2, width.bytes() as u32);
                    self.emit_mov_w(3, fault_ip);
                    self.emit_mov_x(9, helper);
                    asm!(self.ops;
                        bl =>self.trampoline_io
                        ; ldr w9, [x27, off_status]
                        ; cbnz w9, =>self.epilogue
                    );
                    match dest {
                        ReadDest::Gpr32(dst) => {
                            if dst != A64Reg::W0 {
                                asm!(self.ops; mov W(dst.raw()), w0);
                            }
                        }
                        ReadDest::Simd32(dst) => {
                            asm!(self.ops; fmov S(dst.raw()), w0);
                        }
                        ReadDest::Simd64(dst) => {
                            asm!(self.ops; fmov D(dst.raw()), x0);
                        }
                        ReadDest::SimdOp64(op, dst) => {
                            asm!(self.ops; fmov d1, x0);
                            self.emit_simd_rr(op, dst, A64Vec::V1);
                        }
                    }
                    asm!(self.ops; b =>done_label);
                }
                SlowStub::Write {
                    slow_label,
                    done_label,
                    width,
                    fault_ip,
                    smc_next_ip,
                    smc_step_refund,
                    src,
                } => {
                    let width_and_ip = (u64::from(fault_ip) << 32) | (width.bytes() as u64);
                    let helper = helper_write as *const () as usize as u64;
                    asm!(self.ops;
                        =>slow_label
                        ; mov w1, w0
                    );
                    self.emit_mov_x(2, width_and_ip);
                    match src {
                        WriteSrc::Gpr32(reg) => asm!(self.ops; mov w3, W(reg.raw())),
                        WriteSrc::Imm32(imm) => self.emit_mov_w(3, imm),
                        WriteSrc::Simd32(vec) => asm!(self.ops; fmov w3, S(vec.raw())),
                        WriteSrc::Simd64(vec) => asm!(self.ops; fmov x3, D(vec.raw())),
                    }
                    let ok_label = self.ops.new_dynamic_label();
                    let err_label = self.ops.new_dynamic_label();
                    self.emit_mov_x(9, helper);
                    asm!(self.ops;
                        bl =>self.trampoline_io
                        ; ldr w9, [x27, off_status]
                        ; cbz w9, =>ok_label
                        ; cmp w9, STATUS_SMC
                        ; b.ne =>err_label
                    );
                    if smc_step_refund != 0 {
                        let refund = smc_step_refund as u32;
                        asm!(self.ops; add x28, x28, refund);
                    }
                    if let Some(ip) = smc_next_ip {
                        self.emit_mov_w(9, ip);
                        asm!(self.ops; str w9, [x27, off_exit]);
                    }
                    asm!(self.ops;
                        =>err_label
                        ; b =>self.epilogue
                        ; =>ok_label
                        ; b =>done_label
                    );
                }
                SlowStub::StepLimit {
                    label,
                    block_ip,
                    step_refund,
                } => {
                    let refund = step_refund as u32;
                    asm!(self.ops;
                        =>label
                        ; add x28, x28, refund
                    );
                    self.emit_mov_w(9, STATUS_STEP_LIMIT);
                    self.emit_mov_w(10, block_ip);
                    asm!(self.ops;
                        str w9, [x27, off_status]
                        ; str w10, [x27, off_exit]
                        ; b =>self.epilogue
                    );
                }
                SlowStub::Rmw32 {
                    slow_label,
                    done_label,
                    kind,
                    flags,
                    fault_ip,
                    smc_next_ip,
                    smc_step_refund,
                } => {
                    let read_helper = helper_read as *const () as usize as u64;
                    let write_helper = helper_write as *const () as usize as u64;
                    let width_and_ip = (u64::from(fault_ip) << 32) | 4u64;
                    asm!(self.ops;
                        =>slow_label
                        ; str w0, [x27, off_exit]
                        ; mov w1, w0
                        ; movz w2, #4
                    );
                    self.emit_mov_w(3, fault_ip);
                    self.emit_mov_x(9, read_helper);
                    asm!(self.ops;
                        bl =>self.trampoline_io
                        ; ldr w9, [x27, off_status]
                        ; cbnz w9, =>self.epilogue
                    );
                    // w0 holds read u32. Apply ALU op and flush flags if requested.
                    match kind {
                        Rmw32Kind::Add(src) => {
                            let s = src.raw();
                            if flags {
                                asm!(self.ops;
                                    eor w15, w0, W(s)
                                    ; adds w3, w0, W(s)
                                    ; mov w14, w3
                                );
                                self.host_flags = A64Flags::Add;
                            } else {
                                asm!(self.ops; add w3, w0, W(s));
                            }
                        }
                        Rmw32Kind::Sub(src) => {
                            let s = src.raw();
                            if flags {
                                asm!(self.ops;
                                    eor w15, w0, W(s)
                                    ; subs w3, w0, W(s)
                                    ; mov w14, w3
                                );
                                self.host_flags = A64Flags::Sub;
                            } else {
                                asm!(self.ops; sub w3, w0, W(s));
                            }
                        }
                        Rmw32Kind::Inc => {
                            if flags {
                                asm!(self.ops;
                                    eor w15, w0, #1
                                    ; adds w3, w0, #1
                                    ; mov w14, w3
                                );
                                self.host_flags = A64Flags::IncDec;
                            } else {
                                asm!(self.ops; add w3, w0, #1);
                            }
                        }
                        Rmw32Kind::Dec => {
                            if flags {
                                asm!(self.ops;
                                    eor w15, w0, #1
                                    ; subs w3, w0, #1
                                    ; mov w14, w3
                                );
                                self.host_flags = A64Flags::IncDec;
                            } else {
                                asm!(self.ops; sub w3, w0, #1);
                            }
                        }
                    }
                    // Save updated x86 EFLAGS into `[x27 + OFF_EFLAGS]` (note: `flush_flags`
                    // only clobbers w9/w10, preserving w3!).
                    self.flush_flags();
                    let ok_label = self.ops.new_dynamic_label();
                    let err_label = self.ops.new_dynamic_label();
                    asm!(self.ops; ldr w1, [x27, off_exit]);
                    self.emit_mov_x(2, width_and_ip);
                    self.emit_mov_x(9, write_helper);
                    asm!(self.ops;
                        bl =>self.trampoline_io
                        ; ldr w9, [x27, off_status]
                        ; cbz w9, =>ok_label
                        ; cmp w9, STATUS_SMC
                        ; b.ne =>err_label
                    );
                    if smc_step_refund != 0 {
                        let refund = smc_step_refund as u32;
                        asm!(self.ops; add x28, x28, refund);
                    }
                    self.emit_mov_w(9, smc_next_ip);
                    asm!(self.ops;
                        str w9, [x27, off_exit]
                        ; =>err_label
                        ; b =>self.epilogue
                        ; =>ok_label
                        ; b =>done_label
                    );
                }
            }
        }
    }
}

/// Compile a connected set of `CompiledBlock`s (entry = `region_blocks[0]`) into a native AArch64 `JitRegion`.
pub(super) fn compile_region(
    region_blocks: &[(u32, BlockId)],
    all_blocks: &[CompiledBlock],
) -> Result<JitRegion> {
    let mut compiler = RegionCompiler::new()?;
    let mut block_labels: HashMap<u32, (DynamicLabel, bool)> =
        HashMap::with_capacity(region_blocks.len());
    let mut cold_ops = Vec::new();
    let mut cold_bases = Vec::with_capacity(region_blocks.len());
    let mut trap_messages: Vec<Box<str>> = Vec::new();

    for &(ip, id) in region_blocks {
        let block = &all_blocks[id.0 as usize];
        let label = compiler.ops.new_dynamic_label();
        let reads_flags = block_may_read_entry_flags(block);
        block_labels.insert(ip, (label, reads_flags));
        cold_bases.push(cold_ops.len());
        cold_ops.extend_from_slice(&block.cold);
    }

    let entry_offset = compiler.ops.offset();
    compiler.emit_prologue();
    let entry_label = block_labels[&region_blocks[0].0].0;
    asm!(compiler.ops; b =>entry_label);

    for (pos, &(start_ip, id)) in region_blocks.iter().enumerate() {
        let block = &all_blocks[id.0 as usize];
        let (label, _) = block_labels[&start_ip];
        let cold_base = cold_bases[pos];
        asm!(compiler.ops; =>label);
        compiler.host_flags = A64Flags::InMemory;

        // Per-block step budget check (exact boundary handoff to interpreter).
        let step_bail = compiler.ops.new_dynamic_label();
        let steps = block.step_count as u32;
        asm!(compiler.ops;
            subs x28, x28, steps
            ; b.mi =>step_bail
        );
        compiler.stubs.push(SlowStub::StepLimit {
            label: step_bail,
            block_ip: start_ip,
            step_refund: steps as i32,
        });

        for (index, &op) in block.ops.iter().enumerate() {
            let fault_ip = block.ips[index];
            let next_ip = block.next_ips[index];
            let smc_refund = (steps as i32) - ((index + 1) as i32);
            compiler.emit_micro(op, fault_ip, next_ip, smc_refund, cold_base);
        }

        let term_ip = *block.ips.last().unwrap_or(&start_ip);
        let lookup = |ip: u32| -> (Option<DynamicLabel>, bool) {
            match block_labels.get(&ip) {
                Some(&(lbl, reads)) => (Some(lbl), reads),
                None => (None, true),
            }
        };

        match &block.terminator {
            Terminator::Fallthrough { next_ip, .. } => {
                let (lbl, _) = lookup(*next_ip);
                compiler.emit_exit_to(*next_ip, lbl);
            }
            Terminator::JumpDirect { target_ip, .. } => {
                let (lbl, _) = lookup(*target_ip);
                compiler.emit_exit_to(*target_ip, lbl);
            }
            Terminator::JumpIndirect { src } => {
                compiler.emit_read_operand_to_w9(*src, term_ip);
                compiler.emit_exit_dynamic_w9();
            }
            Terminator::Branch {
                cond,
                taken_ip,
                fallthrough_ip,
                ..
            } => {
                let (taken_lbl, taken_reads) = lookup(*taken_ip);
                let (fall_lbl, fall_reads) = lookup(*fallthrough_ip);
                match cond {
                    Cond::Ecxz => {
                        compiler.flush_flags();
                        let ecx = A64Reg::from_guest(RegSlot::ECX).raw();
                        if let Some(tl) = taken_lbl {
                            asm!(compiler.ops; cbz W(ecx), =>tl);
                            compiler.emit_exit_to(*fallthrough_ip, fall_lbl);
                        } else {
                            let not_taken = compiler.ops.new_dynamic_label();
                            asm!(compiler.ops; cbnz W(ecx), =>not_taken);
                            compiler.emit_exit_to(*taken_ip, None);
                            asm!(compiler.ops; =>not_taken);
                            compiler.emit_exit_to(*fallthrough_ip, fall_lbl);
                        }
                    }
                    Cond::Cxz => {
                        compiler.flush_flags();
                        let ecx = A64Reg::from_guest(RegSlot::ECX).raw();
                        asm!(compiler.ops; tst W(ecx), #0xffff);
                        if let Some(tl) = taken_lbl {
                            asm!(compiler.ops; b.eq =>tl);
                            compiler.emit_exit_to(*fallthrough_ip, fall_lbl);
                        } else {
                            let not_taken = compiler.ops.new_dynamic_label();
                            asm!(compiler.ops; b.ne =>not_taken);
                            compiler.emit_exit_to(*taken_ip, None);
                            asm!(compiler.ops; =>not_taken);
                            compiler.emit_exit_to(*fallthrough_ip, fall_lbl);
                        }
                    }
                    _ => {
                        if !taken_reads
                            && !fall_reads
                            && let Some(tl) = taken_lbl
                            && compiler.try_emit_direct_hw_jcc(*cond, tl)
                        {
                            // FAST PATH: neither successor reads incoming flags -> ZERO materialization!
                            compiler.host_flags = A64Flags::InMemory;
                            compiler.emit_exit_to(*fallthrough_ip, fall_lbl);
                        } else {
                            compiler.flush_flags();
                            if let Some(tl) = taken_lbl {
                                compiler.emit_mem_flags_jcc(*cond, tl);
                                compiler.emit_exit_to(*fallthrough_ip, fall_lbl);
                            } else {
                                let taken_exit = compiler.ops.new_dynamic_label();
                                compiler.emit_mem_flags_jcc(*cond, taken_exit);
                                compiler.emit_exit_to(*fallthrough_ip, fall_lbl);
                                asm!(compiler.ops; =>taken_exit);
                                compiler.emit_exit_to(*taken_ip, None);
                            }
                        }
                    }
                }
            }
            Terminator::Loop {
                kind,
                taken_ip,
                fallthrough_ip,
                ..
            } => {
                // LOOP/LOOPE/LOOPNE preserves ALL EFLAGS!
                compiler.flush_flags();
                let (taken_lbl, _) = lookup(*taken_ip);
                let (fall_lbl, _) = lookup(*fallthrough_ip);
                let ecx = A64Reg::from_guest(RegSlot::ECX).raw();
                let exit_fall = compiler.ops.new_dynamic_label();
                let off_eflags = OFF_EFLAGS as u32;
                asm!(compiler.ops;
                    sub WSP(ecx), WSP(ecx), #1
                    ; cbz W(ecx), =>exit_fall
                );
                match kind {
                    LoopKind::Loop => {}
                    LoopKind::Loope => asm!(compiler.ops;
                        ldr w9, [x27, off_eflags]
                        ; tst w9, ZF
                        ; b.eq =>exit_fall
                    ),
                    LoopKind::Loopne => asm!(compiler.ops;
                        ldr w9, [x27, off_eflags]
                        ; tst w9, ZF
                        ; b.ne =>exit_fall
                    ),
                }
                compiler.emit_exit_to(*taken_ip, taken_lbl);
                asm!(compiler.ops; =>exit_fall);
                compiler.emit_exit_to(*fallthrough_ip, fall_lbl);
            }
            Terminator::CallDirect {
                target_ip,
                return_ip,
                ..
            } => {
                compiler.flush_flags();
                let esp = A64Reg::from_guest(RegSlot::ESP).raw();
                asm!(compiler.ops; sub WSP(esp), WSP(esp), #4);
                let esp_addr = MemAddr::new(Some(RegSlot::ESP), None, 1, 0).unwrap();
                compiler.emit_mem_write(
                    esp_addr,
                    Width::Dword,
                    term_ip,
                    Some(*target_ip),
                    0,
                    WriteSrc::Imm32(*return_ip),
                );
                let (lbl, _) = lookup(*target_ip);
                compiler.emit_exit_to(*target_ip, lbl);
            }
            Terminator::CallIndirect { src, return_ip } => {
                compiler.flush_flags();
                compiler.emit_read_operand_to_w9(*src, term_ip);
                let esp = A64Reg::from_guest(RegSlot::ESP).raw();
                let off_exit = OFF_EXIT_IP as u32;
                asm!(compiler.ops;
                    str w9, [x27, off_exit]
                    ; sub WSP(esp), WSP(esp), #4
                );
                let esp_addr = MemAddr::new(Some(RegSlot::ESP), None, 1, 0).unwrap();
                compiler.emit_mem_write(
                    esp_addr,
                    Width::Dword,
                    term_ip,
                    None,
                    0,
                    WriteSrc::Imm32(*return_ip),
                );
                asm!(compiler.ops; ldr w9, [x27, off_exit]);
                compiler.emit_exit_dynamic_w9();
            }
            Terminator::Ret { pop_bytes } => {
                compiler.flush_flags();
                let esp_addr = MemAddr::new(Some(RegSlot::ESP), None, 1, 0).unwrap();
                compiler.emit_mem_read(
                    esp_addr,
                    Width::Dword,
                    term_ip,
                    ReadDest::Gpr32(A64Reg::W9),
                );
                let esp = A64Reg::from_guest(RegSlot::ESP).raw();
                let pop_total = 4u32.wrapping_add(*pop_bytes);
                compiler.emit_add_w_imm(esp, esp, pop_total);
                compiler.emit_exit_dynamic_w9();
            }
            Terminator::Trap { ip, message } => {
                compiler.flush_flags();
                let owned: Box<str> = message.clone();
                let ptr = owned.as_ptr() as usize as u64;
                let len = owned.len() as u64;
                let helper = helper_trap as *const () as usize as u64;
                trap_messages.push(owned);
                compiler.emit_mov_w(1, *ip);
                compiler.emit_mov_x(2, ptr);
                compiler.emit_mov_x(3, len);
                compiler.emit_mov_x(9, helper);
                asm!(compiler.ops;
                    bl =>compiler.trampoline_cold
                    ; b =>compiler.epilogue
                );
            }
        }
    }

    compiler.emit_slow_stubs();
    compiler.emit_epilogue_and_trampolines();
    let buf = compiler
        .ops
        .finalize()
        .map_err(|_| anyhow!("dynasm aarch64 JIT finalize failed"))?;
    Ok(JitRegion {
        buffer: ExecBuffer::new(buf, entry_offset),
        cold_ops: cold_ops.into_boxed_slice(),
        _trap_messages: trap_messages.into_boxed_slice(),
    })
}
