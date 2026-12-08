//! Static-register-mapped x86-64 + SSE2 template JIT compiler for 32-bit guest regions.
//!
//! Host register allocation (identical across SysV and Win64 inside the JIT body):
//! - Guest EAX..EDI  -> R8D..R15D  (R12..R15 are callee-saved)
//! - Guest MM0..MM7  -> XMM0..XMM7 (XMM8..XMM10 are scratch)
//! - `&mut JitContext` -> RBX (callee-saved)
//! - `steps_remaining` -> RBP (callee-saved)
//! - Scratch GPRs    -> RAX, RCX, RDX, RSI, RDI
use super::ir::{
    BlockId, ColdOp, CompiledBlock, Cond, IntWidth, LoopKind, MemAddr, MicroOp, MmxSlot, Operand,
    REG_NONE, RegSlot, ShiftOp, SimdOp, Terminator,
};
use super::jit::{
    ExecBuffer, JitRegion, OFF_EFLAGS, OFF_EXIT_IP, OFF_MMX, OFF_REGS, OFF_STATUS, OFF_STEPS,
    OFF_TLB, STATUS_CONTINUE, STATUS_RETURNED, STATUS_SMC, STATUS_STEP_LIMIT, helper_cold,
    helper_read, helper_read_reg_view, helper_shift_flags, helper_trap, helper_write,
};
use super::memory::Width;
use super::{AF, ALU_FLAG_MASK, RETURN};
use anyhow::Result;
use std::collections::HashMap;

#[derive(Clone, Copy, PartialEq, Eq)]
struct HostReg(u8);
impl HostReg {
    const RAX: Self = Self(0);
    const RCX: Self = Self(1);
    const RDX: Self = Self(2);
    const RBX: Self = Self(3);
    const RSP: Self = Self(4);
    const RBP: Self = Self(5);
    const RSI: Self = Self(6);
    const RDI: Self = Self(7);
    const R12: Self = Self(12);
    const R13: Self = Self(13);
    const R14: Self = Self(14);
    const R15: Self = Self(15);

    #[inline(always)]
    const fn low3(self) -> u8 {
        self.0 & 7
    }
    #[inline(always)]
    const fn hi(self) -> u8 {
        (self.0 >> 3) & 1
    }
    #[inline(always)]
    const fn from_guest(slot: RegSlot) -> Self {
        Self(8 + slot.raw())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct HostXmm(u8);
impl HostXmm {
    const XMM8: Self = Self(8);
    const XMM9: Self = Self(9);

    #[inline(always)]
    const fn low3(self) -> u8 {
        self.0 & 7
    }
    #[inline(always)]
    const fn hi(self) -> u8 {
        (self.0 >> 3) & 1
    }
    #[inline(always)]
    const fn from_guest(slot: MmxSlot) -> Self {
        Self(slot.index() as u8)
    }
}

const CTX: HostReg = HostReg::RBX;
const STEPS: HostReg = HostReg::RBP;

#[derive(Clone, Copy, PartialEq, Eq)]
struct Label(usize);

#[derive(Clone, Copy, PartialEq, Eq)]
enum HostFlags {
    InMemory,
    InHostExact,
    InHostLogic,
}

struct Fixup {
    /// Offset of the 4-byte `rel32` displacement to patch.
    patch_offset: usize,
    target: Label,
}

/// Minimal x86-64 machine-code emitter with forward label patching.
struct Emitter {
    code: Vec<u8>,
    labels: Vec<Option<usize>>,
    fixups: Vec<Fixup>,
}
impl Emitter {
    fn new() -> Self {
        Self {
            code: Vec::with_capacity(4096),
            labels: Vec::with_capacity(128),
            fixups: Vec::with_capacity(128),
        }
    }

    fn new_label(&mut self) -> Label {
        let id = Label(self.labels.len());
        self.labels.push(None);
        id
    }

    fn bind(&mut self, label: Label) {
        self.labels[label.0] = Some(self.code.len());
    }

    #[inline(always)]
    fn u8(&mut self, b: u8) {
        self.code.push(b);
    }

    #[inline(always)]
    fn i32(&mut self, v: i32) {
        self.code.extend_from_slice(&v.to_le_bytes());
    }

    #[inline(always)]
    fn u32(&mut self, v: u32) {
        self.code.extend_from_slice(&v.to_le_bytes());
    }

    #[inline(always)]
    fn u64(&mut self, v: u64) {
        self.code.extend_from_slice(&v.to_le_bytes());
    }

    #[inline(always)]
    fn rex(&mut self, w: bool, r: u8, x: u8, b: u8) {
        let byte = 0x40 | (u8::from(w) << 3) | ((r & 1) << 2) | ((x & 1) << 1) | (b & 1);
        if byte != 0x40 {
            self.u8(byte);
        }
    }

    #[inline(always)]
    fn rex_force(&mut self, w: bool, r: u8, x: u8, b: u8) {
        self.u8(0x40 | (u8::from(w) << 3) | ((r & 1) << 2) | ((x & 1) << 1) | (b & 1));
    }

    #[inline(always)]
    fn modrm_rr(&mut self, reg: u8, rm: u8) {
        self.u8(0xc0 | ((reg & 7) << 3) | (rm & 7));
    }

    fn modrm_base_disp(&mut self, reg_low3: u8, base: HostReg, disp: i32) {
        let base_low = base.low3();
        let needs_sib = base_low == 4;
        if disp == 0 && base_low != 5 {
            self.u8((reg_low3 << 3) | base_low);
            if needs_sib {
                self.u8(0x24);
            }
        } else if (-128..=127).contains(&disp) {
            self.u8(0x40 | (reg_low3 << 3) | base_low);
            if needs_sib {
                self.u8(0x24);
            }
            self.u8(disp as i8 as u8);
        } else {
            self.u8(0x80 | (reg_low3 << 3) | base_low);
            if needs_sib {
                self.u8(0x24);
            }
            self.i32(disp);
        }
    }

    fn modrm_sib_disp(&mut self, reg_low3: u8, base: HostReg, index: HostReg, scale_shift: u8, disp: i32) {
        let base_low = base.low3();
        let sib = (scale_shift << 6) | (index.low3() << 3) | base_low;
        if disp == 0 && base_low != 5 {
            self.u8((reg_low3 << 3) | 4);
            self.u8(sib);
        } else if (-128..=127).contains(&disp) {
            self.u8(0x40 | (reg_low3 << 3) | 4);
            self.u8(sib);
            self.u8(disp as i8 as u8);
        } else {
            self.u8(0x80 | (reg_low3 << 3) | 4);
            self.u8(sib);
            self.i32(disp);
        }
    }

    fn push_r64(&mut self, reg: HostReg) {
        self.rex(false, 0, 0, reg.hi());
        self.u8(0x50 + reg.low3());
    }

    fn pop_r64(&mut self, reg: HostReg) {
        self.rex(false, 0, 0, reg.hi());
        self.u8(0x58 + reg.low3());
    }

    fn ret(&mut self) {
        self.u8(0xc3);
    }

    fn pushfq(&mut self) {
        self.u8(0x9c);
    }

    fn popfq(&mut self) {
        self.u8(0x9d);
    }

    fn mov_r64_r64(&mut self, dst: HostReg, src: HostReg) {
        if dst != src {
            self.rex(true, src.hi(), 0, dst.hi());
            self.u8(0x89);
            self.modrm_rr(src.low3(), dst.low3());
        }
    }

    fn mov_r32_r32(&mut self, dst: HostReg, src: HostReg) {
        self.rex(false, src.hi(), 0, dst.hi());
        self.u8(0x89);
        self.modrm_rr(src.low3(), dst.low3());
    }

    fn mov_r32_imm(&mut self, dst: HostReg, imm: u32) {
        self.rex(false, 0, 0, dst.hi());
        self.u8(0xb8 + dst.low3());
        self.u32(imm);
    }

    fn mov_r64_imm64(&mut self, dst: HostReg, imm: u64) {
        self.rex(true, 0, 0, dst.hi());
        self.u8(0xb8 + dst.low3());
        self.u64(imm);
    }

    fn mov_r64_mem(&mut self, dst: HostReg, base: HostReg, disp: i32) {
        self.rex(true, dst.hi(), 0, base.hi());
        self.u8(0x8b);
        self.modrm_base_disp(dst.low3(), base, disp);
    }

    fn mov_mem_r64(&mut self, base: HostReg, disp: i32, src: HostReg) {
        self.rex(true, src.hi(), 0, base.hi());
        self.u8(0x89);
        self.modrm_base_disp(src.low3(), base, disp);
    }

    fn mov_r32_mem(&mut self, dst: HostReg, base: HostReg, disp: i32) {
        self.rex(false, dst.hi(), 0, base.hi());
        self.u8(0x8b);
        self.modrm_base_disp(dst.low3(), base, disp);
    }

    fn mov_mem_r32(&mut self, base: HostReg, disp: i32, src: HostReg) {
        self.rex(false, src.hi(), 0, base.hi());
        self.u8(0x89);
        self.modrm_base_disp(src.low3(), base, disp);
    }

    fn mov_mem32_imm(&mut self, base: HostReg, disp: i32, imm: u32) {
        self.rex(false, 0, 0, base.hi());
        self.u8(0xc7);
        self.modrm_base_disp(0, base, disp);
        self.u32(imm);
    }

    fn mov_r32_sib(&mut self, dst: HostReg, base: HostReg, index: HostReg, disp: i32) {
        self.rex(false, dst.hi(), index.hi(), base.hi());
        self.u8(0x8b);
        self.modrm_sib_disp(dst.low3(), base, index, 0, disp);
    }

    fn movzx_r32_sib8(&mut self, dst: HostReg, base: HostReg, index: HostReg) {
        self.rex(false, dst.hi(), index.hi(), base.hi());
        self.u8(0x0f);
        self.u8(0xb6);
        self.modrm_sib_disp(dst.low3(), base, index, 0, 0);
    }

    fn movzx_r32_sib16(&mut self, dst: HostReg, base: HostReg, index: HostReg) {
        self.rex(false, dst.hi(), index.hi(), base.hi());
        self.u8(0x0f);
        self.u8(0xb7);
        self.modrm_sib_disp(dst.low3(), base, index, 0, 0);
    }

    fn mov_sib8_r8(&mut self, base: HostReg, index: HostReg, src: HostReg) {
        // Force REX if src is RSI/RDI (6/7) so low-byte SIL/DIL is addressed cleanly.
        if src.0 >= 4 {
            self.rex_force(false, src.hi(), index.hi(), base.hi());
        } else {
            self.rex(false, src.hi(), index.hi(), base.hi());
        }
        self.u8(0x88);
        self.modrm_sib_disp(src.low3(), base, index, 0, 0);
    }

    fn mov_sib16_r16(&mut self, base: HostReg, index: HostReg, src: HostReg) {
        self.u8(0x66);
        self.rex(false, src.hi(), index.hi(), base.hi());
        self.u8(0x89);
        self.modrm_sib_disp(src.low3(), base, index, 0, 0);
    }

    fn mov_sib32_r32(&mut self, base: HostReg, index: HostReg, src: HostReg) {
        self.rex(false, src.hi(), index.hi(), base.hi());
        self.u8(0x89);
        self.modrm_sib_disp(src.low3(), base, index, 0, 0);
    }

    fn lea32_base_disp(&mut self, dst: HostReg, base: HostReg, disp: i32) {
        self.rex(false, dst.hi(), 0, base.hi());
        self.u8(0x8d);
        self.modrm_base_disp(dst.low3(), base, disp);
    }

    fn lea32_sib(&mut self, dst: HostReg, base: HostReg, index: HostReg, scale_shift: u8, disp: i32) {
        self.rex(false, dst.hi(), index.hi(), base.hi());
        self.u8(0x8d);
        self.modrm_sib_disp(dst.low3(), base, index, scale_shift, disp);
    }

    fn lea32_index_disp32(&mut self, dst: HostReg, index: HostReg, scale_shift: u8, disp: i32) {
        // mod=00, rm=4, SIB.base=5 (REX.B=0) => [index * scale + disp32]
        self.rex(false, dst.hi(), index.hi(), 0);
        self.u8(0x8d);
        self.u8((dst.low3() << 3) | 4);
        self.u8((scale_shift << 6) | (index.low3() << 3) | 5);
        self.i32(disp);
    }

    fn lea64_base_disp(&mut self, dst: HostReg, base: HostReg, disp: i32) {
        self.rex(true, dst.hi(), 0, base.hi());
        self.u8(0x8d);
        self.modrm_base_disp(dst.low3(), base, disp);
    }

    fn alu32_rr(&mut self, opcode: u8, dst: HostReg, src: HostReg) {
        self.rex(false, src.hi(), 0, dst.hi());
        self.u8(opcode);
        self.modrm_rr(src.low3(), dst.low3());
    }

    fn alu32_ri(&mut self, ext: u8, dst: HostReg, imm: i32) {
        self.rex(false, 0, 0, dst.hi());
        if (-128..=127).contains(&imm) {
            self.u8(0x83);
            self.modrm_rr(ext, dst.low3());
            self.u8(imm as i8 as u8);
        } else {
            self.u8(0x81);
            self.modrm_rr(ext, dst.low3());
            self.i32(imm);
        }
    }

    fn alu64_ri(&mut self, ext: u8, dst: HostReg, imm: i32) {
        self.rex(true, 0, 0, dst.hi());
        if (-128..=127).contains(&imm) {
            self.u8(0x83);
            self.modrm_rr(ext, dst.low3());
            self.u8(imm as i8 as u8);
        } else {
            self.u8(0x81);
            self.modrm_rr(ext, dst.low3());
            self.i32(imm);
        }
    }

    fn add_r32_r32(&mut self, dst: HostReg, src: HostReg) {
        self.alu32_rr(0x01, dst, src);
    }
    fn add_r32_imm(&mut self, dst: HostReg, imm: u32) {
        self.alu32_ri(0, dst, imm as i32);
    }
    fn sub_r32_r32(&mut self, dst: HostReg, src: HostReg) {
        self.alu32_rr(0x29, dst, src);
    }
    fn sub_r32_imm(&mut self, dst: HostReg, imm: u32) {
        self.alu32_ri(5, dst, imm as i32);
    }
    fn and_r32_r32(&mut self, dst: HostReg, src: HostReg) {
        self.alu32_rr(0x21, dst, src);
    }
    fn and_r32_imm(&mut self, dst: HostReg, imm: u32) {
        self.alu32_ri(4, dst, imm as i32);
    }
    fn or_r32_r32(&mut self, dst: HostReg, src: HostReg) {
        self.alu32_rr(0x09, dst, src);
    }
    fn or_r32_imm(&mut self, dst: HostReg, imm: u32) {
        self.alu32_ri(1, dst, imm as i32);
    }
    fn xor_r32_r32(&mut self, dst: HostReg, src: HostReg) {
        self.alu32_rr(0x31, dst, src);
    }
    fn xor_r32_imm(&mut self, dst: HostReg, imm: u32) {
        self.alu32_ri(6, dst, imm as i32);
    }
    fn cmp_r32_r32(&mut self, lhs: HostReg, rhs: HostReg) {
        self.alu32_rr(0x39, lhs, rhs);
    }
    fn cmp_r32_imm(&mut self, lhs: HostReg, imm: u32) {
        self.alu32_ri(7, lhs, imm as i32);
    }
    fn test_r32_r32(&mut self, lhs: HostReg, rhs: HostReg) {
        self.alu32_rr(0x85, lhs, rhs);
    }
    fn test_r32_imm(&mut self, lhs: HostReg, imm: u32) {
        self.rex(false, 0, 0, lhs.hi());
        self.u8(0xf7);
        self.modrm_rr(0, lhs.low3());
        self.u32(imm);
    }
    fn test_r16_r16(&mut self, lhs: HostReg, rhs: HostReg) {
        self.u8(0x66);
        self.alu32_rr(0x85, lhs, rhs);
    }
    fn test_r8_r8(&mut self, lhs: HostReg, rhs: HostReg) {
        if lhs.0 >= 4 || rhs.0 >= 4 {
            self.rex_force(false, rhs.hi(), 0, lhs.hi());
        }
        self.u8(0x84);
        self.modrm_rr(rhs.low3(), lhs.low3());
    }

    fn cmp_r64_r64(&mut self, lhs: HostReg, rhs: HostReg) {
        self.rex(true, rhs.hi(), 0, lhs.hi());
        self.u8(0x39);
        self.modrm_rr(rhs.low3(), lhs.low3());
    }

    fn cmp_mem32_imm(&mut self, base: HostReg, disp: i32, imm: i8) {
        self.rex(false, 0, 0, base.hi());
        self.u8(0x83);
        self.modrm_base_disp(7, base, disp);
        self.u8(imm as u8);
    }

    fn bt_mem32_imm(&mut self, base: HostReg, disp: i32, bit: u8) {
        self.rex(false, 0, 0, base.hi());
        self.u8(0x0f);
        self.u8(0xba);
        self.modrm_base_disp(4, base, disp);
        self.u8(bit);
    }

    fn add_sib32_r32(&mut self, base: HostReg, index: HostReg, src: HostReg) {
        self.rex(false, src.hi(), index.hi(), base.hi());
        self.u8(0x01);
        self.modrm_sib_disp(src.low3(), base, index, 0, 0);
    }

    fn sub_sib32_r32(&mut self, base: HostReg, index: HostReg, src: HostReg) {
        self.rex(false, src.hi(), index.hi(), base.hi());
        self.u8(0x29);
        self.modrm_sib_disp(src.low3(), base, index, 0, 0);
    }

    fn inc_sib32(&mut self, base: HostReg, index: HostReg) {
        self.rex(false, 0, index.hi(), base.hi());
        self.u8(0xff);
        self.modrm_sib_disp(0, base, index, 0, 0);
    }

    fn dec_sib32(&mut self, base: HostReg, index: HostReg) {
        self.rex(false, 0, index.hi(), base.hi());
        self.u8(0xff);
        self.modrm_sib_disp(1, base, index, 0, 0);
    }

    fn inc_r32(&mut self, dst: HostReg) {
        self.rex(false, 0, 0, dst.hi());
        self.u8(0xff);
        self.modrm_rr(0, dst.low3());
    }

    fn dec_r32(&mut self, dst: HostReg) {
        self.rex(false, 0, 0, dst.hi());
        self.u8(0xff);
        self.modrm_rr(1, dst.low3());
    }

    fn shift32_imm(&mut self, ext: u8, dst: HostReg, count: u8) {
        self.rex(false, 0, 0, dst.hi());
        self.u8(0xc1);
        self.modrm_rr(ext, dst.low3());
        self.u8(count);
    }

    fn imul32_rri(&mut self, dst: HostReg, src: HostReg, imm: u32) {
        self.rex(false, dst.hi(), 0, src.hi());
        self.u8(0x69);
        self.modrm_rr(dst.low3(), src.low3());
        self.u32(imm);
    }

    fn add_r64_imm(&mut self, dst: HostReg, imm: i32) {
        self.alu64_ri(0, dst, imm);
    }

    fn sub_r64_imm(&mut self, dst: HostReg, imm: i32) {
        self.alu64_ri(5, dst, imm);
    }

    fn setcc(&mut self, cc: u8, dst_low8: HostReg) {
        if dst_low8.0 >= 4 {
            self.rex_force(false, 0, 0, dst_low8.hi());
        }
        self.u8(0x0f);
        self.u8(0x90 + (cc & 0xf));
        self.modrm_rr(0, dst_low8.low3());
    }

    fn jmp(&mut self, target: Label) {
        self.u8(0xe9);
        let patch_offset = self.code.len();
        self.i32(0);
        self.fixups.push(Fixup {
            patch_offset,
            target,
        });
    }

    fn jcc(&mut self, cc: u8, target: Label) {
        self.u8(0x0f);
        self.u8(0x80 + (cc & 0xf));
        let patch_offset = self.code.len();
        self.i32(0);
        self.fixups.push(Fixup {
            patch_offset,
            target,
        });
    }

    fn call_label(&mut self, target: Label) {
        self.u8(0xe8);
        let patch_offset = self.code.len();
        self.i32(0);
        self.fixups.push(Fixup {
            patch_offset,
            target,
        });
    }

    fn call_r64(&mut self, reg: HostReg) {
        self.rex(false, 0, 0, reg.hi());
        self.u8(0xff);
        self.modrm_rr(2, reg.low3());
    }

    // --- SSE2 emitters ---

    fn sse_rr(&mut self, prefix: u8, op2: u8, dst: HostXmm, src: HostXmm) {
        self.u8(prefix);
        self.rex(false, dst.hi(), 0, src.hi());
        self.u8(0x0f);
        self.u8(op2);
        self.modrm_rr(dst.low3(), src.low3());
    }

    fn sse_imm8(&mut self, op2: u8, ext: u8, dst: HostXmm, imm: u8) {
        self.u8(0x66);
        self.rex(false, 0, 0, dst.hi());
        self.u8(0x0f);
        self.u8(op2);
        self.modrm_rr(ext, dst.low3());
        self.u8(imm);
    }

    fn movq_xmm_xmm(&mut self, dst: HostXmm, src: HostXmm) {
        self.sse_rr(0xf3, 0x7e, dst, src);
    }

    fn movq_xmm_mem(&mut self, dst: HostXmm, base: HostReg, disp: i32) {
        self.u8(0xf3);
        self.rex(false, dst.hi(), 0, base.hi());
        self.u8(0x0f);
        self.u8(0x7e);
        self.modrm_base_disp(dst.low3(), base, disp);
    }

    fn movq_mem_xmm(&mut self, base: HostReg, disp: i32, src: HostXmm) {
        self.u8(0x66);
        self.rex(false, src.hi(), 0, base.hi());
        self.u8(0x0f);
        self.u8(0xd6);
        self.modrm_base_disp(src.low3(), base, disp);
    }

    fn movq_xmm_sib(&mut self, dst: HostXmm, base: HostReg, index: HostReg) {
        self.u8(0xf3);
        self.rex(false, dst.hi(), index.hi(), base.hi());
        self.u8(0x0f);
        self.u8(0x7e);
        self.modrm_sib_disp(dst.low3(), base, index, 0, 0);
    }

    fn movq_sib_xmm(&mut self, base: HostReg, index: HostReg, src: HostXmm) {
        self.u8(0x66);
        self.rex(false, src.hi(), index.hi(), base.hi());
        self.u8(0x0f);
        self.u8(0xd6);
        self.modrm_sib_disp(src.low3(), base, index, 0, 0);
    }

    fn movd_xmm_r32(&mut self, dst: HostXmm, src: HostReg) {
        self.u8(0x66);
        self.rex(false, dst.hi(), 0, src.hi());
        self.u8(0x0f);
        self.u8(0x6e);
        self.modrm_rr(dst.low3(), src.low3());
    }

    fn movd_r32_xmm(&mut self, dst: HostReg, src: HostXmm) {
        self.u8(0x66);
        self.rex(false, src.hi(), 0, dst.hi());
        self.u8(0x0f);
        self.u8(0x7e);
        self.modrm_rr(src.low3(), dst.low3());
    }

    fn movq_xmm_r64(&mut self, dst: HostXmm, src: HostReg) {
        self.u8(0x66);
        self.rex(true, dst.hi(), 0, src.hi());
        self.u8(0x0f);
        self.u8(0x6e);
        self.modrm_rr(dst.low3(), src.low3());
    }

    fn movq_r64_xmm(&mut self, dst: HostReg, src: HostXmm) {
        self.u8(0x66);
        self.rex(true, src.hi(), 0, dst.hi());
        self.u8(0x0f);
        self.u8(0x7e);
        self.modrm_rr(src.low3(), dst.low3());
    }

    fn movd_xmm_sib(&mut self, dst: HostXmm, base: HostReg, index: HostReg) {
        self.u8(0x66);
        self.rex(false, dst.hi(), index.hi(), base.hi());
        self.u8(0x0f);
        self.u8(0x6e);
        self.modrm_sib_disp(dst.low3(), base, index, 0, 0);
    }

    fn movd_sib_xmm(&mut self, base: HostReg, index: HostReg, src: HostXmm) {
        self.u8(0x66);
        self.rex(false, src.hi(), index.hi(), base.hi());
        self.u8(0x0f);
        self.u8(0x7e);
        self.modrm_sib_disp(src.low3(), base, index, 0, 0);
    }

    #[cfg(windows)]
    fn movdqu_mem_xmm(&mut self, base: HostReg, disp: i32, src: HostXmm) {
        self.u8(0xf3);
        self.rex(false, src.hi(), 0, base.hi());
        self.u8(0x0f);
        self.u8(0x7f);
        self.modrm_base_disp(src.low3(), base, disp);
    }

    #[cfg(windows)]
    fn movdqu_xmm_mem(&mut self, dst: HostXmm, base: HostReg, disp: i32) {
        self.u8(0xf3);
        self.rex(false, dst.hi(), 0, base.hi());
        self.u8(0x0f);
        self.u8(0x6f);
        self.modrm_base_disp(dst.low3(), base, disp);
    }

    fn finish(mut self) -> Vec<u8> {
        for fixup in self.fixups {
            let target_pos = self.labels[fixup.target.0].expect("all labels must be bound");
            let next_ip = fixup.patch_offset + 4;
            let rel = (target_pos as isize - next_ip as isize) as i32;
            self.code[fixup.patch_offset..fixup.patch_offset + 4]
                .copy_from_slice(&rel.to_le_bytes());
        }
        self.code
    }
}

/// x86 condition code (low nibble of `0F 8x` / `0F 9x`).
fn x64_cc(cond: Cond) -> Option<u8> {
    Some(match cond {
        Cond::O => 0x0,
        Cond::No => 0x1,
        Cond::B => 0x2,
        Cond::Ae => 0x3,
        Cond::E => 0x4,
        Cond::Ne => 0x5,
        Cond::Be => 0x6,
        Cond::A => 0x7,
        Cond::S => 0x8,
        Cond::Ns => 0x9,
        Cond::P => 0xa,
        Cond::Np => 0xb,
        Cond::L => 0xc,
        Cond::Ge => 0xd,
        Cond::Le => 0xe,
        Cond::G => 0xf,
        Cond::Ecxz | Cond::Cxz => return None,
    })
}

/// Conservative check: could `block` read incoming arithmetic EFLAGS before overwriting all 6?
fn block_may_read_entry_flags(block: &CompiledBlock) -> bool {
    let mut overwritten_all = false;
    let mut reads_before_overwrite = false;
    for &op in block.ops.iter() {
        if !overwritten_all && !reads_before_overwrite {
            match op {
                MicroOp::AddR32R32 { flags: true, .. }
                | MicroOp::AddR32Imm { flags: true, .. }
                | MicroOp::AddR32Mem32 { flags: true, .. }
                | MicroOp::AddMem32R32 { flags: true, .. }
                | MicroOp::SubR32R32 { flags: true, .. }
                | MicroOp::SubR32Imm { flags: true, .. }
                | MicroOp::SubR32Mem32 { flags: true, .. }
                | MicroOp::SubMem32R32 { flags: true, .. }
                | MicroOp::CmpR32R32 { .. }
                | MicroOp::CmpR32Imm { .. }
                | MicroOp::CmpR32Mem32 { .. }
                | MicroOp::AndR32R32 { flags: true, .. }
                | MicroOp::AndR32Imm { flags: true, .. }
                | MicroOp::OrR32R32 { flags: true, .. }
                | MicroOp::OrR32Imm { flags: true, .. }
                | MicroOp::XorR32R32 { flags: true, .. }
                | MicroOp::XorR32Imm { flags: true, .. }
                | MicroOp::TestR32R32 { .. }
                | MicroOp::TestR32Imm { .. } => {
                    overwritten_all = true;
                }
                MicroOp::IncR32 { flags: true, .. }
                | MicroOp::DecR32 { flags: true, .. }
                | MicroOp::IncMem32 { flags: true, .. }
                | MicroOp::DecMem32 { flags: true, .. }
                | MicroOp::ShlR32Imm { flags: true, .. }
                | MicroOp::ShrR32Imm { flags: true, .. }
                | MicroOp::SarR32Imm { flags: true, .. } => {
                    reads_before_overwrite = true;
                }
                MicroOp::Cold(idx) => match block.cold[idx as usize] {
                    ColdOp::Alu {
                        op: super::ir::AluOp::Adc | super::ir::AluOp::Sbb,
                        ..
                    }
                    | ColdOp::Pushfd
                    | ColdOp::Cmc
                    | ColdOp::IncDec { flags: true, .. }
                    | ColdOp::Shift { .. }
                    | ColdOp::Mul { .. }
                    | ColdOp::Trap(_) => {
                        reads_before_overwrite = true;
                    }
                    ColdOp::Alu { flags: true, .. }
                    | ColdOp::Alu {
                        op: super::ir::AluOp::Cmp,
                        ..
                    }
                    | ColdOp::Logic { flags: true, .. }
                    | ColdOp::Logic {
                        op: super::ir::LogicOp::Test,
                        ..
                    }
                    | ColdOp::Neg { flags: true, .. }
                    | ColdOp::Popfd => {
                        overwritten_all = true;
                    }
                    _ => {}
                },
                _ => {}
            }
        }
    }
    if reads_before_overwrite {
        return true;
    }
    if overwritten_all {
        return false;
    }
    // Reached terminator without overwriting all flags: conservative true unless
    // terminator is an unconditional branch to another block (still conservative true).
    true
}

enum SlowStub {
    Read {
        slow_label: Label,
        done_label: Label,
        width: Width,
        fault_ip: u32,
        dest: ReadDest,
    },
    Write {
        slow_label: Label,
        done_label: Label,
        width: Width,
        fault_ip: u32,
        smc_next_ip: Option<u32>,
        smc_step_refund: i32,
        src: WriteSrc,
    },
    StepLimit {
        label: Label,
        block_ip: u32,
        step_refund: i32,
    },
    Rmw32 {
        slow_label: Label,
        done_label: Label,
        kind: Rmw32Kind,
        flags: bool,
        fault_ip: u32,
        smc_next_ip: u32,
        smc_step_refund: i32,
    },
}

#[derive(Clone, Copy)]
enum Rmw32Kind {
    Add(HostReg),
    Sub(HostReg),
    Inc,
    Dec,
}

#[derive(Clone, Copy)]
enum ReadDest {
    Gpr32(HostReg),
    Xmm32(HostXmm),
    Xmm64(HostXmm),
    Simd64(SimdOp, HostXmm),
}

#[derive(Clone, Copy)]
enum WriteSrc {
    Gpr32(HostReg),
    Imm32(u32),
    Xmm32(HostXmm),
    Xmm64(HostXmm),
}

struct RegionCompiler {
    e: Emitter,
    epilogue: Label,
    trampoline_io: Label,
    trampoline_cold: Label,
    stubs: Vec<SlowStub>,
    host_flags: HostFlags,
}
impl RegionCompiler {
    fn new() -> Self {
        let mut e = Emitter::new();
        let epilogue = e.new_label();
        let trampoline_io = e.new_label();
        let trampoline_cold = e.new_label();
        Self {
            e,
            epilogue,
            trampoline_io,
            trampoline_cold,
            stubs: Vec::new(),
            host_flags: HostFlags::InMemory,
        }
    }

    fn emit_prologue(&mut self) {
        // Save callee-saved registers & align stack to 16 bytes (RSP % 16 == 0).
        // On entry, `call` pushed 8 bytes -> RSP % 16 == 8.
        // Pushing 6 regs (48 bytes) -> RSP % 16 == 8 -> sub rsp, 8 aligns to 16!
        #[cfg(not(windows))]
        {
            self.e.push_r64(HostReg::RBX);
            self.e.push_r64(HostReg::RBP);
            self.e.push_r64(HostReg::R12);
            self.e.push_r64(HostReg::R13);
            self.e.push_r64(HostReg::R14);
            self.e.push_r64(HostReg::R15);
            self.e.sub_r64_imm(HostReg::RSP, 8);
            self.e.mov_r64_r64(CTX, HostReg::RDI);
        }
        #[cfg(windows)]
        {
            // Pushing 8 regs (64 bytes) -> RSP % 16 == 8 -> sub rsp, 40 (8 align + 32 for XMM6/XMM7).
            self.e.push_r64(HostReg::RBX);
            self.e.push_r64(HostReg::RBP);
            self.e.push_r64(HostReg::RDI);
            self.e.push_r64(HostReg::RSI);
            self.e.push_r64(HostReg::R12);
            self.e.push_r64(HostReg::R13);
            self.e.push_r64(HostReg::R14);
            self.e.push_r64(HostReg::R15);
            self.e.sub_r64_imm(HostReg::RSP, 40);
            self.e.movdqu_mem_xmm(HostReg::RSP, 0, HostXmm(6));
            self.e.movdqu_mem_xmm(HostReg::RSP, 16, HostXmm(7));
            self.e.mov_r64_r64(CTX, HostReg::RCX);
        }

        // Load all 8 guest GPRs, 8 MMX regs, and steps_remaining from JitContext.
        for i in 0..8u8 {
            self.e
                .mov_r32_mem(HostReg(8 + i), CTX, OFF_REGS + i32::from(i) * 4);
        }
        for i in 0..8u8 {
            self.e
                .movq_xmm_mem(HostXmm(i), CTX, OFF_MMX + i32::from(i) * 8);
        }
        self.e.mov_r64_mem(STEPS, CTX, OFF_STEPS);
    }

    fn emit_epilogue_and_trampolines(&mut self) {
        // --- Shared Epilogue ---
        self.e.bind(self.epilogue);
        for i in 0..8u8 {
            self.e
                .mov_mem_r32(CTX, OFF_REGS + i32::from(i) * 4, HostReg(8 + i));
        }
        for i in 0..8u8 {
            self.e
                .movq_mem_xmm(CTX, OFF_MMX + i32::from(i) * 8, HostXmm(i));
        }
        self.e.mov_mem_r64(CTX, OFF_STEPS, STEPS);
        #[cfg(not(windows))]
        {
            self.e.add_r64_imm(HostReg::RSP, 8);
            self.e.pop_r64(HostReg::R15);
            self.e.pop_r64(HostReg::R14);
            self.e.pop_r64(HostReg::R13);
            self.e.pop_r64(HostReg::R12);
            self.e.pop_r64(HostReg::RBP);
            self.e.pop_r64(HostReg::RBX);
            self.e.ret();
        }
        #[cfg(windows)]
        {
            self.e.movdqu_xmm_mem(HostXmm(6), HostReg::RSP, 0);
            self.e.movdqu_xmm_mem(HostXmm(7), HostReg::RSP, 16);
            self.e.add_r64_imm(HostReg::RSP, 40);
            self.e.pop_r64(HostReg::R15);
            self.e.pop_r64(HostReg::R14);
            self.e.pop_r64(HostReg::R13);
            self.e.pop_r64(HostReg::R12);
            self.e.pop_r64(HostReg::RSI);
            self.e.pop_r64(HostReg::RDI);
            self.e.pop_r64(HostReg::RBP);
            self.e.pop_r64(HostReg::RBX);
            self.e.ret();
        }

        // --- Shared IO Trampoline ---
        // Input: RAX = helper_fn, RSI = arg1, RDX = arg2, RCX = arg3.
        // Saves caller-saved guest regs (R8..R11 + XMM0..XMM7), calls helper(CTX, arg1, arg2, arg3),
        // restores them, returns helper result in RAX.
        self.e.bind(self.trampoline_io);
        for i in 0..4u8 {
            self.e
                .mov_mem_r32(CTX, OFF_REGS + i32::from(i) * 4, HostReg(8 + i));
        }
        for i in 0..8u8 {
            self.e
                .movq_mem_xmm(CTX, OFF_MMX + i32::from(i) * 8, HostXmm(i));
        }
        #[cfg(not(windows))]
        {
            // call pushed 8 bytes -> RSP % 16 == 8 -> sub rsp, 8 aligns to 16.
            self.e.sub_r64_imm(HostReg::RSP, 8);
            self.e.mov_r64_r64(HostReg::RDI, CTX);
            // RSI, RDX, RCX already hold arg1, arg2, arg3!
            self.e.call_r64(HostReg::RAX);
            self.e.add_r64_imm(HostReg::RSP, 8);
        }
        #[cfg(windows)]
        {
            // Win64 args: RCX = ctx, RDX = arg1 (from RSI), R8 = arg2 (from RDX), R9 = arg3 (from RCX)
            self.e.mov_r64_r64(HostReg::R9, HostReg::RCX);
            self.e.mov_r64_r64(HostReg::R8, HostReg::RDX);
            self.e.mov_r64_r64(HostReg::RDX, HostReg::RSI);
            self.e.mov_r64_r64(HostReg::RCX, CTX);
            // 8 align + 32 shadow space = 40 bytes.
            self.e.sub_r64_imm(HostReg::RSP, 40);
            self.e.call_r64(HostReg::RAX);
            self.e.add_r64_imm(HostReg::RSP, 40);
        }
        for i in 0..4u8 {
            self.e
                .mov_r32_mem(HostReg(8 + i), CTX, OFF_REGS + i32::from(i) * 4);
        }
        for i in 0..8u8 {
            self.e
                .movq_xmm_mem(HostXmm(i), CTX, OFF_MMX + i32::from(i) * 8);
        }
        self.e.ret();

        // --- Shared Cold Trampoline ---
        // Same calling convention, but syncs ALL 8 guest GPRs, 8 MMX regs, and STEPS.
        self.e.bind(self.trampoline_cold);
        for i in 0..8u8 {
            self.e
                .mov_mem_r32(CTX, OFF_REGS + i32::from(i) * 4, HostReg(8 + i));
        }
        for i in 0..8u8 {
            self.e
                .movq_mem_xmm(CTX, OFF_MMX + i32::from(i) * 8, HostXmm(i));
        }
        self.e.mov_mem_r64(CTX, OFF_STEPS, STEPS);
        #[cfg(not(windows))]
        {
            self.e.sub_r64_imm(HostReg::RSP, 8);
            self.e.mov_r64_r64(HostReg::RDI, CTX);
            self.e.call_r64(HostReg::RAX);
            self.e.add_r64_imm(HostReg::RSP, 8);
        }
        #[cfg(windows)]
        {
            self.e.mov_r64_r64(HostReg::R9, HostReg::RCX);
            self.e.mov_r64_r64(HostReg::R8, HostReg::RDX);
            self.e.mov_r64_r64(HostReg::RDX, HostReg::RSI);
            self.e.mov_r64_r64(HostReg::RCX, CTX);
            self.e.sub_r64_imm(HostReg::RSP, 40);
            self.e.call_r64(HostReg::RAX);
            self.e.add_r64_imm(HostReg::RSP, 40);
        }
        for i in 0..8u8 {
            self.e
                .mov_r32_mem(HostReg(8 + i), CTX, OFF_REGS + i32::from(i) * 4);
        }
        for i in 0..8u8 {
            self.e
                .movq_xmm_mem(HostXmm(i), CTX, OFF_MMX + i32::from(i) * 8);
        }
        self.e.mov_r64_mem(STEPS, CTX, OFF_STEPS);
        self.e.ret();
    }

    fn flush_flags(&mut self) {
        match self.host_flags {
            HostFlags::InMemory => {}
            HostFlags::InHostExact => {
                self.e.pushfq();
                self.e.pop_r64(HostReg::RAX);
                self.e.and_r32_imm(HostReg::RAX, ALU_FLAG_MASK);
                self.e.mov_mem_r32(CTX, OFF_EFLAGS, HostReg::RAX);
                self.host_flags = HostFlags::InMemory;
            }
            HostFlags::InHostLogic => {
                self.e.pushfq();
                self.e.pop_r64(HostReg::RAX);
                self.e.and_r32_imm(HostReg::RAX, ALU_FLAG_MASK & !AF);
                self.e.mov_mem_r32(CTX, OFF_EFLAGS, HostReg::RAX);
                self.host_flags = HostFlags::InMemory;
            }
        }
    }

    fn load_host_flags_from_mem(&mut self) {
        if self.host_flags == HostFlags::InMemory {
            self.e.mov_r32_mem(HostReg::RAX, CTX, OFF_EFLAGS);
            self.e.push_r64(HostReg::RAX);
            self.e.popfq();
            self.host_flags = HostFlags::InHostExact;
        }
    }

    /// Evaluate guest `MemAddr` into `dst` (32-bit, zero-extended) WITHOUT clobbering RFLAGS.
    fn emit_eval_addr(&mut self, dst: HostReg, addr: MemAddr) {
        let base = addr.base_raw();
        let index = addr.index_raw();
        let disp = addr.displacement_raw() as i32;
        let shift = addr.scale_shift_raw();
        match (base != REG_NONE, index != REG_NONE) {
            (false, false) => self.e.mov_r32_imm(dst, disp as u32),
            (true, false) => {
                let b = HostReg(8 + base);
                if disp == 0 {
                    self.e.mov_r32_r32(dst, b);
                } else {
                    self.e.lea32_base_disp(dst, b, disp);
                }
            }
            (false, true) => {
                let idx = HostReg(8 + index);
                if shift == 0 {
                    if disp == 0 {
                        self.e.mov_r32_r32(dst, idx);
                    } else {
                        self.e.lea32_base_disp(dst, idx, disp);
                    }
                } else {
                    self.e.lea32_index_disp32(dst, idx, shift, disp);
                }
            }
            (true, true) => {
                let b = HostReg(8 + base);
                let idx = HostReg(8 + index);
                self.e.lea32_sib(dst, b, idx, shift, disp);
            }
        }
    }

    /// Clean TLB probe with `RDI = &tlb[idx]`, freeing `RDX` for zero-extended `seg_len` check.
    /// Precondition: `self.host_flags == HostFlags::InMemory` and guest address is in `EAX`.
    fn emit_tlb_probe_clean(&mut self, width: Width, for_write: bool, slow_label: Label) {
        debug_assert!(self.host_flags == HostFlags::InMemory);
        // ECX = page = EAX >> 12
        self.e.mov_r32_r32(HostReg::RCX, HostReg::RAX);
        self.e.shift32_imm(5, HostReg::RCX, 12);
        // EDX = ((page * 0x9e3779b9) >> 24) * 32
        self.e.imul32_rri(HostReg::RDX, HostReg::RCX, 0x9e37_79b9);
        self.e.shift32_imm(5, HostReg::RDX, 24);
        self.e.shift32_imm(4, HostReg::RDX, 5);
        // RDI = &ctx.tlb[idx]
        self.e.mov_r64_mem(HostReg::RDI, CTX, OFF_TLB);
        self.e.rex(true, HostReg::RDI.hi(), HostReg::RDX.hi(), HostReg::RDI.hi());
        self.e.u8(0x8d); // lea rdi, [rdi + rdx]
        self.e.modrm_sib_disp(HostReg::RDI.low3(), HostReg::RDI, HostReg::RDX, 0, 0);
        // Check entry.page == page
        self.e.rex(false, HostReg::RCX.hi(), 0, HostReg::RDI.hi());
        self.e.u8(0x39); // cmp [rdi], ecx
        self.e.modrm_base_disp(HostReg::RCX.low3(), HostReg::RDI, 0);
        self.e.jcc(0x5, slow_label); // jne
        if for_write {
            self.e.cmp_mem32_imm(HostReg::RDI, 4, 0);
            self.e.jcc(0x4, slow_label); // je
        }
        // RSI = (EAX - entry.seg_base) zero-extended to 64-bit
        self.e.mov_r32_r32(HostReg::RSI, HostReg::RAX);
        self.e.rex(false, HostReg::RSI.hi(), 0, HostReg::RDI.hi());
        self.e.u8(0x2b); // sub esi, [rdi + 8]
        self.e.modrm_base_disp(HostReg::RSI.low3(), HostReg::RDI, 8);
        // RCX = rsi + width (64-bit, never overflows)
        self.e
            .lea64_base_disp(HostReg::RCX, HostReg::RSI, width.bytes() as i32);
        // RDX = entry.seg_len (zero-extended 32->64 bit)
        self.e.mov_r32_mem(HostReg::RDX, HostReg::RDI, 12);
        // Compare 64-bit: end <= seg_len
        self.e.cmp_r64_r64(HostReg::RCX, HostReg::RDX);
        self.e.jcc(0x7, slow_label); // ja slow_label (guest addr is STILL intact in EAX!)
        // RDI = entry.host_ptr
        self.e.mov_r64_mem(HostReg::RDI, HostReg::RDI, 16);
    }

    fn emit_simd_rr(&mut self, op: SimdOp, dst: HostXmm, src: HostXmm) {
        use SimdOp::*;
        match op {
            Pxor => self.e.sse_rr(0x66, 0xef, dst, src),
            Por => self.e.sse_rr(0x66, 0xeb, dst, src),
            Pand => self.e.sse_rr(0x66, 0xdb, dst, src),
            Pandn => self.e.sse_rr(0x66, 0xdf, dst, src),
            Paddb => self.e.sse_rr(0x66, 0xfc, dst, src),
            Paddw => self.e.sse_rr(0x66, 0xfd, dst, src),
            Paddd => self.e.sse_rr(0x66, 0xfe, dst, src),
            Psubb => self.e.sse_rr(0x66, 0xf8, dst, src),
            Psubw => self.e.sse_rr(0x66, 0xf9, dst, src),
            Psubd => self.e.sse_rr(0x66, 0xfa, dst, src),
            Pmullw => self.e.sse_rr(0x66, 0xd5, dst, src),
            Pmulhw => self.e.sse_rr(0x66, 0xe5, dst, src),
            Pmulhuw => self.e.sse_rr(0x66, 0xe4, dst, src),
            Punpcklbw => self.e.sse_rr(0x66, 0x60, dst, src),
            Punpcklwd => self.e.sse_rr(0x66, 0x61, dst, src),
            Punpckldq => self.e.sse_rr(0x66, 0x62, dst, src),
            Punpckhbw | Punpckhwd | Punpckhdq => {
                let op2 = match op {
                    Punpckhbw => 0x60,
                    Punpckhwd => 0x61,
                    _ => 0x62,
                };
                self.e.movq_xmm_xmm(HostXmm::XMM8, dst);
                self.e.sse_imm8(0x73, 3, HostXmm::XMM8, 4); // psrldq xmm8, 4
                self.e.movq_xmm_xmm(HostXmm::XMM9, src);
                self.e.sse_imm8(0x73, 3, HostXmm::XMM9, 4); // psrldq xmm9, 4
                self.e.sse_rr(0x66, op2, HostXmm::XMM8, HostXmm::XMM9);
                self.e.movq_xmm_xmm(dst, HostXmm::XMM8);
            }
            Packuswb | Packsswb | Packssdw => {
                let op2 = match op {
                    Packuswb => 0x67,
                    Packsswb => 0x63,
                    _ => 0x6b,
                };
                // Merge low 64 bits of dst and src into xmm8, zero xmm9, pack, store low 64 bits.
                self.e.movq_xmm_xmm(HostXmm::XMM8, dst);
                self.e.sse_rr(0x66, 0x6c, HostXmm::XMM8, src); // punpcklqdq xmm8, src
                self.e.sse_rr(0x66, 0xef, HostXmm::XMM9, HostXmm::XMM9); // pxor xmm9, xmm9
                self.e.sse_rr(0x66, op2, HostXmm::XMM8, HostXmm::XMM9);
                self.e.movq_xmm_xmm(dst, HostXmm::XMM8);
            }
            Psrlw | Psrld | Psrlq | Psllw | Pslld | Psllq | Psraw | Psrad => {
                // Copy low 64 bits of shift count into XMM8 (clearing upper 64 bits).
                self.e.movq_xmm_xmm(HostXmm::XMM8, src);
                let op2 = match op {
                    Psrlw => 0xd1,
                    Psrld => 0xd2,
                    Psrlq => 0xd3,
                    Psllw => 0xf1,
                    Pslld => 0xf2,
                    Psllq => 0xf3,
                    Psraw => 0xe1,
                    Psrad => 0xe2,
                    _ => unreachable!(),
                };
                self.e.sse_rr(0x66, op2, dst, HostXmm::XMM8);
            }
        }
    }

    fn emit_simd_imm(&mut self, op: SimdOp, dst: HostXmm, imm: u8) {
        use SimdOp::*;
        match op {
            Psrlw => self.e.sse_imm8(0x71, 2, dst, imm),
            Psrld => self.e.sse_imm8(0x72, 2, dst, imm),
            Psrlq => self.e.sse_imm8(0x73, 2, dst, imm),
            Psllw => self.e.sse_imm8(0x71, 6, dst, imm),
            Pslld => self.e.sse_imm8(0x72, 6, dst, imm),
            Psllq => self.e.sse_imm8(0x73, 6, dst, imm),
            Psraw => self.e.sse_imm8(0x71, 4, dst, imm),
            Psrad => self.e.sse_imm8(0x72, 4, dst, imm),
            _ => {
                self.e.mov_r32_imm(HostReg::RAX, u32::from(imm));
                self.e.movd_xmm_r32(HostXmm::XMM9, HostReg::RAX);
                self.emit_simd_rr(op, dst, HostXmm::XMM9);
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
        let slow = self.e.new_label();
        let done = self.e.new_label();
        self.flush_flags();
        self.emit_eval_addr(HostReg::RAX, addr);
        self.emit_tlb_probe_clean(width, false, slow);
        match (width, dest) {
            (Width::Byte, ReadDest::Gpr32(dst)) => {
                self.e.movzx_r32_sib8(dst, HostReg::RDI, HostReg::RSI);
            }
            (Width::Word, ReadDest::Gpr32(dst)) => {
                self.e.movzx_r32_sib16(dst, HostReg::RDI, HostReg::RSI);
            }
            (Width::Dword, ReadDest::Gpr32(dst)) => {
                self.e.mov_r32_sib(dst, HostReg::RDI, HostReg::RSI, 0);
            }
            (Width::Dword, ReadDest::Xmm32(dst)) => {
                self.e.movd_xmm_sib(dst, HostReg::RDI, HostReg::RSI);
            }
            (Width::Qword, ReadDest::Xmm64(dst)) => {
                self.e.movq_xmm_sib(dst, HostReg::RDI, HostReg::RSI);
            }
            (Width::Qword, ReadDest::Simd64(op, dst)) => {
                self.e.movq_xmm_sib(HostXmm::XMM9, HostReg::RDI, HostReg::RSI);
                self.emit_simd_rr(op, dst, HostXmm::XMM9);
            }
            _ => unreachable!("matched width/dest"),
        }
        self.e.bind(done);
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
        let slow = self.e.new_label();
        let done = self.e.new_label();
        self.flush_flags();
        self.emit_eval_addr(HostReg::RAX, addr);
        self.emit_tlb_probe_clean(width, true, slow);
        match (width, src) {
            (Width::Dword, WriteSrc::Gpr32(reg)) => {
                self.e.mov_sib32_r32(HostReg::RDI, HostReg::RSI, reg);
            }
            (Width::Dword, WriteSrc::Imm32(imm)) => {
                self.e.mov_r32_imm(HostReg::RAX, imm);
                self.e.mov_sib32_r32(HostReg::RDI, HostReg::RSI, HostReg::RAX);
            }
            (Width::Dword, WriteSrc::Xmm32(xmm)) => {
                self.e.movd_sib_xmm(HostReg::RDI, HostReg::RSI, xmm);
            }
            (Width::Qword, WriteSrc::Xmm64(xmm)) => {
                self.e.movq_sib_xmm(HostReg::RDI, HostReg::RSI, xmm);
            }
            (Width::Byte, WriteSrc::Gpr32(reg)) => {
                self.e.mov_sib8_r8(HostReg::RDI, HostReg::RSI, reg);
            }
            (Width::Word, WriteSrc::Gpr32(reg)) => {
                self.e.mov_sib16_r16(HostReg::RDI, HostReg::RSI, reg);
            }
            _ => unreachable!("matched width/src"),
        }
        self.e.bind(done);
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
        let slow = self.e.new_label();
        let done = self.e.new_label();
        self.flush_flags();
        self.emit_eval_addr(HostReg::RAX, addr);
        self.emit_tlb_probe_clean(Width::Dword, true, slow);
        match kind {
            Rmw32Kind::Add(src) => {
                self.e.add_sib32_r32(HostReg::RDI, HostReg::RSI, src);
            }
            Rmw32Kind::Sub(src) => {
                self.e.sub_sib32_r32(HostReg::RDI, HostReg::RSI, src);
            }
            Rmw32Kind::Inc => {
                if flags {
                    self.e.bt_mem32_imm(CTX, OFF_EFLAGS, 0);
                }
                self.e.inc_sib32(HostReg::RDI, HostReg::RSI);
            }
            Rmw32Kind::Dec => {
                if flags {
                    self.e.bt_mem32_imm(CTX, OFF_EFLAGS, 0);
                }
                self.e.dec_sib32(HostReg::RDI, HostReg::RSI);
            }
        }
        self.e.bind(done);
        if flags {
            self.host_flags = HostFlags::InHostExact;
        }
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
                self.e
                    .mov_r32_r32(HostReg::from_guest(dst), HostReg::from_guest(src));
            }
            MicroOp::MovR32Imm { dst, imm } => {
                self.e.mov_r32_imm(HostReg::from_guest(dst), imm);
            }
            MicroOp::MovR32Mem32 { dst, addr } => {
                self.emit_mem_read(
                    addr,
                    Width::Dword,
                    fault_ip,
                    ReadDest::Gpr32(HostReg::from_guest(dst)),
                );
            }
            MicroOp::MovMem32R32 { addr, src } => {
                self.emit_mem_write(
                    addr,
                    Width::Dword,
                    fault_ip,
                    Some(next_ip),
                    smc_step_refund,
                    WriteSrc::Gpr32(HostReg::from_guest(src)),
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
                    ReadDest::Gpr32(HostReg::from_guest(dst)),
                );
            }
            MicroOp::MovzxR32Mem16 { dst, addr } => {
                self.emit_mem_read(
                    addr,
                    Width::Word,
                    fault_ip,
                    ReadDest::Gpr32(HostReg::from_guest(dst)),
                );
            }
            MicroOp::Lea32 { dst, addr } => {
                self.emit_eval_addr(HostReg::from_guest(dst), addr);
            }
            MicroOp::PushR32(src) => {
                // Decrement ESP first (matches interpreter push semantics).
                self.e.lea32_base_disp(
                    HostReg::from_guest(RegSlot::ESP),
                    HostReg::from_guest(RegSlot::ESP),
                    -4,
                );
                let esp_addr = MemAddr::new(Some(RegSlot::ESP), None, 1, 0).unwrap();
                self.emit_mem_write(
                    esp_addr,
                    Width::Dword,
                    fault_ip,
                    Some(next_ip),
                    smc_step_refund,
                    WriteSrc::Gpr32(HostReg::from_guest(src)),
                );
            }
            MicroOp::PopR32(dst) => {
                let esp_addr = MemAddr::new(Some(RegSlot::ESP), None, 1, 0).unwrap();
                self.emit_mem_read(
                    esp_addr,
                    Width::Dword,
                    fault_ip,
                    ReadDest::Gpr32(HostReg::RAX),
                );
                self.e.lea32_base_disp(
                    HostReg::from_guest(RegSlot::ESP),
                    HostReg::from_guest(RegSlot::ESP),
                    4,
                );
                self.e.mov_r32_r32(HostReg::from_guest(dst), HostReg::RAX);
            }
            MicroOp::MovdMmR32 { dst, src } => {
                self.e
                    .movd_xmm_r32(HostXmm::from_guest(dst), HostReg::from_guest(src));
            }
            MicroOp::MovdR32Mm { dst, src } => {
                self.e
                    .movd_r32_xmm(HostReg::from_guest(dst), HostXmm::from_guest(src));
            }
            MicroOp::MovdMmMem32 { dst, addr } => {
                self.emit_mem_read(
                    addr,
                    Width::Dword,
                    fault_ip,
                    ReadDest::Xmm32(HostXmm::from_guest(dst)),
                );
            }
            MicroOp::MovdMem32Mm { addr, src } => {
                self.emit_mem_write(
                    addr,
                    Width::Dword,
                    fault_ip,
                    Some(next_ip),
                    smc_step_refund,
                    WriteSrc::Xmm32(HostXmm::from_guest(src)),
                );
            }
            MicroOp::MovqMmMm { dst, src } => {
                self.e
                    .movq_xmm_xmm(HostXmm::from_guest(dst), HostXmm::from_guest(src));
            }
            MicroOp::MovqMmMem64 { dst, addr } => {
                self.emit_mem_read(
                    addr,
                    Width::Qword,
                    fault_ip,
                    ReadDest::Xmm64(HostXmm::from_guest(dst)),
                );
            }
            MicroOp::MovqMem64Mm { addr, src } => {
                self.emit_mem_write(
                    addr,
                    Width::Qword,
                    fault_ip,
                    Some(next_ip),
                    smc_step_refund,
                    WriteSrc::Xmm64(HostXmm::from_guest(src)),
                );
            }
            MicroOp::SimdMmMm { op, dst, src } => {
                self.emit_simd_rr(op, HostXmm::from_guest(dst), HostXmm::from_guest(src));
            }
            MicroOp::SimdMmMem { op, dst, addr } => {
                self.emit_mem_read(
                    addr,
                    Width::Qword,
                    fault_ip,
                    ReadDest::Simd64(op, HostXmm::from_guest(dst)),
                );
            }
            MicroOp::SimdMmImm { op, dst, imm } => {
                self.emit_simd_imm(op, HostXmm::from_guest(dst), imm);
            }
            MicroOp::AddR32R32 { dst, src, flags } => {
                let d = HostReg::from_guest(dst);
                let s = HostReg::from_guest(src);
                if flags {
                    self.e.add_r32_r32(d, s);
                    self.host_flags = HostFlags::InHostExact;
                } else {
                    self.e.lea32_sib(d, d, s, 0, 0);
                }
            }
            MicroOp::AddR32Imm { dst, imm, flags } => {
                let d = HostReg::from_guest(dst);
                if flags {
                    self.e.add_r32_imm(d, imm);
                    self.host_flags = HostFlags::InHostExact;
                } else {
                    self.e.lea32_base_disp(d, d, imm as i32);
                }
            }
            MicroOp::AddR32Mem32 { dst, addr, flags } => {
                self.emit_mem_read(addr, Width::Dword, fault_ip, ReadDest::Gpr32(HostReg::RAX));
                let d = HostReg::from_guest(dst);
                if flags {
                    self.e.add_r32_r32(d, HostReg::RAX);
                    self.host_flags = HostFlags::InHostExact;
                } else {
                    self.e.lea32_sib(d, d, HostReg::RAX, 0, 0);
                }
            }
            MicroOp::AddMem32R32 { addr, src, flags } => {
                self.emit_mem_rmw32(
                    addr,
                    Rmw32Kind::Add(HostReg::from_guest(src)),
                    flags,
                    fault_ip,
                    next_ip,
                    smc_step_refund,
                );
            }
            MicroOp::SubR32R32 { dst, src, flags } => {
                let d = HostReg::from_guest(dst);
                let s = HostReg::from_guest(src);
                if !flags {
                    self.flush_flags();
                }
                self.e.sub_r32_r32(d, s);
                if flags {
                    self.host_flags = HostFlags::InHostExact;
                }
            }
            MicroOp::SubR32Imm { dst, imm, flags } => {
                let d = HostReg::from_guest(dst);
                if flags {
                    self.e.sub_r32_imm(d, imm);
                    self.host_flags = HostFlags::InHostExact;
                } else {
                    self.e.lea32_base_disp(d, d, (0u32.wrapping_sub(imm)) as i32);
                }
            }
            MicroOp::SubR32Mem32 { dst, addr, flags } => {
                self.emit_mem_read(addr, Width::Dword, fault_ip, ReadDest::Gpr32(HostReg::RAX));
                let d = HostReg::from_guest(dst);
                self.e.sub_r32_r32(d, HostReg::RAX);
                if flags {
                    self.host_flags = HostFlags::InHostExact;
                }
            }
            MicroOp::SubMem32R32 { addr, src, flags } => {
                self.emit_mem_rmw32(
                    addr,
                    Rmw32Kind::Sub(HostReg::from_guest(src)),
                    flags,
                    fault_ip,
                    next_ip,
                    smc_step_refund,
                );
            }
            MicroOp::CmpR32R32 { lhs, rhs } => {
                self.e
                    .cmp_r32_r32(HostReg::from_guest(lhs), HostReg::from_guest(rhs));
                self.host_flags = HostFlags::InHostExact;
            }
            MicroOp::CmpR32Imm { lhs, imm } => {
                self.e.cmp_r32_imm(HostReg::from_guest(lhs), imm);
                self.host_flags = HostFlags::InHostExact;
            }
            MicroOp::CmpR32Mem32 { lhs, addr } => {
                self.emit_mem_read(addr, Width::Dword, fault_ip, ReadDest::Gpr32(HostReg::RAX));
                self.e.cmp_r32_r32(HostReg::from_guest(lhs), HostReg::RAX);
                self.host_flags = HostFlags::InHostExact;
            }
            MicroOp::IncR32 { dst, flags } => {
                let d = HostReg::from_guest(dst);
                if flags {
                    if self.host_flags == HostFlags::InMemory {
                        // Load saved CF into host CF so hardware `inc` preserves it.
                        self.e.bt_mem32_imm(CTX, OFF_EFLAGS, 0);
                    }
                    self.e.inc_r32(d);
                    self.host_flags = HostFlags::InHostExact;
                } else {
                    self.e.lea32_base_disp(d, d, 1);
                }
            }
            MicroOp::DecR32 { dst, flags } => {
                let d = HostReg::from_guest(dst);
                if flags {
                    if self.host_flags == HostFlags::InMemory {
                        self.e.bt_mem32_imm(CTX, OFF_EFLAGS, 0);
                    }
                    self.e.dec_r32(d);
                    self.host_flags = HostFlags::InHostExact;
                } else {
                    self.e.lea32_base_disp(d, d, -1);
                }
            }
            MicroOp::IncMem32 { addr, flags } => {
                self.emit_mem_rmw32(addr, Rmw32Kind::Inc, flags, fault_ip, next_ip, smc_step_refund);
            }
            MicroOp::DecMem32 { addr, flags } => {
                self.emit_mem_rmw32(addr, Rmw32Kind::Dec, flags, fault_ip, next_ip, smc_step_refund);
            }
            MicroOp::AndR32R32 { dst, src, flags } => {
                if !flags {
                    self.flush_flags();
                }
                self.e
                    .and_r32_r32(HostReg::from_guest(dst), HostReg::from_guest(src));
                if flags {
                    self.host_flags = HostFlags::InHostLogic;
                }
            }
            MicroOp::AndR32Imm { dst, imm, flags } => {
                if !flags {
                    self.flush_flags();
                }
                self.e.and_r32_imm(HostReg::from_guest(dst), imm);
                if flags {
                    self.host_flags = HostFlags::InHostLogic;
                }
            }
            MicroOp::OrR32R32 { dst, src, flags } => {
                if !flags {
                    self.flush_flags();
                }
                self.e
                    .or_r32_r32(HostReg::from_guest(dst), HostReg::from_guest(src));
                if flags {
                    self.host_flags = HostFlags::InHostLogic;
                }
            }
            MicroOp::OrR32Imm { dst, imm, flags } => {
                if !flags {
                    self.flush_flags();
                }
                self.e.or_r32_imm(HostReg::from_guest(dst), imm);
                if flags {
                    self.host_flags = HostFlags::InHostLogic;
                }
            }
            MicroOp::XorR32R32 { dst, src, flags } => {
                if !flags {
                    self.flush_flags();
                }
                self.e
                    .xor_r32_r32(HostReg::from_guest(dst), HostReg::from_guest(src));
                if flags {
                    self.host_flags = HostFlags::InHostLogic;
                }
            }
            MicroOp::XorR32Imm { dst, imm, flags } => {
                if !flags {
                    self.flush_flags();
                }
                self.e.xor_r32_imm(HostReg::from_guest(dst), imm);
                if flags {
                    self.host_flags = HostFlags::InHostLogic;
                }
            }
            MicroOp::TestR32R32 { lhs, rhs } => {
                self.e
                    .test_r32_r32(HostReg::from_guest(lhs), HostReg::from_guest(rhs));
                self.host_flags = HostFlags::InHostLogic;
            }
            MicroOp::TestR32Imm { lhs, imm } => {
                self.e.test_r32_imm(HostReg::from_guest(lhs), imm);
                self.host_flags = HostFlags::InHostLogic;
            }
            MicroOp::ShlR32Imm { dst, count, flags } => {
                if !flags {
                    self.flush_flags();
                    self.e.shift32_imm(4, HostReg::from_guest(dst), count);
                } else {
                    self.emit_shift_flags_call(ShiftOp::Shl, dst, count);
                }
            }
            MicroOp::ShrR32Imm { dst, count, flags } => {
                if !flags {
                    self.flush_flags();
                    self.e.shift32_imm(5, HostReg::from_guest(dst), count);
                } else {
                    self.emit_shift_flags_call(ShiftOp::Shr, dst, count);
                }
            }
            MicroOp::SarR32Imm { dst, count, flags } => {
                if !flags {
                    self.flush_flags();
                    self.e.shift32_imm(7, HostReg::from_guest(dst), count);
                } else {
                    self.emit_shift_flags_call(ShiftOp::Sar, dst, count);
                }
            }
            MicroOp::Cold(idx) => {
                self.flush_flags();
                let global_idx = (cold_base + usize::from(idx)) as u64;
                self.e.mov_r64_imm64(HostReg::RSI, global_idx);
                self.e.mov_r32_imm(HostReg::RDX, fault_ip);
                self.e.mov_r32_imm(HostReg::RCX, 0);
                self.e
                    .mov_r64_imm64(HostReg::RAX, helper_cold as *const () as usize as u64);
                self.e.call_label(self.trampoline_cold);
                // Check error or SMC
                let ok_label = self.e.new_label();
                self.e.cmp_mem32_imm(CTX, OFF_STATUS, 0);
                self.e.jcc(0x4, ok_label); // je ok
                // If SMC, refund remaining steps in block and set exit_ip = next_ip.
                let err_label = self.e.new_label();
                self.e.cmp_mem32_imm(CTX, OFF_STATUS, STATUS_SMC as i8);
                self.e.jcc(0x5, err_label); // jne err_label
                if smc_step_refund != 0 {
                    self.e.add_r64_imm(STEPS, smc_step_refund);
                }
                self.e.mov_mem32_imm(CTX, OFF_EXIT_IP, next_ip);
                self.e.bind(err_label);
                self.e.jmp(self.epilogue);
                self.e.bind(ok_label);
            }
        }
    }

    fn emit_shift_flags_call(&mut self, op: ShiftOp, dst: RegSlot, count: u8) {
        self.flush_flags();
        let packed = u64::from(op as u8) | (u64::from(count) << 8);
        self.e.mov_r64_imm64(HostReg::RSI, packed);
        self.e.mov_r32_imm(HostReg::RDX, u32::from(dst.raw()));
        self.e.mov_r32_imm(HostReg::RCX, 0);
        self.e
            .mov_r64_imm64(HostReg::RAX, helper_shift_flags as *const () as usize as u64);
        self.e.call_label(self.trampoline_cold);
    }

    fn emit_exit_to(&mut self, next_ip: u32, target_label: Option<Label>) {
        self.flush_flags();
        if next_ip == RETURN {
            self.e.mov_mem32_imm(CTX, OFF_STATUS, STATUS_RETURNED);
            self.e.mov_mem32_imm(CTX, OFF_EXIT_IP, RETURN);
            self.e.jmp(self.epilogue);
        } else if let Some(label) = target_label {
            self.e.jmp(label);
        } else {
            self.e.mov_mem32_imm(CTX, OFF_STATUS, STATUS_CONTINUE);
            self.e.mov_mem32_imm(CTX, OFF_EXIT_IP, next_ip);
            self.e.jmp(self.epilogue);
        }
    }

    fn emit_exit_dynamic_eax(&mut self) {
        self.flush_flags();
        self.e.mov_mem_r32(CTX, OFF_EXIT_IP, HostReg::RAX);
        let not_ret = self.e.new_label();
        self.e.cmp_r32_imm(HostReg::RAX, RETURN);
        self.e.jcc(0x5, not_ret); // jne
        self.e.mov_mem32_imm(CTX, OFF_STATUS, STATUS_RETURNED);
        self.e.jmp(self.epilogue);
        self.e.bind(not_ret);
        self.e.mov_mem32_imm(CTX, OFF_STATUS, STATUS_CONTINUE);
        self.e.jmp(self.epilogue);
    }

    fn emit_read_operand_to_eax(&mut self, src: Operand, fault_ip: u32) {
        match src {
            Operand::Reg(view) if view.width == IntWidth::Dword => {
                self.e
                    .mov_r32_r32(HostReg::RAX, HostReg::from_guest(view.slot));
            }
            Operand::Reg(view) => {
                self.flush_flags();
                let packed = u64::from(view.slot.raw())
                    | (u64::from(view.shift) << 8)
                    | (u64::from(view.width.bytes() as u8) << 16);
                self.e.mov_r64_imm64(HostReg::RSI, packed);
                self.e.mov_r32_imm(HostReg::RDX, 0);
                self.e.mov_r32_imm(HostReg::RCX, 0);
                self.e
                    .mov_r64_imm64(HostReg::RAX, helper_read_reg_view as *const () as usize as u64);
                self.e.call_label(self.trampoline_cold);
            }
            Operand::Mem(addr, width) => {
                self.emit_mem_read(addr, width, fault_ip, ReadDest::Gpr32(HostReg::RAX));
            }
            Operand::Imm(v, _) => {
                self.e.mov_r32_imm(HostReg::RAX, v as u32);
            }
            Operand::Mmx(slot) => {
                self.e.movd_r32_xmm(HostReg::RAX, HostXmm::from_guest(slot));
            }
        }
    }

    fn emit_slow_stubs(&mut self) {
        let stubs = std::mem::take(&mut self.stubs);
        for stub in stubs {
            match stub {
                SlowStub::Read {
                    slow_label,
                    done_label,
                    width,
                    fault_ip,
                    dest,
                } => {
                    self.e.bind(slow_label);
                    // EAX already holds guest addr!
                    self.e.mov_r32_r32(HostReg::RSI, HostReg::RAX);
                    self.e.mov_r32_imm(HostReg::RDX, width.bytes() as u32);
                    self.e.mov_r32_imm(HostReg::RCX, fault_ip);
                    self.e
                        .mov_r64_imm64(HostReg::RAX, helper_read as *const () as usize as u64);
                    self.e.call_label(self.trampoline_io);
                    self.e.cmp_mem32_imm(CTX, OFF_STATUS, 0);
                    self.e.jcc(0x5, self.epilogue); // jne epilogue (error)
                    match dest {
                        ReadDest::Gpr32(dst) => {
                            if dst != HostReg::RAX {
                                self.e.mov_r32_r32(dst, HostReg::RAX);
                            }
                        }
                        ReadDest::Xmm32(dst) => {
                            self.e.movd_xmm_r32(dst, HostReg::RAX);
                        }
                        ReadDest::Xmm64(dst) => {
                            self.e.movq_xmm_r64(dst, HostReg::RAX);
                        }
                        ReadDest::Simd64(op, dst) => {
                            self.e.movq_xmm_r64(HostXmm::XMM9, HostReg::RAX);
                            self.emit_simd_rr(op, dst, HostXmm::XMM9);
                        }
                    }
                    self.e.jmp(done_label);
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
                    self.e.bind(slow_label);
                    // EAX holds guest addr.
                    self.e.mov_r32_r32(HostReg::RSI, HostReg::RAX);
                    let width_and_ip = (u64::from(fault_ip) << 32) | (width.bytes() as u64);
                    self.e.mov_r64_imm64(HostReg::RDX, width_and_ip);
                    match src {
                        WriteSrc::Gpr32(reg) => self.e.mov_r32_r32(HostReg::RCX, reg),
                        WriteSrc::Imm32(imm) => self.e.mov_r32_imm(HostReg::RCX, imm),
                        WriteSrc::Xmm32(xmm) => self.e.movd_r32_xmm(HostReg::RCX, xmm),
                        WriteSrc::Xmm64(xmm) => self.e.movq_r64_xmm(HostReg::RCX, xmm),
                    }
                    self.e
                        .mov_r64_imm64(HostReg::RAX, helper_write as *const () as usize as u64);
                    self.e.call_label(self.trampoline_io);
                    let ok_label = self.e.new_label();
                    self.e.cmp_mem32_imm(CTX, OFF_STATUS, 0);
                    self.e.jcc(0x4, ok_label); // je ok
                    let err_label = self.e.new_label();
                    self.e.cmp_mem32_imm(CTX, OFF_STATUS, STATUS_SMC as i8);
                    self.e.jcc(0x5, err_label); // jne err
                    if smc_step_refund != 0 {
                        self.e.add_r64_imm(STEPS, smc_step_refund);
                    }
                    if let Some(ip) = smc_next_ip {
                        self.e.mov_mem32_imm(CTX, OFF_EXIT_IP, ip);
                    }
                    self.e.bind(err_label);
                    self.e.jmp(self.epilogue);
                    self.e.bind(ok_label);
                    self.e.jmp(done_label);
                }
                SlowStub::StepLimit {
                    label,
                    block_ip,
                    step_refund,
                } => {
                    self.e.bind(label);
                    self.e.add_r64_imm(STEPS, step_refund);
                    self.e.mov_mem32_imm(CTX, OFF_STATUS, STATUS_STEP_LIMIT);
                    self.e.mov_mem32_imm(CTX, OFF_EXIT_IP, block_ip);
                    self.e.jmp(self.epilogue);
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
                    self.e.bind(slow_label);
                    // Save guest addr in CTX.exit_ip temporarily while calling helper_read.
                    self.e.mov_mem_r32(CTX, OFF_EXIT_IP, HostReg::RAX);
                    self.e.mov_r32_r32(HostReg::RSI, HostReg::RAX);
                    self.e.mov_r32_imm(HostReg::RDX, 4);
                    self.e.mov_r32_imm(HostReg::RCX, fault_ip);
                    self.e
                        .mov_r64_imm64(HostReg::RAX, helper_read as *const () as usize as u64);
                    self.e.call_label(self.trampoline_io);
                    self.e.cmp_mem32_imm(CTX, OFF_STATUS, 0);
                    self.e.jcc(0x5, self.epilogue); // jne epilogue (read error)
                    // RAX holds read u32. Apply ALU op and save flags if requested.
                    match kind {
                        Rmw32Kind::Add(src) => self.e.add_r32_r32(HostReg::RAX, src),
                        Rmw32Kind::Sub(src) => self.e.sub_r32_r32(HostReg::RAX, src),
                        Rmw32Kind::Inc => {
                            if flags {
                                self.e.bt_mem32_imm(CTX, OFF_EFLAGS, 0);
                            }
                            self.e.inc_r32(HostReg::RAX);
                        }
                        Rmw32Kind::Dec => {
                            if flags {
                                self.e.bt_mem32_imm(CTX, OFF_EFLAGS, 0);
                            }
                            self.e.dec_r32(HostReg::RAX);
                        }
                    }
                    self.e.mov_r32_r32(HostReg::RCX, HostReg::RAX); // value arg3
                    if flags {
                        self.e.pushfq();
                        self.e.pop_r64(HostReg::RDX);
                        self.e.and_r32_imm(HostReg::RDX, ALU_FLAG_MASK);
                        self.e.mov_mem_r32(CTX, OFF_EFLAGS, HostReg::RDX);
                    }
                    self.e.mov_r32_mem(HostReg::RSI, CTX, OFF_EXIT_IP); // addr arg1
                    let width_and_ip = (u64::from(fault_ip) << 32) | 4u64;
                    self.e.mov_r64_imm64(HostReg::RDX, width_and_ip);
                    self.e
                        .mov_r64_imm64(HostReg::RAX, helper_write as *const () as usize as u64);
                    self.e.call_label(self.trampoline_io);
                    let ok_label = self.e.new_label();
                    self.e.cmp_mem32_imm(CTX, OFF_STATUS, 0);
                    self.e.jcc(0x4, ok_label); // je ok
                    let err_label = self.e.new_label();
                    self.e.cmp_mem32_imm(CTX, OFF_STATUS, STATUS_SMC as i8);
                    self.e.jcc(0x5, err_label); // jne err
                    if smc_step_refund != 0 {
                        self.e.add_r64_imm(STEPS, smc_step_refund);
                    }
                    self.e.mov_mem32_imm(CTX, OFF_EXIT_IP, smc_next_ip);
                    self.e.bind(err_label);
                    self.e.jmp(self.epilogue);
                    self.e.bind(ok_label);
                    if flags {
                        // Restore hardware RFLAGS so done_label matches fast-path HostFlags::InHostExact!
                        self.e.mov_r32_mem(HostReg::RAX, CTX, OFF_EFLAGS);
                        self.e.push_r64(HostReg::RAX);
                        self.e.popfq();
                    }
                    self.e.jmp(done_label);
                }
            }
        }
    }
}

/// Compile a connected set of `CompiledBlock`s (entry = `region_blocks[0]`) into a native `JitRegion`.
pub(super) fn compile_region(
    region_blocks: &[(u32, BlockId)],
    all_blocks: &[CompiledBlock],
) -> Result<JitRegion> {
    let mut compiler = RegionCompiler::new();
    let mut block_labels: HashMap<u32, (Label, bool)> = HashMap::with_capacity(region_blocks.len());
    let mut cold_ops = Vec::new();
    let mut cold_bases = Vec::with_capacity(region_blocks.len());
    let mut trap_messages: Vec<Box<str>> = Vec::new();

    for &(ip, id) in region_blocks {
        let block = &all_blocks[id.0 as usize];
        let label = compiler.e.new_label();
        let reads_flags = block_may_read_entry_flags(block);
        block_labels.insert(ip, (label, reads_flags));
        cold_bases.push(cold_ops.len());
        cold_ops.extend_from_slice(&block.cold);
    }

    compiler.emit_prologue();
    // Jump directly into entry block (region_blocks[0]).
    let entry_label = block_labels[&region_blocks[0].0].0;
    compiler.e.jmp(entry_label);

    for (pos, &(start_ip, id)) in region_blocks.iter().enumerate() {
        let block = &all_blocks[id.0 as usize];
        let (label, _) = block_labels[&start_ip];
        let cold_base = cold_bases[pos];
        compiler.e.bind(label);
        compiler.host_flags = HostFlags::InMemory;

        // Per-block step budget check (exact boundary handoff to interpreter).
        let step_bail = compiler.e.new_label();
        compiler.e.sub_r64_imm(STEPS, block.step_count as i32);
        compiler.e.jcc(0x8, step_bail); // js step_bail
        compiler.stubs.push(SlowStub::StepLimit {
            label: step_bail,
            block_ip: start_ip,
            step_refund: block.step_count as i32,
        });

        for (index, &op) in block.ops.iter().enumerate() {
            let fault_ip = block.ips[index];
            let next_ip = block.next_ips[index];
            let smc_refund = (block.step_count as i32) - ((index + 1) as i32);
            compiler.emit_micro(op, fault_ip, next_ip, smc_refund, cold_base);
        }

        let term_ip = *block.ips.last().unwrap_or(&start_ip);
        let lookup = |ip: u32| -> (Option<Label>, bool) {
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
                compiler.emit_read_operand_to_eax(*src, term_ip);
                compiler.emit_exit_dynamic_eax();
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
                        let ecx = HostReg::from_guest(RegSlot::ECX);
                        compiler.e.test_r32_r32(ecx, ecx);
                        if let Some(tl) = taken_lbl {
                            compiler.e.jcc(0x4, tl); // jz taken
                            compiler.emit_exit_to(*fallthrough_ip, fall_lbl);
                        } else {
                            let not_taken = compiler.e.new_label();
                            compiler.e.jcc(0x5, not_taken); // jnz not_taken
                            compiler.emit_exit_to(*taken_ip, None);
                            compiler.e.bind(not_taken);
                            compiler.emit_exit_to(*fallthrough_ip, fall_lbl);
                        }
                    }
                    Cond::Cxz => {
                        compiler.flush_flags();
                        let ecx = HostReg::from_guest(RegSlot::ECX);
                        compiler.e.test_r16_r16(ecx, ecx);
                        if let Some(tl) = taken_lbl {
                            compiler.e.jcc(0x4, tl);
                            compiler.emit_exit_to(*fallthrough_ip, fall_lbl);
                        } else {
                            let not_taken = compiler.e.new_label();
                            compiler.e.jcc(0x5, not_taken);
                            compiler.emit_exit_to(*taken_ip, None);
                            compiler.e.bind(not_taken);
                            compiler.emit_exit_to(*fallthrough_ip, fall_lbl);
                        }
                    }
                    _ => {
                        let cc = x64_cc(*cond).expect("flag condition");
                        compiler.load_host_flags_from_mem();
                        if !taken_reads && !fall_reads && taken_lbl.is_some() {
                            // FAST PATH: neither successor reads incoming flags -> ZERO pushfq/pop!
                            compiler.host_flags = HostFlags::InMemory;
                            compiler.e.jcc(cc, taken_lbl.unwrap());
                            compiler.emit_exit_to(*fallthrough_ip, fall_lbl);
                        } else {
                            // Capture condition in DL, flush flags cleanly, then branch on DL.
                            compiler.e.setcc(cc, HostReg::RDX);
                            compiler.flush_flags();
                            compiler.e.test_r8_r8(HostReg::RDX, HostReg::RDX);
                            if let Some(tl) = taken_lbl {
                                compiler.e.jcc(0x5, tl); // jnz taken
                                compiler.emit_exit_to(*fallthrough_ip, fall_lbl);
                            } else {
                                let not_taken = compiler.e.new_label();
                                compiler.e.jcc(0x4, not_taken); // jz not_taken
                                compiler.emit_exit_to(*taken_ip, None);
                                compiler.e.bind(not_taken);
                                compiler.emit_exit_to(*fallthrough_ip, fall_lbl);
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
                let ecx = HostReg::from_guest(RegSlot::ECX);
                compiler.e.lea32_base_disp(ecx, ecx, -1);
                let exit_fall = compiler.e.new_label();
                compiler.e.test_r32_r32(ecx, ecx);
                compiler.e.jcc(0x4, exit_fall); // jz fallthrough
                match kind {
                    LoopKind::Loop => {}
                    LoopKind::Loope => {
                        compiler.e.bt_mem32_imm(CTX, OFF_EFLAGS, 6); // ZF = bit 6
                        compiler.e.jcc(0x3, exit_fall); // jnc (ZF == 0 -> fallthrough)
                    }
                    LoopKind::Loopne => {
                        compiler.e.bt_mem32_imm(CTX, OFF_EFLAGS, 6);
                        compiler.e.jcc(0x2, exit_fall); // jc (ZF == 1 -> fallthrough)
                    }
                }
                compiler.emit_exit_to(*taken_ip, taken_lbl);
                compiler.e.bind(exit_fall);
                compiler.emit_exit_to(*fallthrough_ip, fall_lbl);
            }
            Terminator::CallDirect {
                target_ip,
                return_ip,
                ..
            } => {
                compiler.flush_flags();
                compiler.e.lea32_base_disp(
                    HostReg::from_guest(RegSlot::ESP),
                    HostReg::from_guest(RegSlot::ESP),
                    -4,
                );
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
                compiler.emit_read_operand_to_eax(*src, term_ip);
                // Preserve target IP across push write using ctx.exit_ip temporarily.
                compiler.e.mov_mem_r32(CTX, OFF_EXIT_IP, HostReg::RAX);
                compiler.e.lea32_base_disp(
                    HostReg::from_guest(RegSlot::ESP),
                    HostReg::from_guest(RegSlot::ESP),
                    -4,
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
                compiler.e.mov_r32_mem(HostReg::RAX, CTX, OFF_EXIT_IP);
                compiler.emit_exit_dynamic_eax();
            }
            Terminator::Ret { pop_bytes } => {
                compiler.flush_flags();
                let esp_addr = MemAddr::new(Some(RegSlot::ESP), None, 1, 0).unwrap();
                compiler.emit_mem_read(esp_addr, Width::Dword, term_ip, ReadDest::Gpr32(HostReg::RAX));
                compiler.e.lea32_base_disp(
                    HostReg::from_guest(RegSlot::ESP),
                    HostReg::from_guest(RegSlot::ESP),
                    4 + (*pop_bytes as i32),
                );
                compiler.emit_exit_dynamic_eax();
            }
            Terminator::Trap { ip, message } => {
                compiler.flush_flags();
                let owned: Box<str> = message.clone();
                let ptr = owned.as_ptr() as u64;
                let len = owned.len() as u64;
                trap_messages.push(owned);
                compiler.e.mov_r32_imm(HostReg::RSI, *ip);
                compiler.e.mov_r64_imm64(HostReg::RDX, ptr);
                compiler.e.mov_r64_imm64(HostReg::RCX, len);
                compiler
                    .e
                    .mov_r64_imm64(HostReg::RAX, helper_trap as *const () as usize as u64);
                compiler.e.call_label(compiler.trampoline_cold);
                compiler.e.jmp(compiler.epilogue);
            }
        }
    }

    compiler.emit_slow_stubs();
    compiler.emit_epilogue_and_trampolines();
    let code = compiler.e.finish();
    let buffer = ExecBuffer::allocate(&code)?;
    Ok(JitRegion {
        buffer,
        cold_ops: cold_ops.into_boxed_slice(),
        _trap_messages: trap_messages.into_boxed_slice(),
    })
}
