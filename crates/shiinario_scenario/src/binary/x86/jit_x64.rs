//! Static-register-mapped x86-64 + SSE2 template JIT compiler powered by `dynasm-rs`.
//!
//! Host register allocation (identical across SysV and Win64 inside the JIT body):
//! - Guest EAX..EDI  -> R8D..R15D  (R12..R15 are callee-saved; upper 32 bits always zero)
//! - Guest vector bank:
//!   - No XMM in region: Guest MM0..MM7 -> XMM0..XMM7 (XMM8..XMM9 scratch)
//!   - XMM only: Guest XMM0..XMM7 -> XMM0..XMM7 (XMM8..XMM9 scratch)
//!   - Both XMM and MMX: Guest XMM0..XMM7 -> XMM0..XMM7 (XMM8..XMM9 scratch;
//!     MM0..MM7 stay in `[rbx + OFF_MMX]`, temps XMM10..XMM11)
//! - `&mut JitContext` -> RBX (callee-saved)
//! - `steps_remaining` -> RBP (callee-saved)
//! - Scratch GPRs    -> RAX, RCX, RDX, RSI, RDI
use super::ir::{
    AddSubOp, AluOp, BlockId, CompiledBlock, Cond, HotBinOp, HotShiftOp, IntWidth, LogicOp,
    LoopKind, MemAddr, MicroOp, MmxSlot, Operand, REG_NONE, RegSlot, ShiftOp, SimdOp, Terminator,
    XmmAluOp, XmmOp, XmmShiftImmOp, XmmSlot,
};
use super::jit::{
    ExecBuffer, JitRegion, OFF_EFLAGS, OFF_EXIT_IP, OFF_MMX, OFF_READ_SEG, OFF_REGS, OFF_STACK_PTR,
    OFF_STATUS, OFF_STEPS, OFF_WRITE_SEG, OFF_XMM, OFF_XMM_SCRATCH, RegionPlan, STATUS_CONTINUE,
    STATUS_RETURNED, STATUS_SMC, STATUS_STEP_LIMIT, helper_cold, helper_read, helper_read_reg_view,
    helper_read128, helper_shift_flags, helper_trap, helper_write, helper_write128,
};
use super::memory::{AccessWidth, STACK_BASE, STACK_SIZE};
use super::{AF, ALU_FLAG_MASK, CF, OF, PF, RETURN, SF, ZF};
use anyhow::{Result, anyhow};
use dynasm::dynasm;
use dynasmrt::{DynamicLabel, DynasmApi, DynasmLabelApi, x64::Assembler};
use std::collections::HashMap;

macro_rules! asm {
    ($ops:expr; $($t:tt)*) => {
        dynasm!($ops ; .arch x64 ; $($t)*)
    };
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct HostReg(u8);
impl HostReg {
    const RAX: Self = Self(0);
    const RSI: Self = Self(6);

    #[inline(always)]
    const fn raw(self) -> u8 {
        self.0
    }
    #[inline(always)]
    const fn from_guest(slot: RegSlot) -> Self {
        Self(8 + slot.raw())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct HostXmm(u8);
impl HostXmm {
    #[inline(always)]
    const fn raw(self) -> u8 {
        self.0
    }
    #[inline(always)]
    const fn from_mmx(slot: MmxSlot) -> Self {
        Self(slot.index() as u8)
    }
    #[inline(always)]
    const fn from_xmm(slot: XmmSlot) -> Self {
        Self(slot.raw())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum VectorMap {
    MmxInRegs,
    XmmInRegs,
    XmmInRegsMmxInMem,
}
impl VectorMap {
    const fn from_plan(plan: &RegionPlan) -> Self {
        match (plan.uses_xmm, plan.uses_mmx) {
            (false, _) => Self::MmxInRegs,
            (true, false) => Self::XmmInRegs,
            (true, true) => Self::XmmInRegsMmxInMem,
        }
    }
    const fn xmm_in_regs(self) -> bool {
        matches!(self, Self::XmmInRegs | Self::XmmInRegsMmxInMem)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HostFlags {
    InMemory,
    InHostExact,
    InHostLogic,
}

enum SlowStub {
    Read {
        slow_label: DynamicLabel,
        done_label: DynamicLabel,
        width: AccessWidth,
        fault_ip: u32,
        dest: ReadDest,
        slot_tag: u8,
        addr: MemAddr,
    },
    Write {
        slow_label: DynamicLabel,
        done_label: DynamicLabel,
        width: AccessWidth,
        fault_ip: u32,
        smc_next_ip: Option<u32>,
        smc_step_refund: i32,
        slot_tag: u8,
        addr: MemAddr,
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
        slot_tag: u8,
        addr: MemAddr,
    },
    StaticTrap {
        label: DynamicLabel,
        fault_ip: u32,
        message: &'static str,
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
    Gpr8Low(HostReg),
    Xmm32(HostXmm),
    Xmm64(HostXmm),
    Xmm128(HostXmm),
    Simd64(SimdOp, HostXmm),
    XmmAlu128(XmmAluOp, HostXmm),
    MmxMem32(MmxSlot),
    MmxMem64(MmxSlot),
    Simd64MemDst(SimdOp, MmxSlot),
}

#[derive(Clone, Copy)]
enum WriteSrc {
    Gpr32(HostReg),
    Imm32(u32),
    Xmm32(HostXmm),
    Xmm64(HostXmm),
    Xmm128(HostXmm),
    MmxMem32(MmxSlot),
    MmxMem64(MmxSlot),
}

fn host_supports_lahf() -> bool {
    let max_ext = std::arch::x86_64::__cpuid(0x8000_0000).eax;
    max_ext >= 0x8000_0001 && (std::arch::x86_64::__cpuid(0x8000_0001).ecx & 1) != 0
}

/// Map a guest `MemAddr` to its per-base-register segment cache slot (`0..=8`).
/// Slots `0..=7` correspond to guest `EAX..EDI`; slot `8` handles base-less addresses.
#[inline(always)]
fn seg_cache_slot(addr: MemAddr) -> usize {
    let base = addr.base_raw();
    if base != REG_NONE {
        usize::from(base)
    } else {
        8
    }
}

/// Segment cache tag passed to slow-path helpers: `0` for direct-stack accesses, `1..=9` for slots `0..=8`.
#[inline(always)]
fn seg_slot_tag(addr: MemAddr) -> u8 {
    if addr.base_raw() == RegSlot::ESP.raw() && addr.index_raw() == REG_NONE {
        0
    } else {
        (seg_cache_slot(addr) + 1) as u8
    }
}

/// Intra-block cache of the last non-stack, non-SIB segment read probe.
///
/// Invariant when `Some(cache)`:
/// - Either the establishing read took its fast path, so `RDI` holds `seg.host_ptr`,
///   `RSI` holds `guest(base_raw).wrapping_add(disp) - seg.guest_base`, and
///   `RCX` holds `seg.fast_limit` (guaranteeing at least 16 live bytes at any `off < RCX`);
/// - Or a slow read ran since then, which zeroed `RCX = 0`, guaranteeing every subsequent
///   cached read check (`rax >= rcx` via `jae`) misses cleanly.
#[derive(Clone, Copy)]
struct ReadBaseCache {
    base_raw: u8,
    disp: i32,
}

struct RegionCompiler {
    ops: Assembler,
    epilogue: DynamicLabel,
    trampoline_io: DynamicLabel,
    trampoline_cold: DynamicLabel,
    stubs: Vec<SlowStub>,
    host_flags: HostFlags,
    read_cache: Option<ReadBaseCache>,
    vec_map: VectorMap,
    has_lahf: bool,
}
impl RegionCompiler {
    fn new(vec_map: VectorMap) -> Result<Self> {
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
            host_flags: HostFlags::InMemory,
            read_cache: None,
            vec_map,
            has_lahf: host_supports_lahf(),
        })
    }

    #[inline(always)]
    fn invalidate_read_cache_reg(&mut self, reg: RegSlot) {
        if self.read_cache.is_some_and(|c| c.base_raw == reg.raw()) {
            self.read_cache = None;
        }
    }

    fn emit_load_active_vectors(&mut self) {
        if self.vec_map.xmm_in_regs() {
            for i in 0..8u8 {
                let off = OFF_XMM + i32::from(i) * 16;
                asm!(self.ops; movdqu Rx(i), OWORD [rbx + off]);
            }
        } else {
            for i in 0..8u8 {
                let off = OFF_MMX + i32::from(i) * 8;
                asm!(self.ops; movq Rx(i), QWORD [rbx + off]);
            }
        }
    }

    fn emit_store_active_vectors(&mut self) {
        if self.vec_map.xmm_in_regs() {
            for i in 0..8u8 {
                let off = OFF_XMM + i32::from(i) * 16;
                asm!(self.ops; movdqu OWORD [rbx + off], Rx(i));
            }
        } else {
            for i in 0..8u8 {
                let off = OFF_MMX + i32::from(i) * 8;
                asm!(self.ops; movq QWORD [rbx + off], Rx(i));
            }
        }
    }

    fn emit_prologue(&mut self) {
        // Save callee-saved registers & align stack to 16 bytes (RSP % 16 == 0).
        // On entry, `call` pushed 8 bytes -> RSP % 16 == 8.
        #[cfg(not(windows))]
        asm!(self.ops;
            push rbx
            ; push rbp
            ; push r12
            ; push r13
            ; push r14
            ; push r15
            ; sub rsp, 8
            ; mov rbx, rdi
        );
        #[cfg(windows)]
        {
            let stack_bytes = if self.vec_map == VectorMap::XmmInRegsMmxInMem {
                104i32
            } else {
                72i32
            };
            asm!(self.ops;
                push rbx
                ; push rbp
                ; push rdi
                ; push rsi
                ; push r12
                ; push r13
                ; push r14
                ; push r15
                ; sub rsp, stack_bytes
                ; movdqu OWORD [rsp], xmm6
                ; movdqu OWORD [rsp + 16], xmm7
                ; movdqu OWORD [rsp + 32], xmm8
                ; movdqu OWORD [rsp + 48], xmm9
            );
            if self.vec_map == VectorMap::XmmInRegsMmxInMem {
                asm!(self.ops;
                    movdqu OWORD [rsp + 64], xmm10
                    ; movdqu OWORD [rsp + 80], xmm11
                );
            }
            asm!(self.ops; mov rbx, rcx);
        }

        // Load all 8 guest GPRs (32-bit zero-extended), active vector regs, and steps_remaining.
        for i in 0..8u8 {
            let off = OFF_REGS + i32::from(i) * 4;
            asm!(self.ops; mov Rd(8 + i), DWORD [rbx + off]);
        }
        self.emit_load_active_vectors();
        asm!(self.ops; mov rbp, QWORD [rbx + OFF_STEPS]);
    }

    fn emit_epilogue_and_trampolines(&mut self) {
        // --- Shared Epilogue ---
        asm!(self.ops; =>self.epilogue);
        for i in 0..8u8 {
            let off = OFF_REGS + i32::from(i) * 4;
            asm!(self.ops; mov DWORD [rbx + off], Rd(8 + i));
        }
        self.emit_store_active_vectors();
        asm!(self.ops; mov QWORD [rbx + OFF_STEPS], rbp);
        #[cfg(not(windows))]
        asm!(self.ops;
            add rsp, 8
            ; pop r15
            ; pop r14
            ; pop r13
            ; pop r12
            ; pop rbp
            ; pop rbx
            ; ret
        );
        #[cfg(windows)]
        {
            let stack_bytes = if self.vec_map == VectorMap::XmmInRegsMmxInMem {
                104i32
            } else {
                72i32
            };
            if self.vec_map == VectorMap::XmmInRegsMmxInMem {
                asm!(self.ops;
                    movdqu xmm11, OWORD [rsp + 80]
                    ; movdqu xmm10, OWORD [rsp + 64]
                );
            }
            asm!(self.ops;
                movdqu xmm9, OWORD [rsp + 48]
                ; movdqu xmm8, OWORD [rsp + 32]
                ; movdqu xmm7, OWORD [rsp + 16]
                ; movdqu xmm6, OWORD [rsp]
                ; add rsp, stack_bytes
                ; pop r15
                ; pop r14
                ; pop r13
                ; pop r12
                ; pop rsi
                ; pop rdi
                ; pop rbp
                ; pop rbx
                ; ret
            );
        }

        // --- Shared IO Trampoline ---
        // Input: RAX = helper_fn, RSI = arg1, RDX = arg2, RCX = arg3.
        // Saves caller-saved guest regs (R8..R11 + active XMM0..XMM7), calls helper(CTX, arg1, arg2, arg3),
        // restores them, returns helper result in RAX.
        asm!(self.ops; =>self.trampoline_io);
        for i in 0..4u8 {
            let off = OFF_REGS + i32::from(i) * 4;
            asm!(self.ops; mov DWORD [rbx + off], Rd(8 + i));
        }
        self.emit_store_active_vectors();
        #[cfg(not(windows))]
        asm!(self.ops;
            sub rsp, 8
            ; mov rdi, rbx
            ; call rax
            ; add rsp, 8
        );
        #[cfg(windows)]
        asm!(self.ops;
            mov r9, rcx
            ; mov r8, rdx
            ; mov rdx, rsi
            ; mov rcx, rbx
            ; sub rsp, 40
            ; call rax
            ; add rsp, 40
        );
        for i in 0..4u8 {
            let off = OFF_REGS + i32::from(i) * 4;
            asm!(self.ops; mov Rd(8 + i), DWORD [rbx + off]);
        }
        self.emit_load_active_vectors();
        asm!(self.ops; ret);

        // --- Shared Cold Trampoline ---
        // Same calling convention, but syncs ALL 8 guest GPRs, active vector regs, and STEPS.
        asm!(self.ops; =>self.trampoline_cold);
        for i in 0..8u8 {
            let off = OFF_REGS + i32::from(i) * 4;
            asm!(self.ops; mov DWORD [rbx + off], Rd(8 + i));
        }
        self.emit_store_active_vectors();
        asm!(self.ops; mov QWORD [rbx + OFF_STEPS], rbp);
        #[cfg(not(windows))]
        asm!(self.ops;
            sub rsp, 8
            ; mov rdi, rbx
            ; call rax
            ; add rsp, 8
        );
        #[cfg(windows)]
        asm!(self.ops;
            mov r9, rcx
            ; mov r8, rdx
            ; mov rdx, rsi
            ; mov rcx, rbx
            ; sub rsp, 40
            ; call rax
            ; add rsp, 40
        );
        for i in 0..8u8 {
            let off = OFF_REGS + i32::from(i) * 4;
            asm!(self.ops; mov Rd(8 + i), DWORD [rbx + off]);
        }
        self.emit_load_active_vectors();
        asm!(self.ops;
            mov rbp, QWORD [rbx + OFF_STEPS]
            ; ret
        );
    }

    fn flush_flags(&mut self) {
        match self.host_flags {
            HostFlags::InMemory => {}
            HostFlags::InHostExact => {
                if self.has_lahf {
                    // Uses only RAX and RDX so RDI/RSI/RCX (ReadBaseCache) remain intact.
                    let low_mask = (ALU_FLAG_MASK & !OF) as i32;
                    asm!(self.ops;
                        seto dl
                        ; lahf
                        ; movzx eax, ah
                        ; and eax, low_mask
                        ; movzx edx, dl
                        ; shl edx, 11
                        ; or eax, edx
                        ; mov DWORD [rbx + OFF_EFLAGS], eax
                    );
                } else {
                    let mask = ALU_FLAG_MASK as i32;
                    asm!(self.ops;
                        pushfq
                        ; pop rax
                        ; and eax, mask
                        ; mov DWORD [rbx + OFF_EFLAGS], eax
                    );
                }
                self.host_flags = HostFlags::InMemory;
            }
            HostFlags::InHostLogic => {
                if self.has_lahf {
                    // Logic clears CF, OF, and AF.
                    let low_mask = (ALU_FLAG_MASK & !(AF | OF)) as i32;
                    asm!(self.ops;
                        lahf
                        ; movzx eax, ah
                        ; and eax, low_mask
                        ; mov DWORD [rbx + OFF_EFLAGS], eax
                    );
                } else {
                    let mask = (ALU_FLAG_MASK & !AF) as i32;
                    asm!(self.ops;
                        pushfq
                        ; pop rax
                        ; and eax, mask
                        ; mov DWORD [rbx + OFF_EFLAGS], eax
                    );
                }
                self.host_flags = HostFlags::InMemory;
            }
        }
    }

    /// Emit direct branch testing `[rbx + OFF_EFLAGS]` without `popfq` for single-mask conditions.
    fn try_emit_mem_flags_jcc(&mut self, cond: Cond, target: DynamicLabel) -> bool {
        debug_assert!(self.host_flags == HostFlags::InMemory);
        let (mask, jump_if_nonzero) = match cond {
            Cond::E => (ZF as i32, true),
            Cond::Ne => (ZF as i32, false),
            Cond::B => (CF as i32, true),
            Cond::Ae => (CF as i32, false),
            Cond::Be => ((CF | ZF) as i32, true),
            Cond::A => ((CF | ZF) as i32, false),
            Cond::S => (SF as i32, true),
            Cond::Ns => (SF as i32, false),
            Cond::O => (OF as i32, true),
            Cond::No => (OF as i32, false),
            Cond::P => (PF as i32, true),
            Cond::Np => (PF as i32, false),
            Cond::L | Cond::Ge | Cond::Le | Cond::G | Cond::Ecxz | Cond::Cxz => return false,
        };
        asm!(self.ops; test DWORD [rbx + OFF_EFLAGS], mask);
        if jump_if_nonzero {
            asm!(self.ops; jnz =>target);
        } else {
            asm!(self.ops; jz =>target);
        }
        true
    }

    fn load_host_flags_from_mem(&mut self) {
        if self.host_flags == HostFlags::InMemory {
            asm!(self.ops;
                mov eax, DWORD [rbx + OFF_EFLAGS]
                ; push rax
                ; popfq
            );
            self.host_flags = HostFlags::InHostExact;
        }
    }

    /// Evaluate guest 32-bit `MemAddr` into `dst` (zero-extended) WITHOUT clobbering RFLAGS.
    /// Relies on the invariant that guest registers `R8..R15` always hold zero-extended u32 values.
    fn emit_eval_addr(&mut self, dst: HostReg, addr: MemAddr) {
        let d = dst.raw();
        let base = addr.base_raw();
        let index = addr.index_raw();
        let disp = addr.displacement_raw() as i32;
        let shift = addr.scale_shift_raw();
        match (base != REG_NONE, index != REG_NONE) {
            (false, false) => asm!(self.ops; mov Rd(d), disp),
            (true, false) => {
                let b = 8 + base;
                if disp == 0 {
                    asm!(self.ops; mov Rd(d), Rd(b));
                } else {
                    asm!(self.ops; lea Rd(d), [Rq(b) + disp]);
                }
            }
            (false, true) => {
                let idx = 8 + index;
                match shift {
                    0 => {
                        if disp == 0 {
                            asm!(self.ops; mov Rd(d), Rd(idx));
                        } else {
                            asm!(self.ops; lea Rd(d), [Rq(idx) + disp]);
                        }
                    }
                    1 => asm!(self.ops; lea Rd(d), [Rq(idx) * 2 + disp]),
                    2 => asm!(self.ops; lea Rd(d), [Rq(idx) * 4 + disp]),
                    3 => asm!(self.ops; lea Rd(d), [Rq(idx) * 8 + disp]),
                    _ => unreachable!("scale shift in 0..=3"),
                }
            }
            (true, true) => {
                let b = 8 + base;
                let idx = 8 + index;
                match shift {
                    0 => asm!(self.ops; lea Rd(d), [Rq(b) + Rq(idx) + disp]),
                    1 => asm!(self.ops; lea Rd(d), [Rq(b) + Rq(idx) * 2 + disp]),
                    2 => asm!(self.ops; lea Rd(d), [Rq(b) + Rq(idx) * 4 + disp]),
                    3 => asm!(self.ops; lea Rd(d), [Rq(b) + Rq(idx) * 8 + disp]),
                    _ => unreachable!("scale shift in 0..=3"),
                }
            }
        }
    }

    /// Evaluate guest `MemAddr` and translate via direct stack check or per-register segment cache.
    /// Precondition: `self.host_flags == HostFlags::InMemory`.
    /// Postcondition on fast path: `RDI + RSI` points directly to the live `width`-byte target;
    /// for non-stack probes, `RCX` holds `seg.fast_limit` (any `off < RCX` has `>= 16` live bytes).
    /// Slow stubs re-evaluate `addr` into `EAX` out-of-line so the fast path avoids an extra copy.
    fn emit_addr_probe(
        &mut self,
        addr: MemAddr,
        width: AccessWidth,
        for_write: bool,
        slow_label: DynamicLabel,
    ) {
        debug_assert!(self.host_flags == HostFlags::InMemory);
        if addr.base_raw() == RegSlot::ESP.raw() && addr.index_raw() == REG_NONE {
            let esp_reg = HostReg::from_guest(RegSlot::ESP).raw();
            let disp_minus_stack = addr.displacement_raw().wrapping_sub(STACK_BASE) as i32;
            let max_off = (STACK_SIZE - width.bytes()) as i32;
            asm!(self.ops;
                lea esi, [Rq(esp_reg) + disp_minus_stack]
                ; cmp esi, max_off
                ; ja =>slow_label
                ; mov rdi, QWORD [rbx + OFF_STACK_PTR]
            );
            return;
        }
        self.emit_eval_addr(HostReg::RSI, addr);
        let slot = seg_cache_slot(addr) as i32;
        let base_off = (if for_write {
            OFF_WRITE_SEG
        } else {
            OFF_READ_SEG
        }) + slot * 16;
        let limit_off = base_off + 4;
        let ptr_off = base_off + 8;
        asm!(self.ops;
            sub esi, DWORD [rbx + base_off]
            ; mov ecx, DWORD [rbx + limit_off]
            ; mov rdi, QWORD [rbx + ptr_off]
            ; cmp esi, ecx
            ; jae =>slow_label
        );
    }

    fn emit_jcc(&mut self, cond: Cond, target: DynamicLabel) {
        match cond {
            Cond::O => asm!(self.ops; jo =>target),
            Cond::No => asm!(self.ops; jno =>target),
            Cond::B => asm!(self.ops; jb =>target),
            Cond::Ae => asm!(self.ops; jae =>target),
            Cond::E => asm!(self.ops; je =>target),
            Cond::Ne => asm!(self.ops; jne =>target),
            Cond::Be => asm!(self.ops; jbe =>target),
            Cond::A => asm!(self.ops; ja =>target),
            Cond::S => asm!(self.ops; js =>target),
            Cond::Ns => asm!(self.ops; jns =>target),
            Cond::P => asm!(self.ops; jp =>target),
            Cond::Np => asm!(self.ops; jnp =>target),
            Cond::L => asm!(self.ops; jl =>target),
            Cond::Ge => asm!(self.ops; jge =>target),
            Cond::Le => asm!(self.ops; jle =>target),
            Cond::G => asm!(self.ops; jg =>target),
            Cond::Ecxz | Cond::Cxz => unreachable!("non-flag branch condition"),
        }
    }

    fn emit_setcc_sil(&mut self, cond: Cond) {
        match cond {
            Cond::O => asm!(self.ops; seto sil),
            Cond::No => asm!(self.ops; setno sil),
            Cond::B => asm!(self.ops; setb sil),
            Cond::Ae => asm!(self.ops; setae sil),
            Cond::E => asm!(self.ops; sete sil),
            Cond::Ne => asm!(self.ops; setne sil),
            Cond::Be => asm!(self.ops; setbe sil),
            Cond::A => asm!(self.ops; seta sil),
            Cond::S => asm!(self.ops; sets sil),
            Cond::Ns => asm!(self.ops; setns sil),
            Cond::P => asm!(self.ops; setp sil),
            Cond::Np => asm!(self.ops; setnp sil),
            Cond::L => asm!(self.ops; setl sil),
            Cond::Ge => asm!(self.ops; setge sil),
            Cond::Le => asm!(self.ops; setle sil),
            Cond::G => asm!(self.ops; setg sil),
            Cond::Ecxz | Cond::Cxz => unreachable!("non-flag branch condition"),
        }
    }

    fn emit_simd_rr(&mut self, op: SimdOp, dst: HostXmm, src: HostXmm) {
        use SimdOp::*;
        let d = dst.raw();
        let s = src.raw();
        match op {
            Pxor => asm!(self.ops; pxor Rx(d), Rx(s)),
            Por => asm!(self.ops; por Rx(d), Rx(s)),
            Pand => asm!(self.ops; pand Rx(d), Rx(s)),
            Pandn => asm!(self.ops; pandn Rx(d), Rx(s)),
            Paddb => asm!(self.ops; paddb Rx(d), Rx(s)),
            Paddw => asm!(self.ops; paddw Rx(d), Rx(s)),
            Paddd => asm!(self.ops; paddd Rx(d), Rx(s)),
            Psubb => asm!(self.ops; psubb Rx(d), Rx(s)),
            Psubw => asm!(self.ops; psubw Rx(d), Rx(s)),
            Psubd => asm!(self.ops; psubd Rx(d), Rx(s)),
            Pmullw => asm!(self.ops; pmullw Rx(d), Rx(s)),
            Pmulhw => asm!(self.ops; pmulhw Rx(d), Rx(s)),
            Pmulhuw => asm!(self.ops; pmulhuw Rx(d), Rx(s)),
            Pmaddwd => asm!(self.ops; pmaddwd Rx(d), Rx(s)),
            Pcmpeqb => asm!(self.ops; pcmpeqb Rx(d), Rx(s)),
            Pcmpgtw => asm!(self.ops; pcmpgtw Rx(d), Rx(s)),
            Punpcklbw => asm!(self.ops; punpcklbw Rx(d), Rx(s)),
            Punpcklwd => asm!(self.ops; punpcklwd Rx(d), Rx(s)),
            Punpckldq => asm!(self.ops; punpckldq Rx(d), Rx(s)),
            Punpckhbw => asm!(self.ops;
                movq xmm8, Rx(d)
                ; psrldq xmm8, 4
                ; movq xmm9, Rx(s)
                ; psrldq xmm9, 4
                ; punpcklbw xmm8, xmm9
                ; movq Rx(d), xmm8
            ),
            Punpckhwd => asm!(self.ops;
                movq xmm8, Rx(d)
                ; psrldq xmm8, 4
                ; movq xmm9, Rx(s)
                ; psrldq xmm9, 4
                ; punpcklwd xmm8, xmm9
                ; movq Rx(d), xmm8
            ),
            Punpckhdq => asm!(self.ops;
                movq xmm8, Rx(d)
                ; psrldq xmm8, 4
                ; movq xmm9, Rx(s)
                ; psrldq xmm9, 4
                ; punpckldq xmm8, xmm9
                ; movq Rx(d), xmm8
            ),
            Packuswb => asm!(self.ops;
                movq xmm8, Rx(d)
                ; punpcklqdq xmm8, Rx(s)
                ; pxor xmm9, xmm9
                ; packuswb xmm8, xmm9
                ; movq Rx(d), xmm8
            ),
            Packsswb => asm!(self.ops;
                movq xmm8, Rx(d)
                ; punpcklqdq xmm8, Rx(s)
                ; pxor xmm9, xmm9
                ; packsswb xmm8, xmm9
                ; movq Rx(d), xmm8
            ),
            Packssdw => asm!(self.ops;
                movq xmm8, Rx(d)
                ; punpcklqdq xmm8, Rx(s)
                ; pxor xmm9, xmm9
                ; packssdw xmm8, xmm9
                ; movq Rx(d), xmm8
            ),
            Psrlw => asm!(self.ops; movq xmm8, Rx(s) ; psrlw Rx(d), xmm8),
            Psrld => asm!(self.ops; movq xmm8, Rx(s) ; psrld Rx(d), xmm8),
            Psrlq => asm!(self.ops; movq xmm8, Rx(s) ; psrlq Rx(d), xmm8),
            Psllw => asm!(self.ops; movq xmm8, Rx(s) ; psllw Rx(d), xmm8),
            Pslld => asm!(self.ops; movq xmm8, Rx(s) ; pslld Rx(d), xmm8),
            Psllq => asm!(self.ops; movq xmm8, Rx(s) ; psllq Rx(d), xmm8),
            Psraw => asm!(self.ops; movq xmm8, Rx(s) ; psraw Rx(d), xmm8),
            Psrad => asm!(self.ops; movq xmm8, Rx(s) ; psrad Rx(d), xmm8),
        }
    }

    fn emit_simd_imm(&mut self, op: SimdOp, dst: HostXmm, imm: u8) {
        use SimdOp::*;
        let d = dst.raw();
        let count = imm as i8;
        match op {
            Psrlw => asm!(self.ops; psrlw Rx(d), count),
            Psrld => asm!(self.ops; psrld Rx(d), count),
            Psrlq => asm!(self.ops; psrlq Rx(d), count),
            Psllw => asm!(self.ops; psllw Rx(d), count),
            Pslld => asm!(self.ops; pslld Rx(d), count),
            Psllq => asm!(self.ops; psllq Rx(d), count),
            Psraw => asm!(self.ops; psraw Rx(d), count),
            Psrad => asm!(self.ops; psrad Rx(d), count),
            _ => {
                let val = i32::from(imm);
                asm!(self.ops;
                    mov eax, val
                    ; movd xmm9, eax
                );
                self.emit_simd_rr(op, dst, HostXmm(9));
            }
        }
    }

    fn emit_xmm_alu_rr(&mut self, op: XmmAluOp, dst: HostXmm, src: HostXmm) {
        use XmmAluOp::*;
        let d = dst.raw();
        let s = src.raw();
        match op {
            Addps => asm!(self.ops; addps Rx(d), Rx(s)),
            Subps => asm!(self.ops; subps Rx(d), Rx(s)),
            Mulps => asm!(self.ops; mulps Rx(d), Rx(s)),
            Divps => asm!(self.ops; divps Rx(d), Rx(s)),
            Rcpps => asm!(self.ops; rcpps Rx(d), Rx(s)),
            Cvtdq2ps => asm!(self.ops; cvtdq2ps Rx(d), Rx(s)),
            Cvtps2dq => asm!(self.ops; cvtps2dq Rx(d), Rx(s)),
            Cvttps2dq => asm!(self.ops; cvttps2dq Rx(d), Rx(s)),
            Pxor => asm!(self.ops; pxor Rx(d), Rx(s)),
            Por => asm!(self.ops; por Rx(d), Rx(s)),
            Pand => asm!(self.ops; pand Rx(d), Rx(s)),
            Pandn => asm!(self.ops; pandn Rx(d), Rx(s)),
            Paddb => asm!(self.ops; paddb Rx(d), Rx(s)),
            Paddw => asm!(self.ops; paddw Rx(d), Rx(s)),
            Paddd => asm!(self.ops; paddd Rx(d), Rx(s)),
            Psubb => asm!(self.ops; psubb Rx(d), Rx(s)),
            Psubw => asm!(self.ops; psubw Rx(d), Rx(s)),
            Psubd => asm!(self.ops; psubd Rx(d), Rx(s)),
            Pmullw => asm!(self.ops; pmullw Rx(d), Rx(s)),
            Pmulhw => asm!(self.ops; pmulhw Rx(d), Rx(s)),
            Pmulhuw => asm!(self.ops; pmulhuw Rx(d), Rx(s)),
            Pmaddwd => asm!(self.ops; pmaddwd Rx(d), Rx(s)),
            Pcmpeqb => asm!(self.ops; pcmpeqb Rx(d), Rx(s)),
            Pcmpgtw => asm!(self.ops; pcmpgtw Rx(d), Rx(s)),
            Punpcklbw => asm!(self.ops; punpcklbw Rx(d), Rx(s)),
            Punpcklwd => asm!(self.ops; punpcklwd Rx(d), Rx(s)),
            Punpckldq => asm!(self.ops; punpckldq Rx(d), Rx(s)),
            Punpckhbw => asm!(self.ops; punpckhbw Rx(d), Rx(s)),
            Punpckhwd => asm!(self.ops; punpckhwd Rx(d), Rx(s)),
            Punpckhdq => asm!(self.ops; punpckhdq Rx(d), Rx(s)),
            Packuswb => asm!(self.ops; packuswb Rx(d), Rx(s)),
            Packsswb => asm!(self.ops; packsswb Rx(d), Rx(s)),
            Packssdw => asm!(self.ops; packssdw Rx(d), Rx(s)),
            Psrlw => asm!(self.ops; psrlw Rx(d), Rx(s)),
            Psrld => asm!(self.ops; psrld Rx(d), Rx(s)),
            Psrlq => asm!(self.ops; psrlq Rx(d), Rx(s)),
            Psllw => asm!(self.ops; psllw Rx(d), Rx(s)),
            Pslld => asm!(self.ops; pslld Rx(d), Rx(s)),
            Psllq => asm!(self.ops; psllq Rx(d), Rx(s)),
            Psraw => asm!(self.ops; psraw Rx(d), Rx(s)),
            Psrad => asm!(self.ops; psrad Rx(d), Rx(s)),
        }
    }

    fn emit_xmm_shift_imm(&mut self, op: XmmShiftImmOp, dst: HostXmm, imm: u8) {
        use XmmShiftImmOp::*;
        let d = dst.raw();
        let count = imm as i8;
        match op {
            Psrlw => asm!(self.ops; psrlw Rx(d), count),
            Psrld => asm!(self.ops; psrld Rx(d), count),
            Psrlq => asm!(self.ops; psrlq Rx(d), count),
            Psllw => asm!(self.ops; psllw Rx(d), count),
            Pslld => asm!(self.ops; pslld Rx(d), count),
            Psllq => asm!(self.ops; psllq Rx(d), count),
            Psraw => asm!(self.ops; psraw Rx(d), count),
            Psrad => asm!(self.ops; psrad Rx(d), count),
            Pslldq => asm!(self.ops; pslldq Rx(d), count),
            Psrldq => asm!(self.ops; psrldq Rx(d), count),
        }
    }

    fn emit_xmm(&mut self, op: XmmOp, fault_ip: u32, next_ip: u32, smc_step_refund: i32) {
        debug_assert!(self.vec_map.xmm_in_regs());
        match op {
            XmmOp::Mov128RegReg { dst, src } => {
                let (d, s) = (HostXmm::from_xmm(dst).raw(), HostXmm::from_xmm(src).raw());
                asm!(self.ops; movdqa Rx(d), Rx(s));
            }
            XmmOp::Mov128RegMem { dst, addr } => {
                self.emit_mem_read(
                    addr,
                    AccessWidth::Oword,
                    fault_ip,
                    ReadDest::Xmm128(HostXmm::from_xmm(dst)),
                );
            }
            XmmOp::Mov128MemReg { addr, src } => {
                self.emit_mem_write(
                    addr,
                    AccessWidth::Oword,
                    fault_ip,
                    Some(next_ip),
                    smc_step_refund,
                    WriteSrc::Xmm128(HostXmm::from_xmm(src)),
                );
            }
            XmmOp::MovdXmmR32 { dst, src } => {
                let (d, s) = (HostXmm::from_xmm(dst).raw(), HostReg::from_guest(src).raw());
                asm!(self.ops; movd Rx(d), Rd(s));
            }
            XmmOp::MovdR32Xmm { dst, src } => {
                let (d, s) = (HostReg::from_guest(dst).raw(), HostXmm::from_xmm(src).raw());
                asm!(self.ops; movd Rd(d), Rx(s));
            }
            XmmOp::MovdXmmMem32 { dst, addr } => {
                self.emit_mem_read(
                    addr,
                    AccessWidth::Dword,
                    fault_ip,
                    ReadDest::Xmm32(HostXmm::from_xmm(dst)),
                );
            }
            XmmOp::MovdMem32Xmm { addr, src } => {
                self.emit_mem_write(
                    addr,
                    AccessWidth::Dword,
                    fault_ip,
                    Some(next_ip),
                    smc_step_refund,
                    WriteSrc::Xmm32(HostXmm::from_xmm(src)),
                );
            }
            XmmOp::MovqXmmXmm { dst, src } => {
                let (d, s) = (HostXmm::from_xmm(dst).raw(), HostXmm::from_xmm(src).raw());
                asm!(self.ops; movq Rx(d), Rx(s));
            }
            XmmOp::MovqXmmMem64 { dst, addr } => {
                self.emit_mem_read(
                    addr,
                    AccessWidth::Qword,
                    fault_ip,
                    ReadDest::Xmm64(HostXmm::from_xmm(dst)),
                );
            }
            XmmOp::MovqMem64Xmm { addr, src } => {
                self.emit_mem_write(
                    addr,
                    AccessWidth::Qword,
                    fault_ip,
                    Some(next_ip),
                    smc_step_refund,
                    WriteSrc::Xmm64(HostXmm::from_xmm(src)),
                );
            }
            XmmOp::AluReg { op, dst, src } => {
                self.emit_xmm_alu_rr(op, HostXmm::from_xmm(dst), HostXmm::from_xmm(src));
            }
            XmmOp::AluMem { op, dst, addr } => {
                self.emit_mem_read(
                    addr,
                    AccessWidth::Oword,
                    fault_ip,
                    ReadDest::XmmAlu128(op, HostXmm::from_xmm(dst)),
                );
            }
            XmmOp::ShiftImm { op, dst, imm } => {
                self.emit_xmm_shift_imm(op, HostXmm::from_xmm(dst), imm);
            }
        }
    }

    fn emit_load_from_rdi_rsi(&mut self, disp: i32, width: AccessWidth, dest: ReadDest) {
        match (width, dest) {
            (AccessWidth::Byte, ReadDest::Gpr32(dst)) => {
                asm!(self.ops; movzx Rd(dst.raw()), BYTE [rdi + rsi + disp]);
            }
            (AccessWidth::Byte, ReadDest::Gpr8Low(dst)) => {
                asm!(self.ops; mov Rb(dst.raw()), BYTE [rdi + rsi + disp]);
            }
            (AccessWidth::Word, ReadDest::Gpr32(dst)) => {
                asm!(self.ops; movzx Rd(dst.raw()), WORD [rdi + rsi + disp]);
            }
            (AccessWidth::Dword, ReadDest::Gpr32(dst)) => {
                asm!(self.ops; mov Rd(dst.raw()), DWORD [rdi + rsi + disp]);
            }
            (AccessWidth::Dword, ReadDest::Xmm32(dst)) => {
                asm!(self.ops; movd Rx(dst.raw()), DWORD [rdi + rsi + disp]);
            }
            (AccessWidth::Qword, ReadDest::Xmm64(dst)) => {
                asm!(self.ops; movq Rx(dst.raw()), QWORD [rdi + rsi + disp]);
            }
            (AccessWidth::Oword, ReadDest::Xmm128(dst)) => {
                asm!(self.ops; movdqu Rx(dst.raw()), OWORD [rdi + rsi + disp]);
            }
            (AccessWidth::Qword, ReadDest::Simd64(op, dst)) => {
                asm!(self.ops; movq xmm9, QWORD [rdi + rsi + disp]);
                self.emit_simd_rr(op, dst, HostXmm(9));
            }
            (AccessWidth::Oword, ReadDest::XmmAlu128(op, dst)) => {
                asm!(self.ops; movdqu xmm9, OWORD [rdi + rsi + disp]);
                self.emit_xmm_alu_rr(op, dst, HostXmm(9));
            }
            (AccessWidth::Dword, ReadDest::MmxMem32(dst)) => {
                let off = OFF_MMX + (dst.index() as i32) * 8;
                asm!(self.ops;
                    mov eax, DWORD [rdi + rsi + disp]
                    ; mov QWORD [rbx + off], rax
                );
            }
            (AccessWidth::Qword, ReadDest::MmxMem64(dst)) => {
                let off = OFF_MMX + (dst.index() as i32) * 8;
                asm!(self.ops;
                    mov rax, QWORD [rdi + rsi + disp]
                    ; mov QWORD [rbx + off], rax
                );
            }
            (AccessWidth::Qword, ReadDest::Simd64MemDst(op, dst)) => {
                let off = OFF_MMX + (dst.index() as i32) * 8;
                asm!(self.ops;
                    movq xmm10, QWORD [rbx + off]
                    ; movq xmm11, QWORD [rdi + rsi + disp]
                );
                self.emit_simd_rr(op, HostXmm(10), HostXmm(11));
                asm!(self.ops; movq QWORD [rbx + off], xmm10);
            }
            _ => unreachable!("matched width/dest"),
        }
    }

    fn emit_mem_read(&mut self, addr: MemAddr, width: AccessWidth, fault_ip: u32, dest: ReadDest) {
        let slow = self.ops.new_dynamic_label();
        let done = self.ops.new_dynamic_label();
        self.flush_flags();
        let dest_writes_guest_raw = match dest {
            ReadDest::Gpr32(r) | ReadDest::Gpr8Low(r) if r.raw() >= 8 => Some(r.raw() - 8),
            _ => None,
        };
        let is_cacheable_base = addr.index_raw() == REG_NONE
            && addr.base_raw() != REG_NONE
            && addr.base_raw() != RegSlot::ESP.raw();
        let cached_delta = if is_cacheable_base {
            self.read_cache.and_then(|cache| {
                if cache.base_raw != addr.base_raw() {
                    return None;
                }
                let delta = i64::from(addr.displacement_raw() as i32) - i64::from(cache.disp);
                (-4096..=4096).contains(&delta).then_some(delta as i32)
            })
        } else {
            None
        };

        if let Some(delta) = cached_delta {
            if delta == 0 {
                asm!(self.ops;
                    cmp rsi, rcx
                    ; jae =>slow
                );
            } else {
                asm!(self.ops;
                    lea rax, [rsi + delta]
                    ; cmp rax, rcx
                    ; jae =>slow
                );
            }
            self.emit_load_from_rdi_rsi(delta, width, dest);
            if dest_writes_guest_raw.is_some_and(|r| r == addr.base_raw()) {
                self.read_cache = None;
            }
        } else {
            self.emit_addr_probe(addr, width, false, slow);
            self.emit_load_from_rdi_rsi(0, width, dest);
            self.read_cache = if is_cacheable_base && dest_writes_guest_raw != Some(addr.base_raw())
            {
                Some(ReadBaseCache {
                    base_raw: addr.base_raw(),
                    disp: addr.displacement_raw() as i32,
                })
            } else {
                None
            };
        }
        asm!(self.ops; =>done);
        self.stubs.push(SlowStub::Read {
            slow_label: slow,
            done_label: done,
            width,
            fault_ip,
            dest,
            slot_tag: seg_slot_tag(addr),
            addr,
        });
    }

    fn emit_mem_write(
        &mut self,
        addr: MemAddr,
        width: AccessWidth,
        fault_ip: u32,
        smc_next_ip: Option<u32>,
        smc_step_refund: i32,
        src: WriteSrc,
    ) {
        self.read_cache = None;
        let slow = self.ops.new_dynamic_label();
        let done = self.ops.new_dynamic_label();
        self.flush_flags();
        self.emit_addr_probe(addr, width, true, slow);
        match (width, src) {
            (AccessWidth::Dword, WriteSrc::Gpr32(reg)) => {
                asm!(self.ops; mov DWORD [rdi + rsi], Rd(reg.raw()));
            }
            (AccessWidth::Dword, WriteSrc::Imm32(imm)) => {
                let val = imm as i32;
                asm!(self.ops; mov DWORD [rdi + rsi], val);
            }
            (AccessWidth::Dword, WriteSrc::Xmm32(xmm)) => {
                asm!(self.ops; movd DWORD [rdi + rsi], Rx(xmm.raw()));
            }
            (AccessWidth::Qword, WriteSrc::Xmm64(xmm)) => {
                asm!(self.ops; movq QWORD [rdi + rsi], Rx(xmm.raw()));
            }
            (AccessWidth::Oword, WriteSrc::Xmm128(xmm)) => {
                asm!(self.ops; movdqu OWORD [rdi + rsi], Rx(xmm.raw()));
            }
            (AccessWidth::Dword, WriteSrc::MmxMem32(slot)) => {
                let off = OFF_MMX + (slot.index() as i32) * 8;
                asm!(self.ops;
                    mov eax, DWORD [rbx + off]
                    ; mov DWORD [rdi + rsi], eax
                );
            }
            (AccessWidth::Qword, WriteSrc::MmxMem64(slot)) => {
                let off = OFF_MMX + (slot.index() as i32) * 8;
                asm!(self.ops;
                    mov rax, QWORD [rbx + off]
                    ; mov QWORD [rdi + rsi], rax
                );
            }
            (AccessWidth::Byte, WriteSrc::Gpr32(reg)) => {
                asm!(self.ops; mov BYTE [rdi + rsi], Rb(reg.raw()));
            }
            (AccessWidth::Word, WriteSrc::Gpr32(reg)) => {
                asm!(self.ops; mov WORD [rdi + rsi], Rw(reg.raw()));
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
            slot_tag: seg_slot_tag(addr),
            addr,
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
        self.read_cache = None;
        let slow = self.ops.new_dynamic_label();
        let done = self.ops.new_dynamic_label();
        self.flush_flags();
        self.emit_addr_probe(addr, AccessWidth::Dword, true, slow);
        match kind {
            Rmw32Kind::Add(src) => asm!(self.ops; add DWORD [rdi + rsi], Rd(src.raw())),
            Rmw32Kind::Sub(src) => asm!(self.ops; sub DWORD [rdi + rsi], Rd(src.raw())),
            Rmw32Kind::Inc => {
                if flags {
                    asm!(self.ops; bt DWORD [rbx + OFF_EFLAGS], 0);
                }
                asm!(self.ops; inc DWORD [rdi + rsi]);
            }
            Rmw32Kind::Dec => {
                if flags {
                    asm!(self.ops; bt DWORD [rbx + OFF_EFLAGS], 0);
                }
                asm!(self.ops; dec DWORD [rdi + rsi]);
            }
        }
        asm!(self.ops; =>done);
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
            slot_tag: seg_slot_tag(addr),
            addr,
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
                let (d, s) = (
                    HostReg::from_guest(dst).raw(),
                    HostReg::from_guest(src).raw(),
                );
                asm!(self.ops; mov Rd(d), Rd(s));
            }
            MicroOp::MovR32Imm { dst, imm } => {
                let d = HostReg::from_guest(dst).raw();
                let val = imm as i32;
                asm!(self.ops; mov Rd(d), val);
            }
            MicroOp::MovR32Mem32 { dst, addr } => {
                self.emit_mem_read(
                    addr,
                    AccessWidth::Dword,
                    fault_ip,
                    ReadDest::Gpr32(HostReg::from_guest(dst)),
                );
            }
            MicroOp::MovMem32R32 { addr, src } => {
                self.emit_mem_write(
                    addr,
                    AccessWidth::Dword,
                    fault_ip,
                    Some(next_ip),
                    smc_step_refund,
                    WriteSrc::Gpr32(HostReg::from_guest(src)),
                );
            }
            MicroOp::MovMem32Imm { addr, imm } => {
                self.emit_mem_write(
                    addr,
                    AccessWidth::Dword,
                    fault_ip,
                    Some(next_ip),
                    smc_step_refund,
                    WriteSrc::Imm32(imm),
                );
            }
            MicroOp::MovzxR32Mem8 { dst, addr } => {
                self.emit_mem_read(
                    addr,
                    AccessWidth::Byte,
                    fault_ip,
                    ReadDest::Gpr32(HostReg::from_guest(dst)),
                );
            }
            MicroOp::MovzxR32Mem16 { dst, addr } => {
                self.emit_mem_read(
                    addr,
                    AccessWidth::Word,
                    fault_ip,
                    ReadDest::Gpr32(HostReg::from_guest(dst)),
                );
            }
            MicroOp::MovR8Mem8 { dst, addr } => {
                self.emit_mem_read(
                    addr,
                    AccessWidth::Byte,
                    fault_ip,
                    ReadDest::Gpr8Low(HostReg::from_guest(dst)),
                );
            }
            MicroOp::MovMem8R8 { addr, src } => {
                self.emit_mem_write(
                    addr,
                    AccessWidth::Byte,
                    fault_ip,
                    Some(next_ip),
                    smc_step_refund,
                    WriteSrc::Gpr32(HostReg::from_guest(src)),
                );
            }
            MicroOp::MovR8Imm { dst, imm } => {
                let d = HostReg::from_guest(dst).raw();
                let val = imm as i8;
                asm!(self.ops; mov Rb(d), val);
            }
            MicroOp::MovR8R8 { dst, src } => {
                let (d, s) = (
                    HostReg::from_guest(dst).raw(),
                    HostReg::from_guest(src).raw(),
                );
                asm!(self.ops; mov Rb(d), Rb(s));
            }
            MicroOp::Lea32 { dst, addr } => {
                self.emit_eval_addr(HostReg::from_guest(dst), addr);
            }
            MicroOp::PushR32(src) => {
                let esp = HostReg::from_guest(RegSlot::ESP).raw();
                asm!(self.ops; lea Rd(esp), [Rq(esp) - 4]);
                let esp_addr = MemAddr::new(Some(RegSlot::ESP), None, 1, 0).unwrap();
                self.emit_mem_write(
                    esp_addr,
                    AccessWidth::Dword,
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
                    AccessWidth::Dword,
                    fault_ip,
                    ReadDest::Gpr32(HostReg::RAX),
                );
                let esp = HostReg::from_guest(RegSlot::ESP).raw();
                let d = HostReg::from_guest(dst).raw();
                asm!(self.ops;
                    lea Rd(esp), [Rq(esp) + 4]
                    ; mov Rd(d), eax
                );
            }
            MicroOp::MovdMmR32 { dst, src } => {
                let s = HostReg::from_guest(src).raw();
                if self.vec_map == VectorMap::MmxInRegs {
                    let d = HostXmm::from_mmx(dst).raw();
                    asm!(self.ops; movd Rx(d), Rd(s));
                } else {
                    let off = OFF_MMX + (dst.index() as i32) * 8;
                    asm!(self.ops; mov QWORD [rbx + off], Rq(s));
                }
            }
            MicroOp::MovdR32Mm { dst, src } => {
                let d = HostReg::from_guest(dst).raw();
                if self.vec_map == VectorMap::MmxInRegs {
                    let s = HostXmm::from_mmx(src).raw();
                    asm!(self.ops; movd Rd(d), Rx(s));
                } else {
                    let off = OFF_MMX + (src.index() as i32) * 8;
                    asm!(self.ops; mov Rd(d), DWORD [rbx + off]);
                }
            }
            MicroOp::MovdMmMem32 { dst, addr } => {
                let dest = if self.vec_map == VectorMap::MmxInRegs {
                    ReadDest::Xmm32(HostXmm::from_mmx(dst))
                } else {
                    ReadDest::MmxMem32(dst)
                };
                self.emit_mem_read(addr, AccessWidth::Dword, fault_ip, dest);
            }
            MicroOp::MovdMem32Mm { addr, src } => {
                let wsrc = if self.vec_map == VectorMap::MmxInRegs {
                    WriteSrc::Xmm32(HostXmm::from_mmx(src))
                } else {
                    WriteSrc::MmxMem32(src)
                };
                self.emit_mem_write(
                    addr,
                    AccessWidth::Dword,
                    fault_ip,
                    Some(next_ip),
                    smc_step_refund,
                    wsrc,
                );
            }
            MicroOp::MovqMmMm { dst, src } => {
                if self.vec_map == VectorMap::MmxInRegs {
                    let (d, s) = (HostXmm::from_mmx(dst).raw(), HostXmm::from_mmx(src).raw());
                    asm!(self.ops; movq Rx(d), Rx(s));
                } else {
                    let d_off = OFF_MMX + (dst.index() as i32) * 8;
                    let s_off = OFF_MMX + (src.index() as i32) * 8;
                    asm!(self.ops;
                        mov rax, QWORD [rbx + s_off]
                        ; mov QWORD [rbx + d_off], rax
                    );
                }
            }
            MicroOp::MovqMmMem64 { dst, addr } => {
                let dest = if self.vec_map == VectorMap::MmxInRegs {
                    ReadDest::Xmm64(HostXmm::from_mmx(dst))
                } else {
                    ReadDest::MmxMem64(dst)
                };
                self.emit_mem_read(addr, AccessWidth::Qword, fault_ip, dest);
            }
            MicroOp::MovqMem64Mm { addr, src } => {
                let wsrc = if self.vec_map == VectorMap::MmxInRegs {
                    WriteSrc::Xmm64(HostXmm::from_mmx(src))
                } else {
                    WriteSrc::MmxMem64(src)
                };
                self.emit_mem_write(
                    addr,
                    AccessWidth::Qword,
                    fault_ip,
                    Some(next_ip),
                    smc_step_refund,
                    wsrc,
                );
            }
            MicroOp::SimdMmMm { op, dst, src } => {
                if self.vec_map == VectorMap::MmxInRegs {
                    self.emit_simd_rr(op, HostXmm::from_mmx(dst), HostXmm::from_mmx(src));
                } else {
                    let d_off = OFF_MMX + (dst.index() as i32) * 8;
                    let s_off = OFF_MMX + (src.index() as i32) * 8;
                    asm!(self.ops;
                        movq xmm10, QWORD [rbx + d_off]
                        ; movq xmm11, QWORD [rbx + s_off]
                    );
                    self.emit_simd_rr(op, HostXmm(10), HostXmm(11));
                    asm!(self.ops; movq QWORD [rbx + d_off], xmm10);
                }
            }
            MicroOp::SimdMmMem { op, dst, addr } => {
                let dest = if self.vec_map == VectorMap::MmxInRegs {
                    ReadDest::Simd64(op, HostXmm::from_mmx(dst))
                } else {
                    ReadDest::Simd64MemDst(op, dst)
                };
                self.emit_mem_read(addr, AccessWidth::Qword, fault_ip, dest);
            }
            MicroOp::SimdMmImm { op, dst, imm } => {
                if self.vec_map == VectorMap::MmxInRegs {
                    self.emit_simd_imm(op, HostXmm::from_mmx(dst), imm);
                } else {
                    let d_off = OFF_MMX + (dst.index() as i32) * 8;
                    asm!(self.ops; movq xmm10, QWORD [rbx + d_off]);
                    self.emit_simd_imm(op, HostXmm(10), imm);
                    asm!(self.ops; movq QWORD [rbx + d_off], xmm10);
                }
            }
            MicroOp::Xmm(xmm_op) => {
                self.emit_xmm(xmm_op, fault_ip, next_ip, smc_step_refund);
            }
            MicroOp::BinR32R32 {
                op,
                dst,
                src,
                flags,
            } => {
                let (d, s) = (
                    HostReg::from_guest(dst).raw(),
                    HostReg::from_guest(src).raw(),
                );
                match op {
                    HotBinOp::Add => {
                        if flags {
                            asm!(self.ops; add Rd(d), Rd(s));
                            self.host_flags = HostFlags::InHostExact;
                        } else {
                            asm!(self.ops; lea Rd(d), [Rq(d) + Rq(s)]);
                        }
                    }
                    HotBinOp::Sub => {
                        if !flags {
                            self.flush_flags();
                        }
                        asm!(self.ops; sub Rd(d), Rd(s));
                        if flags {
                            self.host_flags = HostFlags::InHostExact;
                        }
                    }
                    HotBinOp::And | HotBinOp::Or | HotBinOp::Xor => {
                        if !flags {
                            self.flush_flags();
                        }
                        match op {
                            HotBinOp::And => asm!(self.ops; and Rd(d), Rd(s)),
                            HotBinOp::Or => asm!(self.ops; or Rd(d), Rd(s)),
                            HotBinOp::Xor => asm!(self.ops; xor Rd(d), Rd(s)),
                            _ => unreachable!(),
                        }
                        if flags {
                            self.host_flags = HostFlags::InHostLogic;
                        }
                    }
                }
            }
            MicroOp::BinR32Imm {
                op,
                dst,
                imm,
                flags,
            } => {
                let d = HostReg::from_guest(dst).raw();
                let val = imm as i32;
                match op {
                    HotBinOp::Add => {
                        if flags {
                            asm!(self.ops; add Rd(d), val);
                            self.host_flags = HostFlags::InHostExact;
                        } else {
                            asm!(self.ops; lea Rd(d), [Rq(d) + val]);
                        }
                    }
                    HotBinOp::Sub => {
                        if flags {
                            asm!(self.ops; sub Rd(d), val);
                            self.host_flags = HostFlags::InHostExact;
                        } else {
                            let neg = 0u32.wrapping_sub(imm) as i32;
                            asm!(self.ops; lea Rd(d), [Rq(d) + neg]);
                        }
                    }
                    HotBinOp::And | HotBinOp::Or | HotBinOp::Xor => {
                        if !flags {
                            self.flush_flags();
                        }
                        match op {
                            HotBinOp::And => asm!(self.ops; and Rd(d), val),
                            HotBinOp::Or => asm!(self.ops; or Rd(d), val),
                            HotBinOp::Xor => asm!(self.ops; xor Rd(d), val),
                            _ => unreachable!(),
                        }
                        if flags {
                            self.host_flags = HostFlags::InHostLogic;
                        }
                    }
                }
            }
            MicroOp::AddSubR32Mem32 {
                op,
                dst,
                addr,
                flags,
            } => {
                self.emit_mem_read(
                    addr,
                    AccessWidth::Dword,
                    fault_ip,
                    ReadDest::Gpr32(HostReg::RAX),
                );
                let d = HostReg::from_guest(dst).raw();
                match op {
                    AddSubOp::Add => {
                        if flags {
                            asm!(self.ops; add Rd(d), eax);
                            self.host_flags = HostFlags::InHostExact;
                        } else {
                            asm!(self.ops; lea Rd(d), [Rq(d) + rax]);
                        }
                    }
                    AddSubOp::Sub => {
                        asm!(self.ops; sub Rd(d), eax);
                        if flags {
                            self.host_flags = HostFlags::InHostExact;
                        }
                    }
                }
            }
            MicroOp::AddSubMem32R32 {
                op,
                addr,
                src,
                flags,
            } => {
                let kind = match op {
                    AddSubOp::Add => Rmw32Kind::Add(HostReg::from_guest(src)),
                    AddSubOp::Sub => Rmw32Kind::Sub(HostReg::from_guest(src)),
                };
                self.emit_mem_rmw32(addr, kind, flags, fault_ip, next_ip, smc_step_refund);
            }
            MicroOp::CmpR32R32 { lhs, rhs } => {
                let (l, r) = (
                    HostReg::from_guest(lhs).raw(),
                    HostReg::from_guest(rhs).raw(),
                );
                asm!(self.ops; cmp Rd(l), Rd(r));
                self.host_flags = HostFlags::InHostExact;
            }
            MicroOp::CmpR32Imm { lhs, imm } => {
                let l = HostReg::from_guest(lhs).raw();
                let val = imm as i32;
                asm!(self.ops; cmp Rd(l), val);
                self.host_flags = HostFlags::InHostExact;
            }
            MicroOp::CmpR32Mem32 { lhs, addr } => {
                self.emit_mem_read(
                    addr,
                    AccessWidth::Dword,
                    fault_ip,
                    ReadDest::Gpr32(HostReg::RAX),
                );
                let l = HostReg::from_guest(lhs).raw();
                asm!(self.ops; cmp Rd(l), eax);
                self.host_flags = HostFlags::InHostExact;
            }
            MicroOp::CmpMem32Imm { addr, imm } => {
                self.emit_mem_read(
                    addr,
                    AccessWidth::Dword,
                    fault_ip,
                    ReadDest::Gpr32(HostReg::RAX),
                );
                let val = imm as i32;
                asm!(self.ops; cmp eax, val);
                self.host_flags = HostFlags::InHostExact;
            }
            MicroOp::IncDecR32 { dst, dec, flags } => {
                let d = HostReg::from_guest(dst).raw();
                if flags {
                    if self.host_flags == HostFlags::InMemory {
                        asm!(self.ops; bt DWORD [rbx + OFF_EFLAGS], 0);
                    }
                    if dec {
                        asm!(self.ops; dec Rd(d));
                    } else {
                        asm!(self.ops; inc Rd(d));
                    }
                    self.host_flags = HostFlags::InHostExact;
                } else if dec {
                    asm!(self.ops; lea Rd(d), [Rq(d) - 1]);
                } else {
                    asm!(self.ops; lea Rd(d), [Rq(d) + 1]);
                }
            }
            MicroOp::IncDecMem32 { addr, dec, flags } => {
                let kind = if dec { Rmw32Kind::Dec } else { Rmw32Kind::Inc };
                self.emit_mem_rmw32(addr, kind, flags, fault_ip, next_ip, smc_step_refund);
            }
            MicroOp::TestR32R32 { lhs, rhs } => {
                let (l, r) = (
                    HostReg::from_guest(lhs).raw(),
                    HostReg::from_guest(rhs).raw(),
                );
                asm!(self.ops; test Rd(l), Rd(r));
                self.host_flags = HostFlags::InHostLogic;
            }
            MicroOp::TestR32Imm { lhs, imm } => {
                let l = HostReg::from_guest(lhs).raw();
                let val = imm as i32;
                asm!(self.ops; test Rd(l), val);
                self.host_flags = HostFlags::InHostLogic;
            }
            MicroOp::TestMem8Imm { addr, imm } => {
                self.emit_mem_read(
                    addr,
                    AccessWidth::Byte,
                    fault_ip,
                    ReadDest::Gpr32(HostReg::RAX),
                );
                let val = imm as i8;
                asm!(self.ops; test al, val);
                self.host_flags = HostFlags::InHostLogic;
            }
            MicroOp::AluR8R8 {
                op,
                dst,
                src,
                flags,
            } => {
                let (d, s) = (
                    HostReg::from_guest(dst).raw(),
                    HostReg::from_guest(src).raw(),
                );
                match op {
                    AluOp::Adc | AluOp::Sbb => {
                        if self.host_flags == HostFlags::InMemory {
                            asm!(self.ops; bt DWORD [rbx + OFF_EFLAGS], 0);
                        }
                        if op == AluOp::Adc {
                            asm!(self.ops; adc Rb(d), Rb(s));
                        } else {
                            asm!(self.ops; sbb Rb(d), Rb(s));
                        }
                        self.host_flags = if flags {
                            HostFlags::InHostExact
                        } else {
                            HostFlags::InMemory
                        };
                    }
                    AluOp::Add | AluOp::Sub => {
                        if !flags {
                            self.flush_flags();
                        }
                        if op == AluOp::Add {
                            asm!(self.ops; add Rb(d), Rb(s));
                        } else {
                            asm!(self.ops; sub Rb(d), Rb(s));
                        }
                        if flags {
                            self.host_flags = HostFlags::InHostExact;
                        }
                    }
                    AluOp::Cmp => {
                        asm!(self.ops; cmp Rb(d), Rb(s));
                        self.host_flags = HostFlags::InHostExact;
                    }
                }
            }
            MicroOp::AluR8Imm {
                op,
                dst,
                imm,
                flags,
            } => {
                let d = HostReg::from_guest(dst).raw();
                let val = imm as i8;
                match op {
                    AluOp::Adc | AluOp::Sbb => {
                        if self.host_flags == HostFlags::InMemory {
                            asm!(self.ops; bt DWORD [rbx + OFF_EFLAGS], 0);
                        }
                        if op == AluOp::Adc {
                            asm!(self.ops; adc Rb(d), val);
                        } else {
                            asm!(self.ops; sbb Rb(d), val);
                        }
                        self.host_flags = if flags {
                            HostFlags::InHostExact
                        } else {
                            HostFlags::InMemory
                        };
                    }
                    AluOp::Add | AluOp::Sub => {
                        if !flags {
                            self.flush_flags();
                        }
                        if op == AluOp::Add {
                            asm!(self.ops; add Rb(d), val);
                        } else {
                            asm!(self.ops; sub Rb(d), val);
                        }
                        if flags {
                            self.host_flags = HostFlags::InHostExact;
                        }
                    }
                    AluOp::Cmp => {
                        asm!(self.ops; cmp Rb(d), val);
                        self.host_flags = HostFlags::InHostExact;
                    }
                }
            }
            MicroOp::LogicR8Imm {
                op,
                dst,
                imm,
                flags,
            } => {
                let d = HostReg::from_guest(dst).raw();
                let val = imm as i8;
                if !flags && op != LogicOp::Test {
                    self.flush_flags();
                }
                match op {
                    LogicOp::And => asm!(self.ops; and Rb(d), val),
                    LogicOp::Or => asm!(self.ops; or Rb(d), val),
                    LogicOp::Xor => asm!(self.ops; xor Rb(d), val),
                    LogicOp::Test => asm!(self.ops; test Rb(d), val),
                }
                if flags || op == LogicOp::Test {
                    self.host_flags = HostFlags::InHostLogic;
                }
            }
            MicroOp::LogicR8R8 {
                op,
                dst,
                src,
                flags,
            } => {
                let (d, s) = (
                    HostReg::from_guest(dst).raw(),
                    HostReg::from_guest(src).raw(),
                );
                if !flags && op != LogicOp::Test {
                    self.flush_flags();
                }
                match op {
                    LogicOp::And => asm!(self.ops; and Rb(d), Rb(s)),
                    LogicOp::Or => asm!(self.ops; or Rb(d), Rb(s)),
                    LogicOp::Xor => asm!(self.ops; xor Rb(d), Rb(s)),
                    LogicOp::Test => asm!(self.ops; test Rb(d), Rb(s)),
                }
                if flags || op == LogicOp::Test {
                    self.host_flags = HostFlags::InHostLogic;
                }
            }
            MicroOp::NotR32 { dst } => {
                let d = HostReg::from_guest(dst).raw();
                asm!(self.ops; not Rd(d));
            }
            MicroOp::Cdq => {
                self.flush_flags();
                asm!(self.ops;
                    mov eax, r8d
                    ; sar eax, 31
                    ; mov r10d, eax
                );
            }
            MicroOp::ImulR32R32 { dst, src, flags } => {
                self.flush_flags();
                let (d, s) = (
                    HostReg::from_guest(dst).raw(),
                    HostReg::from_guest(src).raw(),
                );
                asm!(self.ops; imul Rd(d), Rd(s));
                if flags {
                    let cf_of = (CF | OF) as i32;
                    let keep_mask = !(CF | OF) as i32;
                    asm!(self.ops;
                        seto al
                        ; movzx eax, al
                        ; neg eax
                        ; and eax, cf_of
                        ; and DWORD [rbx + OFF_EFLAGS], keep_mask
                        ; or DWORD [rbx + OFF_EFLAGS], eax
                    );
                }
            }
            MicroOp::Mul32R32 { src, flags } => {
                self.flush_flags();
                let s = HostReg::from_guest(src).raw();
                asm!(self.ops;
                    mov eax, r8d
                    ; mul Rd(s)
                    ; mov r8d, eax
                    ; mov r10d, edx
                );
                if flags {
                    let cf_of = (CF | OF) as i32;
                    let keep_mask = !(CF | OF) as i32;
                    asm!(self.ops;
                        seto al
                        ; movzx eax, al
                        ; neg eax
                        ; and eax, cf_of
                        ; and DWORD [rbx + OFF_EFLAGS], keep_mask
                        ; or DWORD [rbx + OFF_EFLAGS], eax
                    );
                }
            }
            MicroOp::Mul32Mem32 { addr, flags } => {
                self.emit_mem_read(
                    addr,
                    AccessWidth::Dword,
                    fault_ip,
                    ReadDest::Gpr32(HostReg::RAX),
                );
                asm!(self.ops;
                    mul r8d
                    ; mov r8d, eax
                    ; mov r10d, edx
                );
                if flags {
                    let cf_of = (CF | OF) as i32;
                    let keep_mask = !(CF | OF) as i32;
                    asm!(self.ops;
                        seto al
                        ; movzx eax, al
                        ; neg eax
                        ; and eax, cf_of
                        ; and DWORD [rbx + OFF_EFLAGS], keep_mask
                        ; or DWORD [rbx + OFF_EFLAGS], eax
                    );
                }
            }
            MicroOp::IdivR32 { divisor } => {
                self.read_cache = None;
                self.flush_flags();
                let d = HostReg::from_guest(divisor).raw();
                let div_zero = self.ops.new_dynamic_label();
                let div_ovf = self.ops.new_dynamic_label();
                let div_range = self.ops.new_dynamic_label();
                let do_div = self.ops.new_dynamic_label();
                asm!(self.ops;
                    movsxd rcx, Rd(d)
                    ; test rcx, rcx
                    ; jz =>div_zero
                    ; mov eax, r8d
                    ; mov rdx, r10
                    ; shl rdx, 32
                    ; or rax, rdx
                    ; mov rdx, QWORD i64::MIN
                    ; cmp rax, rdx
                    ; jne =>do_div
                    ; cmp rcx, -1
                    ; je =>div_ovf
                    ; =>do_div
                    ; cqo
                    ; idiv rcx
                    ; movsxd rcx, eax
                    ; cmp rax, rcx
                    ; jne =>div_range
                    ; mov r8d, eax
                    ; mov r10d, edx
                );
                self.stubs.push(SlowStub::StaticTrap {
                    label: div_zero,
                    fault_ip,
                    message: "native x86 division by zero",
                });
                self.stubs.push(SlowStub::StaticTrap {
                    label: div_ovf,
                    fault_ip,
                    message: "native x86 signed division overflow",
                });
                self.stubs.push(SlowStub::StaticTrap {
                    label: div_range,
                    fault_ip,
                    message: "native x86 quotient exceeds register width",
                });
            }
            MicroOp::AdcSbbR32R32 {
                sub,
                dst,
                src,
                flags,
            } => {
                let (d, s) = (
                    HostReg::from_guest(dst).raw(),
                    HostReg::from_guest(src).raw(),
                );
                if self.host_flags == HostFlags::InMemory {
                    asm!(self.ops; bt DWORD [rbx + OFF_EFLAGS], 0);
                }
                if sub {
                    asm!(self.ops; sbb Rd(d), Rd(s));
                } else {
                    asm!(self.ops; adc Rd(d), Rd(s));
                }
                self.host_flags = if flags {
                    HostFlags::InHostExact
                } else {
                    HostFlags::InMemory
                };
            }
            MicroOp::AdcSbbR32Imm {
                sub,
                dst,
                imm,
                flags,
            } => {
                let d = HostReg::from_guest(dst).raw();
                let val = imm as i32;
                if self.host_flags == HostFlags::InMemory {
                    asm!(self.ops; bt DWORD [rbx + OFF_EFLAGS], 0);
                }
                if sub {
                    asm!(self.ops; sbb Rd(d), val);
                } else {
                    asm!(self.ops; adc Rd(d), val);
                }
                self.host_flags = if flags {
                    HostFlags::InHostExact
                } else {
                    HostFlags::InMemory
                };
            }
            MicroOp::ShiftR32Imm {
                op,
                dst,
                count,
                flags,
            } => {
                if !flags {
                    self.flush_flags();
                    let d = HostReg::from_guest(dst).raw();
                    let c = count as i8;
                    match op {
                        HotShiftOp::Shl => asm!(self.ops; shl Rd(d), c),
                        HotShiftOp::Shr => asm!(self.ops; shr Rd(d), c),
                        HotShiftOp::Sar => asm!(self.ops; sar Rd(d), c),
                    }
                } else {
                    self.emit_shift_flags_call(op.to_shift_op(), dst, count);
                }
            }
            MicroOp::ShiftR32Cl { op, dst, flags } => {
                self.read_cache = None;
                self.flush_flags();
                if !flags {
                    let d = HostReg::from_guest(dst).raw();
                    asm!(self.ops; mov ecx, r9d);
                    match op {
                        HotShiftOp::Shl => asm!(self.ops; shl Rd(d), cl),
                        HotShiftOp::Shr => asm!(self.ops; shr Rd(d), cl),
                        HotShiftOp::Sar => asm!(self.ops; sar Rd(d), cl),
                    }
                } else {
                    let op_kind = i32::from(op.to_shift_op() as u8);
                    let helper = helper_shift_flags as *const () as usize as i64;
                    let slot = i32::from(dst.raw());
                    asm!(self.ops;
                        mov esi, r9d
                        ; and esi, 31
                        ; shl esi, 8
                        ; or esi, op_kind
                        ; mov edx, slot
                        ; xor ecx, ecx
                        ; mov rax, QWORD helper
                        ; call =>self.trampoline_cold
                    );
                }
            }
            MicroOp::Cold(idx) => {
                self.read_cache = None;
                self.flush_flags();
                let global_idx = (cold_base + usize::from(idx)) as i64;
                let helper = helper_cold as *const () as usize as i64;
                let fip = fault_ip as i32;
                let nip = next_ip as i32;
                let smc = STATUS_SMC as i32;
                let ok_label = self.ops.new_dynamic_label();
                let err_label = self.ops.new_dynamic_label();
                asm!(self.ops;
                    mov rsi, QWORD global_idx
                    ; mov edx, fip
                    ; xor ecx, ecx
                    ; mov rax, QWORD helper
                    ; call =>self.trampoline_cold
                    ; cmp DWORD [rbx + OFF_STATUS], 0
                    ; je =>ok_label
                    ; cmp DWORD [rbx + OFF_STATUS], smc
                    ; jne =>err_label
                );
                if smc_step_refund != 0 {
                    asm!(self.ops; add rbp, smc_step_refund);
                }
                asm!(self.ops;
                    mov DWORD [rbx + OFF_EXIT_IP], nip
                    ; =>err_label
                    ; jmp =>self.epilogue
                    ; =>ok_label
                );
            }
        }
        match op {
            MicroOp::MovR32R32 { dst, .. }
            | MicroOp::MovR32Imm { dst, .. }
            | MicroOp::MovR8Imm { dst, .. }
            | MicroOp::MovR8R8 { dst, .. }
            | MicroOp::Lea32 { dst, .. }
            | MicroOp::MovdR32Mm { dst, .. }
            | MicroOp::Xmm(XmmOp::MovdR32Xmm { dst, .. })
            | MicroOp::BinR32R32 { dst, .. }
            | MicroOp::BinR32Imm { dst, .. }
            | MicroOp::AddSubR32Mem32 { dst, .. }
            | MicroOp::IncDecR32 { dst, .. }
            | MicroOp::AluR8R8 { dst, .. }
            | MicroOp::AluR8Imm { dst, .. }
            | MicroOp::AdcSbbR32R32 { dst, .. }
            | MicroOp::AdcSbbR32Imm { dst, .. }
            | MicroOp::NotR32 { dst }
            | MicroOp::ImulR32R32 { dst, .. }
            | MicroOp::ShiftR32Imm { dst, .. }
            | MicroOp::ShiftR32Cl { dst, .. } => self.invalidate_read_cache_reg(dst),
            MicroOp::LogicR8Imm { op, dst, .. } | MicroOp::LogicR8R8 { op, dst, .. }
                if op != LogicOp::Test =>
            {
                self.invalidate_read_cache_reg(dst);
            }
            MicroOp::Cdq => self.invalidate_read_cache_reg(RegSlot::EDX),
            MicroOp::Mul32R32 { .. } | MicroOp::Mul32Mem32 { .. } | MicroOp::IdivR32 { .. } => {
                self.invalidate_read_cache_reg(RegSlot::EAX);
                self.invalidate_read_cache_reg(RegSlot::EDX);
            }
            MicroOp::PushR32(_) | MicroOp::PopR32(_) => {
                self.read_cache = None;
            }
            _ => {}
        }
    }

    fn emit_shift_flags_call(&mut self, op: ShiftOp, dst: RegSlot, count: u8) {
        self.read_cache = None;
        self.flush_flags();
        let packed = (u64::from(op as u8) | (u64::from(count) << 8)) as i64;
        let helper = helper_shift_flags as *const () as usize as i64;
        let slot = i32::from(dst.raw());
        asm!(self.ops;
            mov rsi, QWORD packed
            ; mov edx, slot
            ; xor ecx, ecx
            ; mov rax, QWORD helper
            ; call =>self.trampoline_cold
        );
    }

    fn emit_exit_to(
        &mut self,
        next_ip: u32,
        target_label: Option<DynamicLabel>,
        next_block_ip: Option<u32>,
    ) {
        self.flush_flags();
        if next_ip == RETURN {
            let status = STATUS_RETURNED as i32;
            let ret_ip = RETURN as i32;
            asm!(self.ops;
                mov DWORD [rbx + OFF_STATUS], status
                ; mov DWORD [rbx + OFF_EXIT_IP], ret_ip
                ; jmp =>self.epilogue
            );
        } else if let Some(label) = target_label {
            if next_block_ip != Some(next_ip) {
                asm!(self.ops; jmp =>label);
            }
        } else {
            let status = STATUS_CONTINUE as i32;
            let nip = next_ip as i32;
            asm!(self.ops;
                mov DWORD [rbx + OFF_STATUS], status
                ; mov DWORD [rbx + OFF_EXIT_IP], nip
                ; jmp =>self.epilogue
            );
        }
    }

    fn emit_exit_dynamic_eax(&mut self) {
        self.flush_flags();
        let not_ret = self.ops.new_dynamic_label();
        let ret_ip = RETURN as i32;
        let st_ret = STATUS_RETURNED as i32;
        let st_cont = STATUS_CONTINUE as i32;
        asm!(self.ops;
            mov DWORD [rbx + OFF_EXIT_IP], eax
            ; cmp eax, ret_ip
            ; jne =>not_ret
            ; mov DWORD [rbx + OFF_STATUS], st_ret
            ; jmp =>self.epilogue
            ; =>not_ret
            ; mov DWORD [rbx + OFF_STATUS], st_cont
            ; jmp =>self.epilogue
        );
    }

    fn emit_read_operand_to_eax(&mut self, src: Operand, fault_ip: u32) {
        match src {
            Operand::Reg(view) if view.width == IntWidth::Dword => {
                let s = HostReg::from_guest(view.slot).raw();
                asm!(self.ops; mov eax, Rd(s));
            }
            Operand::Reg(view) => {
                self.flush_flags();
                let packed = (u64::from(view.slot.raw())
                    | (u64::from(view.shift) << 8)
                    | (u64::from(view.width.bytes() as u8) << 16))
                    as i64;
                let helper = helper_read_reg_view as *const () as usize as i64;
                asm!(self.ops;
                    mov rsi, QWORD packed
                    ; xor edx, edx
                    ; xor ecx, ecx
                    ; mov rax, QWORD helper
                    ; call =>self.trampoline_cold
                );
            }
            Operand::Mem(addr, width) => {
                self.emit_mem_read(
                    addr,
                    AccessWidth::from_width(width),
                    fault_ip,
                    ReadDest::Gpr32(HostReg::RAX),
                );
            }
            Operand::Imm(v, _) => {
                let val = v as i32;
                asm!(self.ops; mov eax, val);
            }
            Operand::Mmx(slot) => {
                if self.vec_map == VectorMap::MmxInRegs {
                    let s = HostXmm::from_mmx(slot).raw();
                    asm!(self.ops; movd eax, Rx(s));
                } else {
                    let off = OFF_MMX + (slot.index() as i32) * 8;
                    asm!(self.ops; mov eax, DWORD [rbx + off]);
                }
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
                    slot_tag,
                    addr,
                } => {
                    let fip = fault_ip as i32;
                    asm!(self.ops; =>slow_label);
                    self.emit_eval_addr(HostReg::RAX, addr);
                    if width == AccessWidth::Oword {
                        let helper = helper_read128 as *const () as usize as i64;
                        let stag = i32::from(slot_tag);
                        asm!(self.ops;
                            mov esi, eax
                            ; mov edx, fip
                            ; mov ecx, stag
                            ; mov rax, QWORD helper
                            ; call =>self.trampoline_io
                            ; cmp DWORD [rbx + OFF_STATUS], 0
                            ; jne =>self.epilogue
                        );
                    } else {
                        let helper = helper_read as *const () as usize as i64;
                        let width_and_slot = (width.bytes() as i32) | (i32::from(slot_tag) << 8);
                        asm!(self.ops;
                            mov esi, eax
                            ; mov edx, width_and_slot
                            ; mov ecx, fip
                            ; mov rax, QWORD helper
                            ; call =>self.trampoline_io
                            ; cmp DWORD [rbx + OFF_STATUS], 0
                            ; jne =>self.epilogue
                        );
                    }
                    match dest {
                        ReadDest::Gpr32(dst) => {
                            if dst != HostReg::RAX {
                                asm!(self.ops; mov Rd(dst.raw()), eax);
                            }
                        }
                        ReadDest::Gpr8Low(dst) => {
                            asm!(self.ops; mov Rb(dst.raw()), al);
                        }
                        ReadDest::Xmm32(dst) => {
                            asm!(self.ops; movd Rx(dst.raw()), eax);
                        }
                        ReadDest::Xmm64(dst) => {
                            asm!(self.ops; movq Rx(dst.raw()), rax);
                        }
                        ReadDest::Xmm128(dst) => {
                            asm!(self.ops; movdqu Rx(dst.raw()), OWORD [rbx + OFF_XMM_SCRATCH]);
                        }
                        ReadDest::Simd64(op, dst) => {
                            asm!(self.ops; movq xmm9, rax);
                            self.emit_simd_rr(op, dst, HostXmm(9));
                        }
                        ReadDest::XmmAlu128(op, dst) => {
                            asm!(self.ops; movdqu xmm9, OWORD [rbx + OFF_XMM_SCRATCH]);
                            self.emit_xmm_alu_rr(op, dst, HostXmm(9));
                        }
                        ReadDest::MmxMem32(dst) | ReadDest::MmxMem64(dst) => {
                            let off = OFF_MMX + (dst.index() as i32) * 8;
                            asm!(self.ops; mov QWORD [rbx + off], rax);
                        }
                        ReadDest::Simd64MemDst(op, dst) => {
                            let off = OFF_MMX + (dst.index() as i32) * 8;
                            asm!(self.ops;
                                movq xmm10, QWORD [rbx + off]
                                ; movq xmm11, rax
                            );
                            self.emit_simd_rr(op, HostXmm(10), HostXmm(11));
                            asm!(self.ops; movq QWORD [rbx + off], xmm10);
                        }
                    }
                    // Force any subsequent ReadBaseCache check (`jae` against RCX=0) to miss cleanly.
                    asm!(self.ops;
                        xor ecx, ecx
                        ; jmp =>done_label
                    );
                }
                SlowStub::Write {
                    slow_label,
                    done_label,
                    width,
                    fault_ip,
                    smc_next_ip,
                    smc_step_refund,
                    slot_tag,
                    addr,
                    src,
                } => {
                    let smc = STATUS_SMC as i32;
                    let ok_label = self.ops.new_dynamic_label();
                    let err_label = self.ops.new_dynamic_label();
                    asm!(self.ops; =>slow_label);
                    self.emit_eval_addr(HostReg::RAX, addr);
                    if width == AccessWidth::Oword {
                        let WriteSrc::Xmm128(xmm) = src else {
                            unreachable!("128-bit write requires Xmm128 source");
                        };
                        let helper = helper_write128 as *const () as usize as i64;
                        let fip = fault_ip as i32;
                        let stag = i32::from(slot_tag);
                        asm!(self.ops;
                            movdqu OWORD [rbx + OFF_XMM_SCRATCH], Rx(xmm.raw())
                            ; mov esi, eax
                            ; mov edx, fip
                            ; mov ecx, stag
                            ; mov rax, QWORD helper
                            ; call =>self.trampoline_io
                            ; cmp DWORD [rbx + OFF_STATUS], 0
                            ; je =>ok_label
                            ; cmp DWORD [rbx + OFF_STATUS], smc
                            ; jne =>err_label
                        );
                    } else {
                        let width_and_ip = ((u64::from(fault_ip) << 32)
                            | (u64::from(slot_tag) << 8)
                            | (width.bytes() as u64))
                            as i64;
                        let helper = helper_write as *const () as usize as i64;
                        asm!(self.ops;
                            mov esi, eax
                            ; mov rdx, QWORD width_and_ip
                        );
                        match src {
                            WriteSrc::Gpr32(reg) => asm!(self.ops; mov ecx, Rd(reg.raw())),
                            WriteSrc::Imm32(imm) => {
                                let val = imm as i32;
                                asm!(self.ops; mov ecx, val);
                            }
                            WriteSrc::Xmm32(xmm) => asm!(self.ops; movd ecx, Rx(xmm.raw())),
                            WriteSrc::Xmm64(xmm) => asm!(self.ops; movq rcx, Rx(xmm.raw())),
                            WriteSrc::MmxMem32(slot) => {
                                let off = OFF_MMX + (slot.index() as i32) * 8;
                                asm!(self.ops; mov ecx, DWORD [rbx + off]);
                            }
                            WriteSrc::MmxMem64(slot) => {
                                let off = OFF_MMX + (slot.index() as i32) * 8;
                                asm!(self.ops; mov rcx, QWORD [rbx + off]);
                            }
                            WriteSrc::Xmm128(_) => unreachable!("128-bit handled above"),
                        }
                        asm!(self.ops;
                            mov rax, QWORD helper
                            ; call =>self.trampoline_io
                            ; cmp DWORD [rbx + OFF_STATUS], 0
                            ; je =>ok_label
                            ; cmp DWORD [rbx + OFF_STATUS], smc
                            ; jne =>err_label
                        );
                    }
                    if smc_step_refund != 0 {
                        asm!(self.ops; add rbp, smc_step_refund);
                    }
                    if let Some(ip) = smc_next_ip {
                        let nip = ip as i32;
                        asm!(self.ops; mov DWORD [rbx + OFF_EXIT_IP], nip);
                    }
                    asm!(self.ops;
                        =>err_label
                        ; jmp =>self.epilogue
                        ; =>ok_label
                        ; jmp =>done_label
                    );
                }
                SlowStub::StepLimit {
                    label,
                    block_ip,
                    step_refund,
                } => {
                    let st = STATUS_STEP_LIMIT as i32;
                    let bip = block_ip as i32;
                    asm!(self.ops;
                        =>label
                        ; add rbp, step_refund
                        ; mov DWORD [rbx + OFF_STATUS], st
                        ; mov DWORD [rbx + OFF_EXIT_IP], bip
                        ; jmp =>self.epilogue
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
                    slot_tag,
                    addr,
                } => {
                    let read_helper = helper_read as *const () as usize as i64;
                    let write_helper = helper_write as *const () as usize as i64;
                    let width_and_ip =
                        ((u64::from(fault_ip) << 32) | (u64::from(slot_tag) << 8) | 4u64) as i64;
                    let fip = fault_ip as i32;
                    let nip = smc_next_ip as i32;
                    let smc = STATUS_SMC as i32;
                    asm!(self.ops; =>slow_label);
                    self.emit_eval_addr(HostReg::RAX, addr);
                    asm!(self.ops;
                        mov DWORD [rbx + OFF_EXIT_IP], eax
                        ; mov esi, eax
                        ; mov edx, 4
                        ; mov ecx, fip
                        ; mov rax, QWORD read_helper
                        ; call =>self.trampoline_io
                        ; cmp DWORD [rbx + OFF_STATUS], 0
                        ; jne =>self.epilogue
                    );
                    match kind {
                        Rmw32Kind::Add(src) => asm!(self.ops; add eax, Rd(src.raw())),
                        Rmw32Kind::Sub(src) => asm!(self.ops; sub eax, Rd(src.raw())),
                        Rmw32Kind::Inc => {
                            if flags {
                                asm!(self.ops; bt DWORD [rbx + OFF_EFLAGS], 0);
                            }
                            asm!(self.ops; inc eax);
                        }
                        Rmw32Kind::Dec => {
                            if flags {
                                asm!(self.ops; bt DWORD [rbx + OFF_EFLAGS], 0);
                            }
                            asm!(self.ops; dec eax);
                        }
                    }
                    asm!(self.ops; mov ecx, eax);
                    if flags {
                        let mask = ALU_FLAG_MASK as i32;
                        asm!(self.ops;
                            pushfq
                            ; pop rdx
                            ; and edx, mask
                            ; mov DWORD [rbx + OFF_EFLAGS], edx
                        );
                    }
                    let ok_label = self.ops.new_dynamic_label();
                    let err_label = self.ops.new_dynamic_label();
                    asm!(self.ops;
                        mov esi, DWORD [rbx + OFF_EXIT_IP]
                        ; mov rdx, QWORD width_and_ip
                        ; mov rax, QWORD write_helper
                        ; call =>self.trampoline_io
                        ; cmp DWORD [rbx + OFF_STATUS], 0
                        ; je =>ok_label
                        ; cmp DWORD [rbx + OFF_STATUS], smc
                        ; jne =>err_label
                    );
                    if smc_step_refund != 0 {
                        asm!(self.ops; add rbp, smc_step_refund);
                    }
                    asm!(self.ops;
                        mov DWORD [rbx + OFF_EXIT_IP], nip
                        ; =>err_label
                        ; jmp =>self.epilogue
                        ; =>ok_label
                    );
                    if flags {
                        asm!(self.ops;
                            mov eax, DWORD [rbx + OFF_EFLAGS]
                            ; push rax
                            ; popfq
                        );
                    }
                    asm!(self.ops; jmp =>done_label);
                }
                SlowStub::StaticTrap {
                    label,
                    fault_ip,
                    message,
                } => {
                    let fip = fault_ip as i32;
                    let ptr = message.as_ptr() as usize as i64;
                    let len = message.len() as i64;
                    let helper = helper_trap as *const () as usize as i64;
                    asm!(self.ops;
                        =>label
                        ; mov esi, fip
                        ; mov rdx, QWORD ptr
                        ; mov rcx, QWORD len
                        ; mov rax, QWORD helper
                        ; call =>self.trampoline_cold
                        ; jmp =>self.epilogue
                    );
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
    let plan = RegionPlan::build(region_blocks, all_blocks);
    let mut compiler = RegionCompiler::new(VectorMap::from_plan(&plan))?;
    let mut block_labels: HashMap<u32, (DynamicLabel, bool)> =
        HashMap::with_capacity(region_blocks.len());
    let mut trap_messages: Vec<Box<str>> = Vec::new();

    let mut in_degree: HashMap<u32, usize> = HashMap::with_capacity(region_blocks.len());
    for (pos, &(ip, id)) in region_blocks.iter().enumerate() {
        let label = compiler.ops.new_dynamic_label();
        block_labels.insert(ip, (label, plan.block_reads_flags[pos]));
        if pos == 0 {
            *in_degree.entry(ip).or_insert(0) += 1;
        }
        match &all_blocks[id.0 as usize].terminator {
            Terminator::Fallthrough { next_ip, .. } => {
                *in_degree.entry(*next_ip).or_insert(0) += 1;
            }
            Terminator::JumpDirect { target_ip, .. } => {
                *in_degree.entry(*target_ip).or_insert(0) += 1;
            }
            Terminator::Branch {
                taken_ip,
                fallthrough_ip,
                ..
            }
            | Terminator::Loop {
                taken_ip,
                fallthrough_ip,
                ..
            } => {
                *in_degree.entry(*taken_ip).or_insert(0) += 1;
                *in_degree.entry(*fallthrough_ip).or_insert(0) += 1;
            }
            Terminator::CallDirect {
                target_ip,
                return_ip,
                ..
            } => {
                *in_degree.entry(*target_ip).or_insert(0) += 1;
                *in_degree.entry(*return_ip).or_insert(0) += 1;
            }
            Terminator::JumpIndirect { .. }
            | Terminator::CallIndirect { .. }
            | Terminator::Ret { .. }
            | Terminator::Trap { .. } => {}
        }
    }

    let entry_offset = compiler.ops.offset();
    compiler.emit_prologue();
    let entry_label = block_labels[&region_blocks[0].0].0;
    asm!(compiler.ops; jmp =>entry_label);

    let mut carried_read_cache: Option<ReadBaseCache> = None;

    for (pos, &(start_ip, id)) in region_blocks.iter().enumerate() {
        let block = &all_blocks[id.0 as usize];
        let (label, _) = block_labels[&start_ip];
        let cold_base = plan.cold_bases[pos];
        let next_block_ip = region_blocks.get(pos + 1).map(|&(ip, _)| ip);
        asm!(compiler.ops; =>label);
        compiler.host_flags = HostFlags::InMemory;
        compiler.read_cache = carried_read_cache.take();

        // Per-block step budget check (exact boundary handoff to interpreter).
        let step_bail = compiler.ops.new_dynamic_label();
        let steps = block.step_count as i32;
        asm!(compiler.ops;
            sub rbp, steps
            ; js =>step_bail
        );
        compiler.stubs.push(SlowStub::StepLimit {
            label: step_bail,
            block_ip: start_ip,
            step_refund: steps,
        });

        for (index, &op) in block.ops.iter().enumerate() {
            let fault_ip = block.ips[index];
            let next_ip = block.next_ips[index];
            let smc_refund = steps - ((index + 1) as i32);
            compiler.emit_micro(op, fault_ip, next_ip, smc_refund, cold_base);
        }

        let term_ip = *block.ips.last().unwrap_or(&start_ip);
        let lookup = |ip: u32| -> (Option<DynamicLabel>, bool) {
            match block_labels.get(&ip) {
                Some(&(lbl, reads)) => (Some(lbl), reads),
                None => (None, true),
            }
        };
        let can_carry_to = |target_ip: u32| {
            next_block_ip == Some(target_ip) && in_degree.get(&target_ip) == Some(&1)
        };

        match &block.terminator {
            Terminator::Fallthrough { next_ip, .. } => {
                let (lbl, _) = lookup(*next_ip);
                compiler.emit_exit_to(*next_ip, lbl, next_block_ip);
                if can_carry_to(*next_ip) {
                    carried_read_cache = compiler.read_cache;
                }
            }
            Terminator::JumpDirect { target_ip, .. } => {
                let (lbl, _) = lookup(*target_ip);
                compiler.emit_exit_to(*target_ip, lbl, next_block_ip);
                if can_carry_to(*target_ip) {
                    carried_read_cache = compiler.read_cache;
                }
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
                        let ecx = HostReg::from_guest(RegSlot::ECX).raw();
                        asm!(compiler.ops; test Rd(ecx), Rd(ecx));
                        if let Some(tl) = taken_lbl {
                            asm!(compiler.ops; jz =>tl);
                            compiler.emit_exit_to(*fallthrough_ip, fall_lbl, next_block_ip);
                        } else {
                            let not_taken = compiler.ops.new_dynamic_label();
                            asm!(compiler.ops; jnz =>not_taken);
                            compiler.emit_exit_to(*taken_ip, None, None);
                            asm!(compiler.ops; =>not_taken);
                            compiler.emit_exit_to(*fallthrough_ip, fall_lbl, next_block_ip);
                        }
                        if can_carry_to(*fallthrough_ip) {
                            carried_read_cache = compiler.read_cache;
                        }
                    }
                    Cond::Cxz => {
                        compiler.flush_flags();
                        let ecx = HostReg::from_guest(RegSlot::ECX).raw();
                        asm!(compiler.ops; test Rw(ecx), Rw(ecx));
                        if let Some(tl) = taken_lbl {
                            asm!(compiler.ops; jz =>tl);
                            compiler.emit_exit_to(*fallthrough_ip, fall_lbl, next_block_ip);
                        } else {
                            let not_taken = compiler.ops.new_dynamic_label();
                            asm!(compiler.ops; jnz =>not_taken);
                            compiler.emit_exit_to(*taken_ip, None, None);
                            asm!(compiler.ops; =>not_taken);
                            compiler.emit_exit_to(*fallthrough_ip, fall_lbl, next_block_ip);
                        }
                        if can_carry_to(*fallthrough_ip) {
                            carried_read_cache = compiler.read_cache;
                        }
                    }
                    _ => {
                        if compiler.host_flags == HostFlags::InMemory
                            && let Some(tl) = taken_lbl
                            && compiler.try_emit_mem_flags_jcc(*cond, tl)
                        {
                            compiler.emit_exit_to(*fallthrough_ip, fall_lbl, next_block_ip);
                            if can_carry_to(*fallthrough_ip) {
                                carried_read_cache = compiler.read_cache;
                            }
                        } else if !taken_reads && !fall_reads && taken_lbl.is_some() {
                            // FAST PATH: neither successor reads incoming flags -> ZERO flag save!
                            compiler.load_host_flags_from_mem();
                            compiler.host_flags = HostFlags::InMemory;
                            compiler.emit_jcc(*cond, taken_lbl.unwrap());
                            compiler.emit_exit_to(*fallthrough_ip, fall_lbl, next_block_ip);
                            if can_carry_to(*fallthrough_ip) {
                                carried_read_cache = compiler.read_cache;
                            }
                        } else {
                            // Capture condition in SIL, flush flags cleanly (uses only RAX/RDX), then branch on SIL.
                            compiler.load_host_flags_from_mem();
                            compiler.emit_setcc_sil(*cond);
                            compiler.flush_flags();
                            asm!(compiler.ops; test sil, sil);
                            if let Some(tl) = taken_lbl {
                                asm!(compiler.ops; jnz =>tl);
                                compiler.emit_exit_to(*fallthrough_ip, fall_lbl, next_block_ip);
                            } else {
                                let not_taken = compiler.ops.new_dynamic_label();
                                asm!(compiler.ops; jz =>not_taken);
                                compiler.emit_exit_to(*taken_ip, None, None);
                                asm!(compiler.ops; =>not_taken);
                                compiler.emit_exit_to(*fallthrough_ip, fall_lbl, next_block_ip);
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
                let ecx = HostReg::from_guest(RegSlot::ECX).raw();
                let exit_fall = compiler.ops.new_dynamic_label();
                asm!(compiler.ops;
                    lea Rd(ecx), [Rq(ecx) - 1]
                    ; test Rd(ecx), Rd(ecx)
                    ; jz =>exit_fall
                );
                match kind {
                    LoopKind::Loop => {}
                    LoopKind::Loope => asm!(compiler.ops;
                        bt DWORD [rbx + OFF_EFLAGS], 6
                        ; jnc =>exit_fall
                    ),
                    LoopKind::Loopne => asm!(compiler.ops;
                        bt DWORD [rbx + OFF_EFLAGS], 6
                        ; jc =>exit_fall
                    ),
                }
                compiler.emit_exit_to(*taken_ip, taken_lbl, None);
                asm!(compiler.ops; =>exit_fall);
                compiler.emit_exit_to(*fallthrough_ip, fall_lbl, next_block_ip);
            }
            Terminator::CallDirect {
                target_ip,
                return_ip,
                ..
            } => {
                compiler.flush_flags();
                let esp = HostReg::from_guest(RegSlot::ESP).raw();
                asm!(compiler.ops; lea Rd(esp), [Rq(esp) - 4]);
                let esp_addr = MemAddr::new(Some(RegSlot::ESP), None, 1, 0).unwrap();
                compiler.emit_mem_write(
                    esp_addr,
                    AccessWidth::Dword,
                    term_ip,
                    Some(*target_ip),
                    0,
                    WriteSrc::Imm32(*return_ip),
                );
                let (lbl, _) = lookup(*target_ip);
                compiler.emit_exit_to(*target_ip, lbl, next_block_ip);
            }
            Terminator::CallIndirect { src, return_ip } => {
                compiler.flush_flags();
                compiler.emit_read_operand_to_eax(*src, term_ip);
                let esp = HostReg::from_guest(RegSlot::ESP).raw();
                asm!(compiler.ops;
                    mov DWORD [rbx + OFF_EXIT_IP], eax
                    ; lea Rd(esp), [Rq(esp) - 4]
                );
                let esp_addr = MemAddr::new(Some(RegSlot::ESP), None, 1, 0).unwrap();
                compiler.emit_mem_write(
                    esp_addr,
                    AccessWidth::Dword,
                    term_ip,
                    None,
                    0,
                    WriteSrc::Imm32(*return_ip),
                );
                asm!(compiler.ops; mov eax, DWORD [rbx + OFF_EXIT_IP]);
                compiler.emit_exit_dynamic_eax();
            }
            Terminator::Ret { pop_bytes } => {
                compiler.flush_flags();
                let esp_addr = MemAddr::new(Some(RegSlot::ESP), None, 1, 0).unwrap();
                compiler.emit_mem_read(
                    esp_addr,
                    AccessWidth::Dword,
                    term_ip,
                    ReadDest::Gpr32(HostReg::RAX),
                );
                let esp = HostReg::from_guest(RegSlot::ESP).raw();
                let pop_total = 4 + (*pop_bytes as i32);
                asm!(compiler.ops; lea Rd(esp), [Rq(esp) + pop_total]);
                compiler.emit_exit_dynamic_eax();
            }
            Terminator::Trap { ip, message } => {
                compiler.flush_flags();
                let owned: Box<str> = message.clone();
                let ptr = owned.as_ptr() as usize as i64;
                let len = owned.len() as i64;
                let helper = helper_trap as *const () as usize as i64;
                let tip = (*ip) as i32;
                trap_messages.push(owned);
                asm!(compiler.ops;
                    mov esi, tip
                    ; mov rdx, QWORD ptr
                    ; mov rcx, QWORD len
                    ; mov rax, QWORD helper
                    ; call =>compiler.trampoline_cold
                    ; jmp =>compiler.epilogue
                );
            }
        }
    }

    compiler.emit_slow_stubs();
    compiler.emit_epilogue_and_trampolines();
    let buf = compiler
        .ops
        .finalize()
        .map_err(|_| anyhow!("dynasm x64 JIT finalize failed"))?;
    Ok(JitRegion {
        buffer: ExecBuffer::new(buf, entry_offset),
        cold_ops: plan.cold_ops.into_boxed_slice(),
        _trap_messages: trap_messages.into_boxed_slice(),
    })
}
