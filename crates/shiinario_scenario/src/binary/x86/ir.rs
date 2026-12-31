//! Compact, pre-validated x86 micro-IR for fast basic-block execution.
use super::memory::Width;

pub(super) const REG_NONE: u8 = 8;

/// 32-bit general-purpose register slot (0..8).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct RegSlot(u8);
impl RegSlot {
    pub const EAX: Self = Self(0);
    pub const ECX: Self = Self(1);
    pub const EDX: Self = Self(2);
    pub const EBX: Self = Self(3);
    pub const ESP: Self = Self(4);
    pub const EBP: Self = Self(5);
    pub const ESI: Self = Self(6);
    pub const EDI: Self = Self(7);

    #[inline(always)]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
    #[inline(always)]
    pub const fn raw(self) -> u8 {
        self.0
    }
}

/// MMX register slot (0..8).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct MmxSlot(u8);
impl MmxSlot {
    #[inline(always)]
    pub const fn new(index: u8) -> Option<Self> {
        if index < 8 { Some(Self(index)) } else { None }
    }
    #[inline(always)]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Validated XMM register index (0..8).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct XmmSlot(u8);
impl XmmSlot {
    #[inline(always)]
    pub const fn new(index: u8) -> Option<Self> {
        if index < 8 { Some(Self(index)) } else { None }
    }
    #[inline(always)]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[inline(always)]
    pub const fn raw(self) -> u8 {
        self.0
    }
}

/// Identifier of a compiled basic block in `CodeCache::blocks`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct BlockId(pub u32);

/// Integer operand width (statically guaranteed <= 4 bytes).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(super) enum IntWidth {
    Byte = 1,
    Word = 2,
    Dword = 4,
}
impl IntWidth {
    #[inline(always)]
    pub const fn to_width(self) -> Width {
        match self {
            Self::Byte => Width::Byte,
            Self::Word => Width::Word,
            Self::Dword => Width::Dword,
        }
    }
    #[inline(always)]
    pub const fn bytes(self) -> usize {
        self as usize
    }
    #[inline(always)]
    pub const fn bits(self) -> u32 {
        (self as u32) * 8
    }
    #[inline(always)]
    pub const fn mask32(self) -> u32 {
        match self {
            Self::Byte => 0xff,
            Self::Word => 0xffff,
            Self::Dword => u32::MAX,
        }
    }
    #[inline(always)]
    pub const fn mask64(self) -> u64 {
        self.mask32() as u64
    }
    #[inline(always)]
    pub const fn sign_bit32(self) -> u32 {
        match self {
            Self::Byte => 0x80,
            Self::Word => 0x8000,
            Self::Dword => 0x8000_0000,
        }
    }
    #[inline(always)]
    pub const fn signed(self, value: u32) -> i32 {
        match self {
            Self::Byte => value as i8 as i32,
            Self::Word => value as i16 as i32,
            Self::Dword => value as i32,
        }
    }
    pub const fn from_width(width: Width) -> Option<Self> {
        match width {
            Width::Byte => Some(Self::Byte),
            Width::Word => Some(Self::Word),
            Width::Dword => Some(Self::Dword),
            Width::Qword => None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct RegView {
    pub slot: RegSlot,
    pub width: IntWidth,
    pub shift: u8,
}

/// Branchless SIB + displacement address.
/// Invariant: `base <= 8`, `index <= 8`, `scale_shift <= 3`.
/// Evaluated against `regs: &[u32; 9]` where `regs[8] == 0`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct MemAddr {
    displacement: u32,
    base: u8,
    index: u8,
    scale_shift: u8,
}
impl MemAddr {
    pub const fn new(
        base: Option<RegSlot>,
        index: Option<RegSlot>,
        scale: u32,
        displacement: u32,
    ) -> Option<Self> {
        let scale_shift = match scale {
            1 => 0,
            2 => 1,
            4 => 2,
            8 => 3,
            _ => return None,
        };
        let base = match base {
            Some(slot) => slot.raw(),
            None => REG_NONE,
        };
        let index = match index {
            Some(slot) => slot.raw(),
            None => REG_NONE,
        };
        Some(Self {
            displacement,
            base,
            index,
            scale_shift,
        })
    }

    #[inline(always)]
    pub fn evaluate(self, regs: &[u32; 9]) -> u32 {
        regs[self.base as usize]
            .wrapping_add(regs[self.index as usize] << self.scale_shift)
            .wrapping_add(self.displacement)
    }
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[inline(always)]
    pub const fn base_raw(self) -> u8 {
        self.base
    }
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[inline(always)]
    pub const fn index_raw(self) -> u8 {
        self.index
    }
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[inline(always)]
    pub const fn scale_shift_raw(self) -> u8 {
        self.scale_shift
    }
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[inline(always)]
    pub const fn displacement_raw(self) -> u32 {
        self.displacement
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(super) enum Cond {
    E,
    Ne,
    A,
    Ae,
    B,
    Be,
    G,
    Ge,
    L,
    Le,
    O,
    No,
    S,
    Ns,
    P,
    Np,
    Ecxz,
    Cxz,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(super) enum LoopKind {
    Loop,
    Loope,
    Loopne,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(super) enum SimdOp {
    Pxor,
    Por,
    Pand,
    Pandn,
    Paddb,
    Paddw,
    Paddd,
    Psubb,
    Psubw,
    Psubd,
    Pmullw,
    Pmulhw,
    Pmulhuw,
    Pmaddwd,
    Pcmpeqb,
    Pcmpgtw,
    Punpcklbw,
    Punpcklwd,
    Punpckldq,
    Punpckhbw,
    Punpckhwd,
    Punpckhdq,
    Packuswb,
    Packsswb,
    Packssdw,
    Psrlw,
    Psrld,
    Psrlq,
    Psllw,
    Pslld,
    Psllq,
    Psraw,
    Psrad,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(super) enum AluOp {
    Add,
    Adc,
    Sub,
    Sbb,
    Cmp,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(super) enum LogicOp {
    And,
    Or,
    Xor,
    Test,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(super) enum ShiftOp {
    Shl,
    Shr,
    Sar,
    Rol,
    Ror,
}

/// 128-bit XMM ALU / conversion / shuffle / shift operation (`dst: XmmSlot`, `src: Xmm | Mem128`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(super) enum XmmAluOp {
    Addps,
    Subps,
    Mulps,
    Divps,
    Rcpps,
    Cvtdq2ps,
    Cvtps2dq,
    Cvttps2dq,
    Pxor,
    Por,
    Pand,
    Pandn,
    Paddb,
    Paddw,
    Paddd,
    Psubb,
    Psubw,
    Psubd,
    Pmullw,
    Pmulhw,
    Pmulhuw,
    Pmaddwd,
    Pcmpeqb,
    Pcmpgtw,
    Punpcklbw,
    Punpcklwd,
    Punpckldq,
    Punpckhbw,
    Punpckhwd,
    Punpckhdq,
    Packuswb,
    Packsswb,
    Packssdw,
    Psrlw,
    Psrld,
    Psrlq,
    Psllw,
    Pslld,
    Psllq,
    Psraw,
    Psrad,
}

/// 128-bit XMM immediate shift operation (`dst: XmmSlot`, `imm: u8`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(super) enum XmmShiftImmOp {
    Psrlw,
    Psrld,
    Psrlq,
    Psllw,
    Pslld,
    Psllq,
    Psraw,
    Psrad,
    Pslldq,
    Psrldq,
}

/// Safe-by-construction 128-bit SSE/SSE2 XMM micro-operation.
#[derive(Clone, Copy, Debug)]
pub(super) enum XmmOp {
    Mov128RegReg {
        dst: XmmSlot,
        src: XmmSlot,
    },
    Mov128RegMem {
        dst: XmmSlot,
        addr: MemAddr,
    },
    Mov128MemReg {
        addr: MemAddr,
        src: XmmSlot,
    },
    MovdXmmR32 {
        dst: XmmSlot,
        src: RegSlot,
    },
    MovdR32Xmm {
        dst: RegSlot,
        src: XmmSlot,
    },
    MovdXmmMem32 {
        dst: XmmSlot,
        addr: MemAddr,
    },
    MovdMem32Xmm {
        addr: MemAddr,
        src: XmmSlot,
    },
    MovqXmmXmm {
        dst: XmmSlot,
        src: XmmSlot,
    },
    MovqXmmMem64 {
        dst: XmmSlot,
        addr: MemAddr,
    },
    MovqMem64Xmm {
        addr: MemAddr,
        src: XmmSlot,
    },
    AluReg {
        op: XmmAluOp,
        dst: XmmSlot,
        src: XmmSlot,
    },
    AluMem {
        op: XmmAluOp,
        dst: XmmSlot,
        addr: MemAddr,
    },
    ShiftImm {
        op: XmmShiftImmOp,
        dst: XmmSlot,
        imm: u8,
    },
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum StringOp {
    Movs,
    Stos,
    Lods,
    Cmps { repne: bool },
    Scas { repne: bool },
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Operand {
    Reg(RegView),
    Mmx(MmxSlot),
    Mem(MemAddr, Width),
    Imm(u64, Width),
}
impl Operand {
    #[inline(always)]
    pub const fn width(self) -> Width {
        match self {
            Self::Reg(view) => view.width.to_width(),
            Self::Mmx(_) => Width::Qword,
            Self::Mem(_, width) | Self::Imm(_, width) => width,
        }
    }
    #[inline(always)]
    pub const fn is_mem(self) -> bool {
        matches!(self, Self::Mem(_, _))
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(super) enum HotBinOp {
    Add,
    Sub,
    And,
    Or,
    Xor,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(super) enum AddSubOp {
    Add,
    Sub,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(super) enum HotShiftOp {
    Shl,
    Shr,
    Sar,
}
impl HotShiftOp {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[inline(always)]
    pub const fn to_shift_op(self) -> ShiftOp {
        match self {
            Self::Shl => ShiftOp::Shl,
            Self::Shr => ShiftOp::Shr,
            Self::Sar => ShiftOp::Sar,
        }
    }
}

/// Compact hot-path instruction (16 bytes).
#[derive(Clone, Copy, Debug)]
pub(super) enum MicroOp {
    Nop,
    // 32-bit GPR movement
    MovR32R32 {
        dst: RegSlot,
        src: RegSlot,
    },
    MovR32Imm {
        dst: RegSlot,
        imm: u32,
    },
    MovR32Mem32 {
        dst: RegSlot,
        addr: MemAddr,
    },
    MovMem32R32 {
        addr: MemAddr,
        src: RegSlot,
    },
    MovMem32Imm {
        addr: MemAddr,
        imm: u32,
    },
    MovzxR32Mem8 {
        dst: RegSlot,
        addr: MemAddr,
    },
    MovzxR32Mem16 {
        dst: RegSlot,
        addr: MemAddr,
    },
    MovR8Mem8 {
        dst: RegSlot,
        addr: MemAddr,
    },
    MovMem8R8 {
        addr: MemAddr,
        src: RegSlot,
    },
    MovR8Imm {
        dst: RegSlot,
        imm: u8,
    },
    MovR8R8 {
        dst: RegSlot,
        src: RegSlot,
    },
    Lea32 {
        dst: RegSlot,
        addr: MemAddr,
    },
    PushR32(RegSlot),
    PopR32(RegSlot),
    // MMX movement & SIMD
    MovdMmR32 {
        dst: MmxSlot,
        src: RegSlot,
    },
    MovdR32Mm {
        dst: RegSlot,
        src: MmxSlot,
    },
    MovdMmMem32 {
        dst: MmxSlot,
        addr: MemAddr,
    },
    MovdMem32Mm {
        addr: MemAddr,
        src: MmxSlot,
    },
    MovqMmMm {
        dst: MmxSlot,
        src: MmxSlot,
    },
    MovqMmMem64 {
        dst: MmxSlot,
        addr: MemAddr,
    },
    MovqMem64Mm {
        addr: MemAddr,
        src: MmxSlot,
    },
    SimdMmMm {
        op: SimdOp,
        dst: MmxSlot,
        src: MmxSlot,
    },
    SimdMmMem {
        op: SimdOp,
        dst: MmxSlot,
        addr: MemAddr,
    },
    SimdMmImm {
        op: SimdOp,
        dst: MmxSlot,
        imm: u8,
    },
    // SSE/SSE2 128-bit XMM
    Xmm(XmmOp),
    // 32-bit ALU with dead-flag elimination
    BinR32R32 {
        op: HotBinOp,
        dst: RegSlot,
        src: RegSlot,
        flags: bool,
    },
    BinR32Imm {
        op: HotBinOp,
        dst: RegSlot,
        imm: u32,
        flags: bool,
    },
    AddSubR32Mem32 {
        op: AddSubOp,
        dst: RegSlot,
        addr: MemAddr,
        flags: bool,
    },
    AddSubMem32R32 {
        op: AddSubOp,
        addr: MemAddr,
        src: RegSlot,
        flags: bool,
    },
    CmpR32R32 {
        lhs: RegSlot,
        rhs: RegSlot,
    },
    CmpR32Imm {
        lhs: RegSlot,
        imm: u32,
    },
    CmpR32Mem32 {
        lhs: RegSlot,
        addr: MemAddr,
    },
    CmpMem32Imm {
        addr: MemAddr,
        imm: u32,
    },
    IncDecR32 {
        dst: RegSlot,
        dec: bool,
        flags: bool,
    },
    IncDecMem32 {
        addr: MemAddr,
        dec: bool,
        flags: bool,
    },
    TestR32R32 {
        lhs: RegSlot,
        rhs: RegSlot,
    },
    TestR32Imm {
        lhs: RegSlot,
        imm: u32,
    },
    TestMem8Imm {
        addr: MemAddr,
        imm: u8,
    },
    AluR8R8 {
        op: AluOp,
        dst: RegSlot,
        src: RegSlot,
        flags: bool,
    },
    AluR8Imm {
        op: AluOp,
        dst: RegSlot,
        imm: u8,
        flags: bool,
    },
    LogicR8Imm {
        op: LogicOp,
        dst: RegSlot,
        imm: u8,
        flags: bool,
    },
    LogicR8R8 {
        op: LogicOp,
        dst: RegSlot,
        src: RegSlot,
        flags: bool,
    },
    NotR32 {
        dst: RegSlot,
    },
    Cdq,
    ImulR32R32 {
        dst: RegSlot,
        src: RegSlot,
        flags: bool,
    },
    Mul32R32 {
        src: RegSlot,
        flags: bool,
    },
    Mul32Mem32 {
        addr: MemAddr,
        flags: bool,
    },
    IdivR32 {
        divisor: RegSlot,
    },
    AdcSbbR32R32 {
        sub: bool,
        dst: RegSlot,
        src: RegSlot,
        flags: bool,
    },
    AdcSbbR32Imm {
        sub: bool,
        dst: RegSlot,
        imm: u32,
        flags: bool,
    },
    ShiftR32Imm {
        op: HotShiftOp,
        dst: RegSlot,
        count: u8,
        flags: bool,
    },
    ShiftR32Cl {
        op: HotShiftOp,
        dst: RegSlot,
        flags: bool,
    },
    // Generic / rare instructions stored in block's `cold` table.
    Cold(u16),
}

const _: () = assert!(std::mem::size_of::<MicroOp>() <= 16);

#[derive(Clone, Debug)]
pub(super) enum ColdOp {
    Mov {
        dst: Operand,
        src: Operand,
        mask32: bool,
    },
    Movsx {
        dst: Operand,
        src: Operand,
        src_width: IntWidth,
    },
    Lea {
        dst: Operand,
        addr: MemAddr,
    },
    Xchg {
        a: Operand,
        b: Operand,
    },
    Push {
        src: Operand,
        width: IntWidth,
    },
    Pop {
        dst: Operand,
        width: IntWidth,
    },
    Pushfd,
    Popfd,
    Pushad,
    Popad,
    Clc,
    Stc,
    Cmc,
    Cld,
    Std,
    Alu {
        op: AluOp,
        dst: Operand,
        src: Operand,
        width: IntWidth,
        flags: bool,
    },
    IncDec {
        dst: Operand,
        width: IntWidth,
        dec: bool,
        flags: bool,
    },
    Neg {
        dst: Operand,
        width: IntWidth,
        flags: bool,
    },
    Not {
        dst: Operand,
    },
    Logic {
        op: LogicOp,
        dst: Operand,
        src: Operand,
        width: IntWidth,
        flags: bool,
    },
    Shift {
        op: ShiftOp,
        dst: Operand,
        count: Operand,
        width: IntWidth,
    },
    Bswap {
        dst: Operand,
    },
    Cwde,
    Cwd,
    Cbw,
    Cpuid,
    Setcc {
        cond: Cond,
        dst: Operand,
    },
    Bsr {
        dst: Operand,
        src: Operand,
        width: IntWidth,
    },
    Mul {
        signed: bool,
        dst: Option<Operand>,
        lhs: Option<Operand>,
        rhs: Operand,
        width: IntWidth,
    },
    Div {
        signed: bool,
        divisor: Operand,
        width: IntWidth,
    },
    Leave,
    String {
        op: StringOp,
        width: IntWidth,
        repeated: bool,
    },
    Trap(Box<str>),
}

/// Control-flow terminator at the end of a basic block, with inline BlockId chaining.
#[derive(Clone, Debug)]
pub(super) enum Terminator {
    /// Block stopped without a control-flow instruction (64-op cap or deferred decode failure).
    Fallthrough {
        next_ip: u32,
        target: Option<BlockId>,
    },
    JumpDirect {
        target_ip: u32,
        target: Option<BlockId>,
    },
    JumpIndirect {
        src: Operand,
    },
    Branch {
        cond: Cond,
        taken_ip: u32,
        fallthrough_ip: u32,
        taken: Option<BlockId>,
        fallthrough: Option<BlockId>,
    },
    Loop {
        kind: LoopKind,
        taken_ip: u32,
        fallthrough_ip: u32,
        taken: Option<BlockId>,
        fallthrough: Option<BlockId>,
    },
    CallDirect {
        target_ip: u32,
        return_ip: u32,
        target: Option<BlockId>,
    },
    CallIndirect {
        src: Operand,
        return_ip: u32,
    },
    Ret {
        pop_bytes: u32,
    },
    /// Terminator itself had an unsupported form; traps when reached.
    Trap {
        ip: u32,
        message: Box<str>,
    },
}

pub(super) struct CompiledBlock {
    pub ops: Box<[MicroOp]>,
    pub cold: Box<[ColdOp]>,
    /// Guest IP of each instruction in `ops`, plus terminator IP if `has_terminator_step`.
    pub ips: Box<[u32]>,
    /// Next IP after each instruction in `ops` (used only on mid-block SMC exit).
    pub next_ips: Box<[u32]>,
    /// Total guest instructions in this block (including terminator if it is an x86 instruction).
    pub step_count: u32,
    pub has_terminator_step: bool,
    /// True if any op in `ops` may write to VM memory (and thus could trigger mid-block SMC).
    pub has_mem_write: bool,
    pub terminator: Terminator,
}
