//! Decode x86 basic blocks into compact Micro-IR with dead-flag elimination.
use super::ir::{
    AddSubOp, AluOp, ColdOp, CompiledBlock, Cond, HotBinOp, HotShiftOp, IntWidth, LogicOp,
    LoopKind, MemAddr, MicroOp, MmxSlot, Operand, RegSlot, RegView, ShiftOp, SimdOp, StringOp,
    Terminator, XmmAluOp, XmmOp, XmmShiftImmOp, XmmSlot,
};
use super::memory::Width;
use iced_x86::{Code, FlowControl, Instruction, Mnemonic, OpKind, Register};

const F_CF: u8 = 1 << 0;
const F_PF: u8 = 1 << 1;
const F_AF: u8 = 1 << 2;
const F_ZF: u8 = 1 << 3;
const F_SF: u8 = 1 << 4;
const F_OF: u8 = 1 << 5;
const F_ALL: u8 = F_CF | F_PF | F_AF | F_ZF | F_SF | F_OF;
const F_INC_DEC: u8 = F_PF | F_AF | F_ZF | F_SF | F_OF;

pub(super) fn register_view(register: Register) -> Option<RegView> {
    use Register::*;
    let (slot, width, shift) = match register {
        EAX => (RegSlot::EAX, IntWidth::Dword, 0),
        ECX => (RegSlot::ECX, IntWidth::Dword, 0),
        EDX => (RegSlot::EDX, IntWidth::Dword, 0),
        EBX => (RegSlot::EBX, IntWidth::Dword, 0),
        ESP => (RegSlot::ESP, IntWidth::Dword, 0),
        EBP => (RegSlot::EBP, IntWidth::Dword, 0),
        ESI => (RegSlot::ESI, IntWidth::Dword, 0),
        EDI => (RegSlot::EDI, IntWidth::Dword, 0),
        AX => (RegSlot::EAX, IntWidth::Word, 0),
        CX => (RegSlot::ECX, IntWidth::Word, 0),
        DX => (RegSlot::EDX, IntWidth::Word, 0),
        BX => (RegSlot::EBX, IntWidth::Word, 0),
        SP => (RegSlot::ESP, IntWidth::Word, 0),
        BP => (RegSlot::EBP, IntWidth::Word, 0),
        SI => (RegSlot::ESI, IntWidth::Word, 0),
        DI => (RegSlot::EDI, IntWidth::Word, 0),
        AL => (RegSlot::EAX, IntWidth::Byte, 0),
        CL => (RegSlot::ECX, IntWidth::Byte, 0),
        DL => (RegSlot::EDX, IntWidth::Byte, 0),
        BL => (RegSlot::EBX, IntWidth::Byte, 0),
        AH => (RegSlot::EAX, IntWidth::Byte, 8),
        CH => (RegSlot::ECX, IntWidth::Byte, 8),
        DH => (RegSlot::EDX, IntWidth::Byte, 8),
        BH => (RegSlot::EBX, IntWidth::Byte, 8),
        _ => return Option::None,
    };
    Some(RegView { slot, width, shift })
}

fn decode_mem_addr(i: &Instruction) -> Option<MemAddr> {
    let reg32 = |r: Register| -> Option<Option<RegSlot>> {
        if r == Register::None {
            Some(None)
        } else {
            register_view(r)
                .filter(|v| v.width == IntWidth::Dword)
                .map(|v| Some(v.slot))
        }
    };
    matches!(
        i.memory_segment(),
        Register::DS | Register::ES | Register::SS | Register::CS
    )
    .then_some(())?;
    MemAddr::new(
        reg32(i.memory_base())?,
        reg32(i.memory_index())?,
        i.memory_index_scale(),
        i.memory_displacement32(),
    )
}

fn decode_operand(i: &Instruction, op: u32) -> Result<Operand, String> {
    match i.op_kind(op) {
        OpKind::Register => {
            let register = i.op_register(op);
            if (Register::MM0..=Register::MM7).contains(&register) {
                let slot = MmxSlot::new((register as usize - Register::MM0 as usize) as u8)
                    .ok_or_else(|| format!("unsupported native x86 register {register:?}"))?;
                Ok(Operand::Mmx(slot))
            } else {
                register_view(register)
                    .map(Operand::Reg)
                    .ok_or_else(|| format!("unsupported native x86 register {register:?}"))
            }
        }
        OpKind::Memory => {
            let width = Width::from_bytes(i.memory_size().size()).ok_or_else(|| {
                format!("unsupported native x86 operand kind {:?}", i.op_kind(op))
            })?;
            let addr = decode_mem_addr(i)
                .ok_or_else(|| "unsupported native x86 memory address".to_string())?;
            Ok(Operand::Mem(addr, width))
        }
        OpKind::Immediate8 => Ok(Operand::Imm(i.immediate(op), Width::Byte)),
        OpKind::Immediate16 | OpKind::Immediate8to16 => {
            Ok(Operand::Imm(i.immediate(op), Width::Word))
        }
        OpKind::Immediate32 | OpKind::Immediate8to32 => {
            Ok(Operand::Imm(i.immediate(op), Width::Dword))
        }
        OpKind::Immediate64 | OpKind::Immediate8to64 | OpKind::Immediate32to64 => {
            Ok(Operand::Imm(i.immediate(op), Width::Qword))
        }
        OpKind::NearBranch16 | OpKind::NearBranch32 => {
            Ok(Operand::Imm(i.near_branch_target(), Width::Dword))
        }
        kind => Err(format!("unsupported native x86 operand kind {kind:?}")),
    }
}

fn decode_dest(i: &Instruction, op: u32) -> Result<Operand, String> {
    let operand = decode_operand(i, op)?;
    if matches!(operand, Operand::Imm(_, _)) {
        Err(format!(
            "unsupported native x86 destination {:?}",
            i.op_kind(op)
        ))
    } else {
        Ok(operand)
    }
}

fn reg32_of(operand: Operand) -> Option<RegSlot> {
    match operand {
        Operand::Reg(view) if view.width == IntWidth::Dword => Some(view.slot),
        _ => None,
    }
}

fn decode_cond(m: Mnemonic) -> Option<Cond> {
    use Mnemonic::*;
    Some(match m {
        Je => Cond::E,
        Jne => Cond::Ne,
        Ja => Cond::A,
        Jae => Cond::Ae,
        Jb => Cond::B,
        Jbe => Cond::Be,
        Jg => Cond::G,
        Jge => Cond::Ge,
        Jl => Cond::L,
        Jle => Cond::Le,
        Jo => Cond::O,
        Jno => Cond::No,
        Js => Cond::S,
        Jns => Cond::Ns,
        Jp => Cond::P,
        Jnp => Cond::Np,
        Jecxz => Cond::Ecxz,
        Jcxz => Cond::Cxz,
        _ => return Option::None,
    })
}

fn decode_setcc(m: Mnemonic) -> Option<Cond> {
    use Mnemonic::*;
    Some(match m {
        Sete => Cond::E,
        Setne => Cond::Ne,
        Seta => Cond::A,
        Setae => Cond::Ae,
        Setb => Cond::B,
        Setbe => Cond::Be,
        Setg => Cond::G,
        Setge => Cond::Ge,
        Setl => Cond::L,
        Setle => Cond::Le,
        Seto => Cond::O,
        Setno => Cond::No,
        Sets => Cond::S,
        Setns => Cond::Ns,
        Setp => Cond::P,
        Setnp => Cond::Np,
        _ => return Option::None,
    })
}

fn xmm_slot(register: Register) -> Option<XmmSlot> {
    if (Register::XMM0..=Register::XMM7).contains(&register) {
        XmmSlot::new((register as usize - Register::XMM0 as usize) as u8)
    } else {
        None
    }
}

fn is_xmm_instruction(i: &Instruction) -> bool {
    (0..i.op_count())
        .any(|op| i.op_kind(op) == OpKind::Register && xmm_slot(i.op_register(op)).is_some())
}

enum DecodedXmmOperand {
    Xmm(XmmSlot),
    Mem128(MemAddr),
    Mem64(MemAddr),
    Mem32(MemAddr),
    Reg32(RegSlot),
    Imm(u8),
}

fn decode_xmm_operand(i: &Instruction, op: u32) -> Result<DecodedXmmOperand, String> {
    match i.op_kind(op) {
        OpKind::Register => {
            let register = i.op_register(op);
            if let Some(slot) = xmm_slot(register) {
                Ok(DecodedXmmOperand::Xmm(slot))
            } else if let Some(view) = register_view(register)
                && view.width == IntWidth::Dword
            {
                Ok(DecodedXmmOperand::Reg32(view.slot))
            } else {
                Err(format!("unsupported native x86 XMM register {register:?}"))
            }
        }
        OpKind::Memory => {
            let addr = decode_mem_addr(i)
                .ok_or_else(|| "unsupported native x86 memory address".to_string())?;
            match i.memory_size().size() {
                16 => Ok(DecodedXmmOperand::Mem128(addr)),
                8 => Ok(DecodedXmmOperand::Mem64(addr)),
                4 => Ok(DecodedXmmOperand::Mem32(addr)),
                size => Err(format!("unsupported native x86 XMM memory size {size}")),
            }
        }
        OpKind::Immediate8 => Ok(DecodedXmmOperand::Imm(i.immediate8())),
        kind => Err(format!("unsupported native x86 XMM operand kind {kind:?}")),
    }
}

fn decode_xmm_alu(m: Mnemonic) -> Option<XmmAluOp> {
    use Mnemonic::*;
    Some(match m {
        Addps => XmmAluOp::Addps,
        Subps => XmmAluOp::Subps,
        Mulps => XmmAluOp::Mulps,
        Divps => XmmAluOp::Divps,
        Rcpps => XmmAluOp::Rcpps,
        Cvtdq2ps => XmmAluOp::Cvtdq2ps,
        Cvtps2dq => XmmAluOp::Cvtps2dq,
        Cvttps2dq => XmmAluOp::Cvttps2dq,
        Pxor => XmmAluOp::Pxor,
        Por => XmmAluOp::Por,
        Pand => XmmAluOp::Pand,
        Pandn => XmmAluOp::Pandn,
        Paddb => XmmAluOp::Paddb,
        Paddw => XmmAluOp::Paddw,
        Paddd => XmmAluOp::Paddd,
        Psubb => XmmAluOp::Psubb,
        Psubw => XmmAluOp::Psubw,
        Psubd => XmmAluOp::Psubd,
        Pmullw => XmmAluOp::Pmullw,
        Pmulhw => XmmAluOp::Pmulhw,
        Pmulhuw => XmmAluOp::Pmulhuw,
        Pmaddwd => XmmAluOp::Pmaddwd,
        Pcmpeqb => XmmAluOp::Pcmpeqb,
        Pcmpgtw => XmmAluOp::Pcmpgtw,
        Punpcklbw => XmmAluOp::Punpcklbw,
        Punpcklwd => XmmAluOp::Punpcklwd,
        Punpckldq => XmmAluOp::Punpckldq,
        Punpckhbw => XmmAluOp::Punpckhbw,
        Punpckhwd => XmmAluOp::Punpckhwd,
        Punpckhdq => XmmAluOp::Punpckhdq,
        Packuswb => XmmAluOp::Packuswb,
        Packsswb => XmmAluOp::Packsswb,
        Packssdw => XmmAluOp::Packssdw,
        Psrlw => XmmAluOp::Psrlw,
        Psrld => XmmAluOp::Psrld,
        Psrlq => XmmAluOp::Psrlq,
        Psllw => XmmAluOp::Psllw,
        Pslld => XmmAluOp::Pslld,
        Psllq => XmmAluOp::Psllq,
        Psraw => XmmAluOp::Psraw,
        Psrad => XmmAluOp::Psrad,
        _ => return Option::None,
    })
}

fn decode_xmm_shift_imm(m: Mnemonic) -> Option<XmmShiftImmOp> {
    use Mnemonic::*;
    Some(match m {
        Psrlw => XmmShiftImmOp::Psrlw,
        Psrld => XmmShiftImmOp::Psrld,
        Psrlq => XmmShiftImmOp::Psrlq,
        Psllw => XmmShiftImmOp::Psllw,
        Pslld => XmmShiftImmOp::Pslld,
        Psllq => XmmShiftImmOp::Psllq,
        Psraw => XmmShiftImmOp::Psraw,
        Psrad => XmmShiftImmOp::Psrad,
        Pslldq => XmmShiftImmOp::Pslldq,
        Psrldq => XmmShiftImmOp::Psrldq,
        _ => return Option::None,
    })
}

fn lower_xmm(i: &Instruction) -> Result<(XmmOp, bool), String> {
    use DecodedXmmOperand as Op;
    use Mnemonic::*;
    let m = i.mnemonic();
    let dst = decode_xmm_operand(i, 0)?;
    let src = decode_xmm_operand(i, 1)?;
    match m {
        Movaps | Movups | Movdqa | Movdqu => match (dst, src) {
            (Op::Xmm(dst), Op::Xmm(src)) => Ok((XmmOp::Mov128RegReg { dst, src }, false)),
            (Op::Xmm(dst), Op::Mem128(addr)) => Ok((XmmOp::Mov128RegMem { dst, addr }, false)),
            (Op::Mem128(addr), Op::Xmm(src)) => Ok((XmmOp::Mov128MemReg { addr, src }, true)),
            _ => Err(format!("unsupported native x86 {m:?} operand combination")),
        },
        Movd => match (dst, src) {
            (Op::Xmm(dst), Op::Reg32(src)) => Ok((XmmOp::MovdXmmR32 { dst, src }, false)),
            (Op::Xmm(dst), Op::Mem32(addr)) => Ok((XmmOp::MovdXmmMem32 { dst, addr }, false)),
            (Op::Reg32(dst), Op::Xmm(src)) => Ok((XmmOp::MovdR32Xmm { dst, src }, false)),
            (Op::Mem32(addr), Op::Xmm(src)) => Ok((XmmOp::MovdMem32Xmm { addr, src }, true)),
            _ => Err("unsupported native x86 MOVD operand combination".to_string()),
        },
        Movq => match (dst, src) {
            (Op::Xmm(dst), Op::Xmm(src)) => Ok((XmmOp::MovqXmmXmm { dst, src }, false)),
            (Op::Xmm(dst), Op::Mem64(addr)) => Ok((XmmOp::MovqXmmMem64 { dst, addr }, false)),
            (Op::Mem64(addr), Op::Xmm(src)) => Ok((XmmOp::MovqMem64Xmm { addr, src }, true)),
            _ => Err("unsupported native x86 MOVQ operand combination".to_string()),
        },
        _ => {
            let Op::Xmm(dst) = dst else {
                return Err("unsupported native x86 XMM destination".to_string());
            };
            match src {
                Op::Imm(imm) => {
                    let op = decode_xmm_shift_imm(m)
                        .ok_or_else(|| format!("unsupported native x86 XMM instruction {m:?}"))?;
                    Ok((XmmOp::ShiftImm { op, dst, imm }, false))
                }
                Op::Xmm(src) => {
                    let op = decode_xmm_alu(m)
                        .ok_or_else(|| format!("unsupported native x86 XMM instruction {m:?}"))?;
                    Ok((XmmOp::AluReg { op, dst, src }, false))
                }
                Op::Mem128(addr) => {
                    let op = decode_xmm_alu(m)
                        .ok_or_else(|| format!("unsupported native x86 XMM instruction {m:?}"))?;
                    Ok((XmmOp::AluMem { op, dst, addr }, false))
                }
                _ => Err(format!("unsupported native x86 XMM operand for {m:?}")),
            }
        }
    }
}

fn decode_simd(m: Mnemonic) -> Option<SimdOp> {
    use Mnemonic::*;
    Some(match m {
        Pxor => SimdOp::Pxor,
        Por => SimdOp::Por,
        Pand => SimdOp::Pand,
        Pandn => SimdOp::Pandn,
        Paddb => SimdOp::Paddb,
        Paddw => SimdOp::Paddw,
        Paddd => SimdOp::Paddd,
        Psubb => SimdOp::Psubb,
        Psubw => SimdOp::Psubw,
        Psubd => SimdOp::Psubd,
        Pmullw => SimdOp::Pmullw,
        Pmulhw => SimdOp::Pmulhw,
        Pmulhuw => SimdOp::Pmulhuw,
        Pmaddwd => SimdOp::Pmaddwd,
        Pcmpeqb => SimdOp::Pcmpeqb,
        Pcmpgtw => SimdOp::Pcmpgtw,
        Punpcklbw => SimdOp::Punpcklbw,
        Punpcklwd => SimdOp::Punpcklwd,
        Punpckldq => SimdOp::Punpckldq,
        Punpckhbw => SimdOp::Punpckhbw,
        Punpckhwd => SimdOp::Punpckhwd,
        Punpckhdq => SimdOp::Punpckhdq,
        Packuswb => SimdOp::Packuswb,
        Packsswb => SimdOp::Packsswb,
        Packssdw => SimdOp::Packssdw,
        Psrlw => SimdOp::Psrlw,
        Psrld => SimdOp::Psrld,
        Psrlq => SimdOp::Psrlq,
        Psllw => SimdOp::Psllw,
        Pslld => SimdOp::Pslld,
        Psllq => SimdOp::Psllq,
        Psraw => SimdOp::Psraw,
        Psrad => SimdOp::Psrad,
        _ => return Option::None,
    })
}

struct LoweredStep {
    op: MicroOp,
    reads_flags: u8,
    writes_flags: u8,
    may_write_mem: bool,
}

fn push_cold(cold: &mut Vec<ColdOp>, op: ColdOp) -> MicroOp {
    let index = cold.len() as u16;
    cold.push(op);
    MicroOp::Cold(index)
}

fn trap_step(cold: &mut Vec<ColdOp>, msg: String) -> LoweredStep {
    LoweredStep {
        op: push_cold(cold, ColdOp::Trap(msg.into_boxed_str())),
        reads_flags: F_ALL,
        writes_flags: 0,
        may_write_mem: true,
    }
}

fn lower_step(i: &Instruction, cold: &mut Vec<ColdOp>) -> LoweredStep {
    use Mnemonic::*;
    let m = i.mnemonic();
    if is_xmm_instruction(i) {
        return match lower_xmm(i) {
            Ok((op, may_write_mem)) => LoweredStep {
                op: MicroOp::Xmm(op),
                reads_flags: 0,
                writes_flags: 0,
                may_write_mem,
            },
            Err(msg) => trap_step(cold, msg),
        };
    }
    let res: Result<LoweredStep, String> = (|| match m {
        Nop | Emms => Ok(LoweredStep {
            op: MicroOp::Nop,
            reads_flags: 0,
            writes_flags: 0,
            may_write_mem: false,
        }),
        Mov | Movnti | Movzx | Movd | Movq => {
            let m = if m == Movnti { Mov } else { m };
            let dst = decode_dest(i, 0)?;
            let src = decode_operand(i, 1)?;
            let may_write_mem = dst.is_mem();
            let op = match (m, dst, src) {
                (Mov, Operand::Reg(d), Operand::Reg(s))
                    if d.width == IntWidth::Dword && s.width == IntWidth::Dword =>
                {
                    MicroOp::MovR32R32 {
                        dst: d.slot,
                        src: s.slot,
                    }
                }
                (Mov, Operand::Reg(d), Operand::Imm(v, _)) if d.width == IntWidth::Dword => {
                    MicroOp::MovR32Imm {
                        dst: d.slot,
                        imm: v as u32,
                    }
                }
                (Mov, Operand::Reg(d), Operand::Mem(addr, Width::Dword))
                    if d.width == IntWidth::Dword =>
                {
                    MicroOp::MovR32Mem32 { dst: d.slot, addr }
                }
                (Mov, Operand::Mem(addr, Width::Dword), Operand::Reg(s))
                    if s.width == IntWidth::Dword =>
                {
                    MicroOp::MovMem32R32 { addr, src: s.slot }
                }
                (Mov, Operand::Mem(addr, Width::Dword), Operand::Imm(v, _)) => {
                    MicroOp::MovMem32Imm {
                        addr,
                        imm: v as u32,
                    }
                }
                (Mov, Operand::Reg(d), Operand::Mem(addr, Width::Byte))
                    if d.width == IntWidth::Byte && d.shift == 0 =>
                {
                    MicroOp::MovR8Mem8 { dst: d.slot, addr }
                }
                (Mov, Operand::Mem(addr, Width::Byte), Operand::Reg(s))
                    if s.width == IntWidth::Byte && s.shift == 0 =>
                {
                    MicroOp::MovMem8R8 { addr, src: s.slot }
                }
                (Mov, Operand::Reg(d), Operand::Imm(v, _))
                    if d.width == IntWidth::Byte && d.shift == 0 =>
                {
                    MicroOp::MovR8Imm {
                        dst: d.slot,
                        imm: v as u8,
                    }
                }
                (Mov, Operand::Reg(d), Operand::Reg(s))
                    if d.width == IntWidth::Byte
                        && d.shift == 0
                        && s.width == IntWidth::Byte
                        && s.shift == 0 =>
                {
                    MicroOp::MovR8R8 {
                        dst: d.slot,
                        src: s.slot,
                    }
                }
                (Movzx, Operand::Reg(d), Operand::Mem(addr, Width::Byte))
                    if d.width == IntWidth::Dword =>
                {
                    MicroOp::MovzxR32Mem8 { dst: d.slot, addr }
                }
                (Movzx, Operand::Reg(d), Operand::Mem(addr, Width::Word))
                    if d.width == IntWidth::Dword =>
                {
                    MicroOp::MovzxR32Mem16 { dst: d.slot, addr }
                }
                (Movd, Operand::Mmx(d), Operand::Reg(s)) if s.width == IntWidth::Dword => {
                    MicroOp::MovdMmR32 {
                        dst: d,
                        src: s.slot,
                    }
                }
                (Movd, Operand::Reg(d), Operand::Mmx(s)) if d.width == IntWidth::Dword => {
                    MicroOp::MovdR32Mm {
                        dst: d.slot,
                        src: s,
                    }
                }
                (Movd, Operand::Mmx(d), Operand::Mem(addr, Width::Dword)) => {
                    MicroOp::MovdMmMem32 { dst: d, addr }
                }
                (Movd, Operand::Mem(addr, Width::Dword), Operand::Mmx(s)) => {
                    MicroOp::MovdMem32Mm { addr, src: s }
                }
                (Movq, Operand::Mmx(d), Operand::Mmx(s)) => MicroOp::MovqMmMm { dst: d, src: s },
                (Movq, Operand::Mmx(d), Operand::Mem(addr, Width::Qword)) => {
                    MicroOp::MovqMmMem64 { dst: d, addr }
                }
                (Movq, Operand::Mem(addr, Width::Qword), Operand::Mmx(s)) => {
                    MicroOp::MovqMem64Mm { addr, src: s }
                }
                _ => push_cold(
                    cold,
                    ColdOp::Mov {
                        dst,
                        src,
                        mask32: m == Movd,
                    },
                ),
            };
            Ok(LoweredStep {
                op,
                reads_flags: 0,
                writes_flags: 0,
                may_write_mem,
            })
        }
        Movsx => {
            let dst = decode_dest(i, 0)?;
            let src = decode_operand(i, 1)?;
            let src_width = IntWidth::from_width(src.width())
                .ok_or_else(|| "unsupported native x86 MOVSX width".to_string())?;
            let may_write_mem = dst.is_mem();
            Ok(LoweredStep {
                op: push_cold(
                    cold,
                    ColdOp::Movsx {
                        dst,
                        src,
                        src_width,
                    },
                ),
                reads_flags: 0,
                writes_flags: 0,
                may_write_mem,
            })
        }
        Lea => {
            let dst = decode_dest(i, 0)?;
            let addr = decode_mem_addr(i)
                .ok_or_else(|| "unsupported native x86 memory address".to_string())?;
            let may_write_mem = dst.is_mem();
            let op = match reg32_of(dst) {
                Some(slot) => MicroOp::Lea32 { dst: slot, addr },
                None => push_cold(cold, ColdOp::Lea { dst, addr }),
            };
            Ok(LoweredStep {
                op,
                reads_flags: 0,
                writes_flags: 0,
                may_write_mem,
            })
        }
        Xchg => {
            let a = decode_dest(i, 0)?;
            let b = decode_dest(i, 1)?;
            let may_write_mem = a.is_mem() || b.is_mem();
            Ok(LoweredStep {
                op: push_cold(cold, ColdOp::Xchg { a, b }),
                reads_flags: 0,
                writes_flags: 0,
                may_write_mem,
            })
        }
        Push => {
            let src = decode_operand(i, 0)?;
            let width = if src.width() == Width::Word {
                IntWidth::Word
            } else {
                IntWidth::Dword
            };
            let op = match (reg32_of(src), width) {
                (Some(slot), IntWidth::Dword) if slot != RegSlot::ESP => MicroOp::PushR32(slot),
                _ => push_cold(cold, ColdOp::Push { src, width }),
            };
            Ok(LoweredStep {
                op,
                reads_flags: 0,
                writes_flags: 0,
                may_write_mem: true,
            })
        }
        Pop => {
            let dst = decode_dest(i, 0)?;
            let width = IntWidth::from_width(dst.width())
                .ok_or_else(|| "unsupported native x86 POP width".to_string())?;
            let op = match (reg32_of(dst), width) {
                (Some(slot), IntWidth::Dword) => MicroOp::PopR32(slot),
                _ => push_cold(cold, ColdOp::Pop { dst, width }),
            };
            Ok(LoweredStep {
                op,
                reads_flags: 0,
                writes_flags: 0,
                may_write_mem: dst.is_mem(),
            })
        }
        Pushfd => Ok(LoweredStep {
            op: push_cold(cold, ColdOp::Pushfd),
            reads_flags: F_ALL,
            writes_flags: 0,
            may_write_mem: true,
        }),
        Popfd => Ok(LoweredStep {
            op: push_cold(cold, ColdOp::Popfd),
            reads_flags: 0,
            writes_flags: F_ALL,
            may_write_mem: false,
        }),
        Pushad => Ok(LoweredStep {
            op: push_cold(cold, ColdOp::Pushad),
            reads_flags: 0,
            writes_flags: 0,
            may_write_mem: true,
        }),
        Popad => Ok(LoweredStep {
            op: push_cold(cold, ColdOp::Popad),
            reads_flags: 0,
            writes_flags: 0,
            may_write_mem: false,
        }),
        Clc => Ok(LoweredStep {
            op: push_cold(cold, ColdOp::Clc),
            reads_flags: 0,
            writes_flags: F_CF,
            may_write_mem: false,
        }),
        Stc => Ok(LoweredStep {
            op: push_cold(cold, ColdOp::Stc),
            reads_flags: 0,
            writes_flags: F_CF,
            may_write_mem: false,
        }),
        Cmc => Ok(LoweredStep {
            op: push_cold(cold, ColdOp::Cmc),
            reads_flags: F_CF,
            writes_flags: F_CF,
            may_write_mem: false,
        }),
        Cld => Ok(LoweredStep {
            op: push_cold(cold, ColdOp::Cld),
            reads_flags: 0,
            writes_flags: 0,
            may_write_mem: false,
        }),
        Std => Ok(LoweredStep {
            op: push_cold(cold, ColdOp::Std),
            reads_flags: 0,
            writes_flags: 0,
            may_write_mem: false,
        }),
        Add | Adc | Sub | Sbb | Cmp => {
            let dst = if m == Cmp {
                decode_operand(i, 0)?
            } else {
                decode_dest(i, 0)?
            };
            let src = decode_operand(i, 1)?;
            let width = IntWidth::from_width(dst.width())
                .ok_or_else(|| "native x86 integer arithmetic width exceeds 32 bits".to_string())?;
            let alu_op = match m {
                Add => AluOp::Add,
                Adc => AluOp::Adc,
                Sub => AluOp::Sub,
                Sbb => AluOp::Sbb,
                Cmp => AluOp::Cmp,
                _ => unreachable!(),
            };
            let reads_flags = if matches!(m, Adc | Sbb) { F_CF } else { 0 };
            let may_write_mem = m != Cmp && dst.is_mem();
            let op = match (alu_op, dst, src) {
                (AluOp::Add, Operand::Reg(d), Operand::Reg(s))
                    if d.width == IntWidth::Dword && s.width == IntWidth::Dword =>
                {
                    MicroOp::BinR32R32 {
                        op: HotBinOp::Add,
                        dst: d.slot,
                        src: s.slot,
                        flags: true,
                    }
                }
                (AluOp::Add, Operand::Reg(d), Operand::Imm(v, _)) if d.width == IntWidth::Dword => {
                    MicroOp::BinR32Imm {
                        op: HotBinOp::Add,
                        dst: d.slot,
                        imm: v as u32,
                        flags: true,
                    }
                }
                (AluOp::Add, Operand::Reg(d), Operand::Mem(addr, Width::Dword))
                    if d.width == IntWidth::Dword =>
                {
                    MicroOp::AddSubR32Mem32 {
                        op: AddSubOp::Add,
                        dst: d.slot,
                        addr,
                        flags: true,
                    }
                }
                (AluOp::Add, Operand::Mem(addr, Width::Dword), Operand::Reg(s))
                    if s.width == IntWidth::Dword =>
                {
                    MicroOp::AddSubMem32R32 {
                        op: AddSubOp::Add,
                        addr,
                        src: s.slot,
                        flags: true,
                    }
                }
                (AluOp::Sub, Operand::Reg(d), Operand::Reg(s))
                    if d.width == IntWidth::Dword && s.width == IntWidth::Dword =>
                {
                    MicroOp::BinR32R32 {
                        op: HotBinOp::Sub,
                        dst: d.slot,
                        src: s.slot,
                        flags: true,
                    }
                }
                (AluOp::Sub, Operand::Reg(d), Operand::Imm(v, _)) if d.width == IntWidth::Dword => {
                    MicroOp::BinR32Imm {
                        op: HotBinOp::Sub,
                        dst: d.slot,
                        imm: v as u32,
                        flags: true,
                    }
                }
                (AluOp::Sub, Operand::Reg(d), Operand::Mem(addr, Width::Dword))
                    if d.width == IntWidth::Dword =>
                {
                    MicroOp::AddSubR32Mem32 {
                        op: AddSubOp::Sub,
                        dst: d.slot,
                        addr,
                        flags: true,
                    }
                }
                (AluOp::Sub, Operand::Mem(addr, Width::Dword), Operand::Reg(s))
                    if s.width == IntWidth::Dword =>
                {
                    MicroOp::AddSubMem32R32 {
                        op: AddSubOp::Sub,
                        addr,
                        src: s.slot,
                        flags: true,
                    }
                }
                (AluOp::Cmp, Operand::Reg(d), Operand::Reg(s))
                    if d.width == IntWidth::Dword && s.width == IntWidth::Dword =>
                {
                    MicroOp::CmpR32R32 {
                        lhs: d.slot,
                        rhs: s.slot,
                    }
                }
                (AluOp::Cmp, Operand::Reg(d), Operand::Imm(v, _)) if d.width == IntWidth::Dword => {
                    MicroOp::CmpR32Imm {
                        lhs: d.slot,
                        imm: v as u32,
                    }
                }
                (AluOp::Cmp, Operand::Reg(d), Operand::Mem(addr, Width::Dword))
                    if d.width == IntWidth::Dword =>
                {
                    MicroOp::CmpR32Mem32 { lhs: d.slot, addr }
                }
                (AluOp::Cmp, Operand::Mem(addr, Width::Dword), Operand::Imm(v, _)) => {
                    MicroOp::CmpMem32Imm {
                        addr,
                        imm: v as u32,
                    }
                }
                (AluOp::Adc | AluOp::Sbb, Operand::Reg(d), Operand::Reg(s))
                    if d.width == IntWidth::Dword && s.width == IntWidth::Dword =>
                {
                    MicroOp::AdcSbbR32R32 {
                        sub: alu_op == AluOp::Sbb,
                        dst: d.slot,
                        src: s.slot,
                        flags: true,
                    }
                }
                (AluOp::Adc | AluOp::Sbb, Operand::Reg(d), Operand::Imm(v, _))
                    if d.width == IntWidth::Dword =>
                {
                    MicroOp::AdcSbbR32Imm {
                        sub: alu_op == AluOp::Sbb,
                        dst: d.slot,
                        imm: v as u32,
                        flags: true,
                    }
                }
                (op, Operand::Reg(d), Operand::Reg(s))
                    if d.width == IntWidth::Byte
                        && d.shift == 0
                        && s.width == IntWidth::Byte
                        && s.shift == 0 =>
                {
                    MicroOp::AluR8R8 {
                        op,
                        dst: d.slot,
                        src: s.slot,
                        flags: true,
                    }
                }
                (op, Operand::Reg(d), Operand::Imm(v, _))
                    if d.width == IntWidth::Byte && d.shift == 0 =>
                {
                    MicroOp::AluR8Imm {
                        op,
                        dst: d.slot,
                        imm: v as u8,
                        flags: true,
                    }
                }
                _ => push_cold(
                    cold,
                    ColdOp::Alu {
                        op: alu_op,
                        dst,
                        src,
                        width,
                        flags: true,
                    },
                ),
            };
            Ok(LoweredStep {
                op,
                reads_flags,
                writes_flags: F_ALL,
                may_write_mem,
            })
        }
        Inc | Dec => {
            let dst = decode_dest(i, 0)?;
            let width = IntWidth::from_width(dst.width())
                .ok_or_else(|| "native x86 integer arithmetic width exceeds 32 bits".to_string())?;
            let dec = m == Dec;
            let may_write_mem = dst.is_mem();
            let op = match dst {
                Operand::Reg(v) if v.width == IntWidth::Dword => MicroOp::IncDecR32 {
                    dst: v.slot,
                    dec,
                    flags: true,
                },
                Operand::Mem(addr, Width::Dword) => MicroOp::IncDecMem32 {
                    addr,
                    dec,
                    flags: true,
                },
                _ => push_cold(
                    cold,
                    ColdOp::IncDec {
                        dst,
                        width,
                        dec,
                        flags: true,
                    },
                ),
            };
            Ok(LoweredStep {
                op,
                reads_flags: 0,
                writes_flags: F_INC_DEC,
                may_write_mem,
            })
        }
        Neg => {
            let dst = decode_dest(i, 0)?;
            let width = IntWidth::from_width(dst.width())
                .ok_or_else(|| "native x86 integer arithmetic width exceeds 32 bits".to_string())?;
            let may_write_mem = dst.is_mem();
            Ok(LoweredStep {
                op: push_cold(
                    cold,
                    ColdOp::Neg {
                        dst,
                        width,
                        flags: true,
                    },
                ),
                reads_flags: 0,
                writes_flags: F_ALL,
                may_write_mem,
            })
        }
        Not => {
            let dst = decode_dest(i, 0)?;
            let may_write_mem = dst.is_mem();
            let op = match dst {
                Operand::Reg(d) if d.width == IntWidth::Dword => MicroOp::NotR32 { dst: d.slot },
                _ => push_cold(cold, ColdOp::Not { dst }),
            };
            Ok(LoweredStep {
                op,
                reads_flags: 0,
                writes_flags: 0,
                may_write_mem,
            })
        }
        And | Or | Xor | Test => {
            let dst = if m == Test {
                decode_operand(i, 0)?
            } else {
                decode_dest(i, 0)?
            };
            let src = decode_operand(i, 1)?;
            let width = IntWidth::from_width(dst.width())
                .ok_or_else(|| "native x86 logic width exceeds 32 bits".to_string())?;
            let logic_op = match m {
                And => LogicOp::And,
                Or => LogicOp::Or,
                Xor => LogicOp::Xor,
                Test => LogicOp::Test,
                _ => unreachable!(),
            };
            let may_write_mem = m != Test && dst.is_mem();
            let op = match (logic_op, dst, src) {
                (LogicOp::And | LogicOp::Or | LogicOp::Xor, Operand::Reg(d), Operand::Reg(s))
                    if d.width == IntWidth::Dword && s.width == IntWidth::Dword =>
                {
                    let op = match logic_op {
                        LogicOp::And => HotBinOp::And,
                        LogicOp::Or => HotBinOp::Or,
                        LogicOp::Xor => HotBinOp::Xor,
                        LogicOp::Test => unreachable!(),
                    };
                    MicroOp::BinR32R32 {
                        op,
                        dst: d.slot,
                        src: s.slot,
                        flags: true,
                    }
                }
                (
                    LogicOp::And | LogicOp::Or | LogicOp::Xor,
                    Operand::Reg(d),
                    Operand::Imm(v, _),
                ) if d.width == IntWidth::Dword => {
                    let op = match logic_op {
                        LogicOp::And => HotBinOp::And,
                        LogicOp::Or => HotBinOp::Or,
                        LogicOp::Xor => HotBinOp::Xor,
                        LogicOp::Test => unreachable!(),
                    };
                    MicroOp::BinR32Imm {
                        op,
                        dst: d.slot,
                        imm: v as u32,
                        flags: true,
                    }
                }
                (LogicOp::Test, Operand::Reg(d), Operand::Reg(s))
                    if d.width == IntWidth::Dword && s.width == IntWidth::Dword =>
                {
                    MicroOp::TestR32R32 {
                        lhs: d.slot,
                        rhs: s.slot,
                    }
                }
                (LogicOp::Test, Operand::Reg(d), Operand::Imm(v, _))
                    if d.width == IntWidth::Dword =>
                {
                    MicroOp::TestR32Imm {
                        lhs: d.slot,
                        imm: v as u32,
                    }
                }
                (LogicOp::Test, Operand::Mem(addr, Width::Byte), Operand::Imm(v, _)) => {
                    MicroOp::TestMem8Imm { addr, imm: v as u8 }
                }
                (op, Operand::Reg(d), Operand::Imm(v, _))
                    if d.width == IntWidth::Byte && d.shift == 0 =>
                {
                    MicroOp::LogicR8Imm {
                        op,
                        dst: d.slot,
                        imm: v as u8,
                        flags: true,
                    }
                }
                (op, Operand::Reg(d), Operand::Reg(s))
                    if d.width == IntWidth::Byte
                        && d.shift == 0
                        && s.width == IntWidth::Byte
                        && s.shift == 0 =>
                {
                    MicroOp::LogicR8R8 {
                        op,
                        dst: d.slot,
                        src: s.slot,
                        flags: true,
                    }
                }
                _ => push_cold(
                    cold,
                    ColdOp::Logic {
                        op: logic_op,
                        dst,
                        src,
                        width,
                        flags: true,
                    },
                ),
            };
            Ok(LoweredStep {
                op,
                reads_flags: 0,
                writes_flags: F_ALL,
                may_write_mem,
            })
        }
        Shl | Shr | Sar | Rol | Ror => {
            let dst = decode_dest(i, 0)?;
            let count = decode_operand(i, 1)?;
            let width = IntWidth::from_width(dst.width())
                .ok_or_else(|| "native x86 shift width exceeds 32 bits".to_string())?;
            let shift_op = match m {
                Shl => ShiftOp::Shl,
                Shr => ShiftOp::Shr,
                Sar => ShiftOp::Sar,
                Rol => ShiftOp::Rol,
                Ror => ShiftOp::Ror,
                _ => unreachable!(),
            };
            let may_write_mem = dst.is_mem();
            match (shift_op, dst, count) {
                (
                    ShiftOp::Shl | ShiftOp::Shr | ShiftOp::Sar,
                    Operand::Reg(d),
                    Operand::Imm(c, _),
                ) if d.width == IntWidth::Dword => {
                    let amount = (c & 31) as u8;
                    if amount == 0 {
                        Ok(LoweredStep {
                            op: MicroOp::Nop,
                            reads_flags: 0,
                            writes_flags: 0,
                            may_write_mem: false,
                        })
                    } else {
                        let writes_flags =
                            F_CF | F_ZF | F_SF | F_PF | if amount == 1 { F_OF } else { 0 };
                        let hot_op = match shift_op {
                            ShiftOp::Shl => HotShiftOp::Shl,
                            ShiftOp::Shr => HotShiftOp::Shr,
                            ShiftOp::Sar => HotShiftOp::Sar,
                            _ => unreachable!(),
                        };
                        let op = MicroOp::ShiftR32Imm {
                            op: hot_op,
                            dst: d.slot,
                            count: amount,
                            flags: true,
                        };
                        Ok(LoweredStep {
                            op,
                            reads_flags: 0,
                            writes_flags,
                            may_write_mem: false,
                        })
                    }
                }
                (ShiftOp::Shl | ShiftOp::Shr | ShiftOp::Sar, Operand::Reg(d), Operand::Reg(c))
                    if d.width == IntWidth::Dword
                        && c.slot == RegSlot::ECX
                        && c.width == IntWidth::Byte
                        && c.shift == 0 =>
                {
                    let hot_op = match shift_op {
                        ShiftOp::Shl => HotShiftOp::Shl,
                        ShiftOp::Shr => HotShiftOp::Shr,
                        ShiftOp::Sar => HotShiftOp::Sar,
                        _ => unreachable!(),
                    };
                    Ok(LoweredStep {
                        op: MicroOp::ShiftR32Cl {
                            op: hot_op,
                            dst: d.slot,
                            flags: true,
                        },
                        reads_flags: F_ALL,
                        writes_flags: F_ALL,
                        may_write_mem: false,
                    })
                }
                _ => Ok(LoweredStep {
                    op: push_cold(
                        cold,
                        ColdOp::Shift {
                            op: shift_op,
                            dst,
                            count,
                            width,
                        },
                    ),
                    reads_flags: 0,
                    writes_flags: 0,
                    may_write_mem,
                }),
            }
        }
        Bswap => {
            let dst = decode_dest(i, 0)?;
            Ok(LoweredStep {
                op: push_cold(cold, ColdOp::Bswap { dst }),
                reads_flags: 0,
                writes_flags: 0,
                may_write_mem: dst.is_mem(),
            })
        }
        Cdq => Ok(LoweredStep {
            op: MicroOp::Cdq,
            reads_flags: 0,
            writes_flags: 0,
            may_write_mem: false,
        }),
        Cwde => Ok(LoweredStep {
            op: push_cold(cold, ColdOp::Cwde),
            reads_flags: 0,
            writes_flags: 0,
            may_write_mem: false,
        }),
        Cwd => Ok(LoweredStep {
            op: push_cold(cold, ColdOp::Cwd),
            reads_flags: 0,
            writes_flags: 0,
            may_write_mem: false,
        }),
        Cbw => Ok(LoweredStep {
            op: push_cold(cold, ColdOp::Cbw),
            reads_flags: 0,
            writes_flags: 0,
            may_write_mem: false,
        }),
        Cpuid => Ok(LoweredStep {
            op: push_cold(cold, ColdOp::Cpuid),
            reads_flags: 0,
            writes_flags: 0,
            may_write_mem: false,
        }),
        Mul | Imul => {
            let signed = m == Imul;
            let (dst, lhs, rhs, width) = if i.op_count() == 1 {
                let rhs = decode_operand(i, 0)?;
                let width = IntWidth::from_width(rhs.width())
                    .ok_or_else(|| "native x86 multiply width exceeds 32 bits".to_string())?;
                (None, None, rhs, width)
            } else if i.op_count() == 2 {
                let dst = decode_dest(i, 0)?;
                let rhs = decode_operand(i, 1)?;
                let width = IntWidth::from_width(dst.width())
                    .ok_or_else(|| "native x86 multiply width exceeds 32 bits".to_string())?;
                (Some(dst), Some(dst), rhs, width)
            } else {
                let dst = decode_dest(i, 0)?;
                let lhs = decode_operand(i, 1)?;
                let rhs = decode_operand(i, 2)?;
                let width = IntWidth::from_width(dst.width())
                    .ok_or_else(|| "native x86 multiply width exceeds 32 bits".to_string())?;
                (Some(dst), Some(lhs), rhs, width)
            };
            let may_write_mem = dst.is_some_and(Operand::is_mem);
            let op = match (signed, dst, lhs, rhs, width) {
                (
                    true,
                    Some(Operand::Reg(d)),
                    Some(Operand::Reg(l)),
                    Operand::Reg(r),
                    IntWidth::Dword,
                ) if d.width == IntWidth::Dword
                    && l.width == IntWidth::Dword
                    && r.width == IntWidth::Dword
                    && d.slot == l.slot =>
                {
                    MicroOp::ImulR32R32 {
                        dst: d.slot,
                        src: r.slot,
                        flags: true,
                    }
                }
                (false, None, None, Operand::Reg(r), IntWidth::Dword)
                    if r.width == IntWidth::Dword =>
                {
                    MicroOp::Mul32R32 {
                        src: r.slot,
                        flags: true,
                    }
                }
                (false, None, None, Operand::Mem(addr, Width::Dword), IntWidth::Dword) => {
                    MicroOp::Mul32Mem32 { addr, flags: true }
                }
                _ => push_cold(
                    cold,
                    ColdOp::Mul {
                        signed,
                        dst,
                        lhs,
                        rhs,
                        width,
                    },
                ),
            };
            Ok(LoweredStep {
                op,
                reads_flags: 0,
                writes_flags: F_CF | F_OF,
                may_write_mem,
            })
        }
        Div | Idiv => {
            let divisor = decode_operand(i, 0)?;
            let width = IntWidth::from_width(divisor.width())
                .ok_or_else(|| "native x86 divide width exceeds 32 bits".to_string())?;
            let op = match (m == Idiv, divisor, width) {
                (true, Operand::Reg(d), IntWidth::Dword) if d.width == IntWidth::Dword => {
                    MicroOp::IdivR32 { divisor: d.slot }
                }
                _ => push_cold(
                    cold,
                    ColdOp::Div {
                        signed: m == Idiv,
                        divisor,
                        width,
                    },
                ),
            };
            Ok(LoweredStep {
                op,
                reads_flags: 0,
                writes_flags: 0,
                may_write_mem: false,
            })
        }
        Leave => {
            if i.code() != Code::Leaved {
                return Err("native x86 LEAVE requires 32 bits".to_string());
            }
            Ok(LoweredStep {
                op: push_cold(cold, ColdOp::Leave),
                reads_flags: 0,
                writes_flags: 0,
                may_write_mem: false,
            })
        }
        Movsb | Movsw | Movsd | Stosb | Stosw | Stosd | Lodsb | Lodsw | Lodsd | Cmpsb | Cmpsw
        | Cmpsd | Scasb | Scasw | Scasd => {
            let valid_kinds = i
                .op_kinds()
                .any(|kind| matches!(kind, OpKind::MemorySegESI | OpKind::MemoryESEDI))
                && i.op_kinds().all(|kind| {
                    matches!(
                        kind,
                        OpKind::MemorySegESI | OpKind::MemoryESEDI | OpKind::Register
                    )
                });
            if !valid_kinds {
                return Err("native x86 string address size is unsupported".to_string());
            }
            if matches!(i.segment_prefix(), Register::FS | Register::GS) {
                return Err("native x86 string segment is unsupported".to_string());
            }
            let width = match m {
                Movsb | Stosb | Lodsb | Cmpsb | Scasb => IntWidth::Byte,
                Movsw | Stosw | Lodsw | Cmpsw | Scasw => IntWidth::Word,
                _ => IntWidth::Dword,
            };
            let repne = i.has_repne_prefix();
            let op = match m {
                Movsb | Movsw | Movsd => StringOp::Movs,
                Stosb | Stosw | Stosd => StringOp::Stos,
                Lodsb | Lodsw | Lodsd => StringOp::Lods,
                Cmpsb | Cmpsw | Cmpsd => StringOp::Cmps { repne },
                _ => StringOp::Scas { repne },
            };
            let repeated = i.has_rep_prefix() || repne;
            let writes_flags = if matches!(op, StringOp::Cmps { .. } | StringOp::Scas { .. }) {
                F_ALL
            } else {
                0
            };
            Ok(LoweredStep {
                op: push_cold(
                    cold,
                    ColdOp::String {
                        op,
                        width,
                        repeated,
                    },
                ),
                reads_flags: 0,
                writes_flags,
                may_write_mem: matches!(op, StringOp::Movs | StringOp::Stos),
            })
        }
        Bsr => {
            let dst = decode_dest(i, 0)?;
            let src = decode_operand(i, 1)?;
            let width = IntWidth::from_width(dst.width())
                .ok_or_else(|| "unsupported native x86 BSR width".to_string())?;
            Ok(LoweredStep {
                op: push_cold(cold, ColdOp::Bsr { dst, src, width }),
                reads_flags: 0,
                writes_flags: F_ALL,
                may_write_mem: dst.is_mem(),
            })
        }
        _ if decode_setcc(m).is_some() => {
            let cond = decode_setcc(m).unwrap();
            let dst = decode_dest(i, 0)?;
            Ok(LoweredStep {
                op: push_cold(cold, ColdOp::Setcc { cond, dst }),
                reads_flags: F_ALL,
                writes_flags: 0,
                may_write_mem: dst.is_mem(),
            })
        }
        _ => {
            let simd_op = decode_simd(m)
                .ok_or_else(|| format!("unsupported native x86 instruction {m:?}"))?;
            let dst = decode_dest(i, 0)?;
            let src = decode_operand(i, 1)?;
            let Operand::Mmx(dst_slot) = dst else {
                return Err(format!("unsupported native x86 SIMD destination {m:?}"));
            };
            let op = match src {
                Operand::Mmx(src_slot) => MicroOp::SimdMmMm {
                    op: simd_op,
                    dst: dst_slot,
                    src: src_slot,
                },
                Operand::Mem(addr, Width::Qword) => MicroOp::SimdMmMem {
                    op: simd_op,
                    dst: dst_slot,
                    addr,
                },
                Operand::Imm(v, _) => MicroOp::SimdMmImm {
                    op: simd_op,
                    dst: dst_slot,
                    imm: v.min(255) as u8,
                },
                _ => return Err(format!("unsupported native x86 SIMD operand {m:?}")),
            };
            Ok(LoweredStep {
                op,
                reads_flags: 0,
                writes_flags: 0,
                may_write_mem: false,
            })
        }
    })();

    match res {
        Ok(step) => step,
        Err(msg) => trap_step(cold, msg),
    }
}

fn lower_terminator(i: &Instruction) -> Terminator {
    use Mnemonic::*;
    let ip = i.ip32();
    let next_ip = i.next_ip32();
    let m = i.mnemonic();
    if let Some(cond) = decode_cond(m) {
        return match decode_operand(i, 0) {
            Ok(Operand::Imm(target, _)) => Terminator::Branch {
                cond,
                taken_ip: target as u32,
                fallthrough_ip: next_ip,
                taken: None,
                fallthrough: None,
            },
            Ok(_) => Terminator::Trap {
                ip,
                message: format!("unsupported native x86 branch operand {m:?}").into_boxed_str(),
            },
            Err(msg) => Terminator::Trap {
                ip,
                message: msg.into_boxed_str(),
            },
        };
    }
    match m {
        Jmp => match decode_operand(i, 0) {
            Ok(Operand::Imm(target, _)) => Terminator::JumpDirect {
                target_ip: target as u32,
                target: None,
            },
            Ok(src) => Terminator::JumpIndirect { src },
            Err(msg) => Terminator::Trap {
                ip,
                message: msg.into_boxed_str(),
            },
        },
        Call => {
            if !matches!(i.code(), Code::Call_rel32_32 | Code::Call_rm32) {
                return Terminator::Trap {
                    ip,
                    message: "native x86 CALL requires a 32-bit target".into(),
                };
            }
            match decode_operand(i, 0) {
                Ok(Operand::Imm(target, _)) => Terminator::CallDirect {
                    target_ip: target as u32,
                    return_ip: next_ip,
                    target: None,
                },
                Ok(src) => Terminator::CallIndirect {
                    src,
                    return_ip: next_ip,
                },
                Err(msg) => Terminator::Trap {
                    ip,
                    message: msg.into_boxed_str(),
                },
            }
        }
        Ret => {
            if !matches!(i.code(), Code::Retnd | Code::Retnd_imm16) {
                return Terminator::Trap {
                    ip,
                    message: "native x86 RET requires a 32-bit target".into(),
                };
            }
            let pop_bytes = if i.op_count() != 0 {
                u32::from(i.immediate16())
            } else {
                0
            };
            Terminator::Ret { pop_bytes }
        }
        Loop | Loope | Loopne => {
            if !matches!(
                i.code(),
                Code::Loop_rel8_32_ECX | Code::Loope_rel8_32_ECX | Code::Loopne_rel8_32_ECX
            ) {
                return Terminator::Trap {
                    ip,
                    message: "native x86 LOOP requires a 32-bit counter".into(),
                };
            }
            let kind = match m {
                Loop => LoopKind::Loop,
                Loope => LoopKind::Loope,
                _ => LoopKind::Loopne,
            };
            match decode_operand(i, 0) {
                Ok(Operand::Imm(target, _)) => Terminator::Loop {
                    kind,
                    taken_ip: target as u32,
                    fallthrough_ip: next_ip,
                    taken: None,
                    fallthrough: None,
                },
                Ok(_) => Terminator::Trap {
                    ip,
                    message: format!("unsupported native x86 LOOP operand {m:?}").into_boxed_str(),
                },
                Err(msg) => Terminator::Trap {
                    ip,
                    message: msg.into_boxed_str(),
                },
            }
        }
        _ => Terminator::Trap {
            ip,
            message: format!("unsupported native x86 instruction {m:?}").into_boxed_str(),
        },
    }
}

fn apply_flag_flag(op: &mut MicroOp, cold: &mut [ColdOp], keep_flags: bool) {
    if keep_flags {
        return;
    }
    match op {
        MicroOp::BinR32R32 { flags, .. }
        | MicroOp::BinR32Imm { flags, .. }
        | MicroOp::AddSubR32Mem32 { flags, .. }
        | MicroOp::AddSubMem32R32 { flags, .. }
        | MicroOp::IncDecR32 { flags, .. }
        | MicroOp::IncDecMem32 { flags, .. }
        | MicroOp::AluR8R8 { flags, .. }
        | MicroOp::AluR8Imm { flags, .. }
        | MicroOp::LogicR8Imm { flags, .. }
        | MicroOp::LogicR8R8 { flags, .. }
        | MicroOp::ImulR32R32 { flags, .. }
        | MicroOp::Mul32R32 { flags, .. }
        | MicroOp::Mul32Mem32 { flags, .. }
        | MicroOp::AdcSbbR32R32 { flags, .. }
        | MicroOp::AdcSbbR32Imm { flags, .. }
        | MicroOp::ShiftR32Imm { flags, .. }
        | MicroOp::ShiftR32Cl { flags, .. } => *flags = false,
        MicroOp::Cold(idx) => match &mut cold[*idx as usize] {
            ColdOp::Alu { flags, .. }
            | ColdOp::IncDec { flags, .. }
            | ColdOp::Neg { flags, .. }
            | ColdOp::Logic { flags, .. } => *flags = false,
            _ => {}
        },
        _ => {}
    }
}

/// Lower a decoded sequence of x86 instructions (forming one basic block) into a `CompiledBlock`.
pub(super) fn lower_block(instructions: &[Instruction]) -> CompiledBlock {
    let total = instructions.len();
    let ends_with_control = instructions
        .last()
        .is_some_and(|i| i.flow_control() != FlowControl::Next);
    let body_len = if ends_with_control { total - 1 } else { total };

    let mut cold = Vec::new();
    let mut lowered = Vec::with_capacity(body_len);
    let mut ips = Vec::with_capacity(total);
    let mut next_ips = Vec::with_capacity(body_len);

    for instr in &instructions[..body_len] {
        ips.push(instr.ip32());
        next_ips.push(instr.next_ip32());
        lowered.push(lower_step(instr, &mut cold));
    }

    // Intra-block dead-flag elimination (sound under mid-block SMC).
    let mut live_flags = F_ALL;
    for step in lowered.iter_mut().rev() {
        if step.may_write_mem {
            live_flags = F_ALL;
        }
        let keep_flags = (step.writes_flags & live_flags) != 0;
        apply_flag_flag(&mut step.op, &mut cold, keep_flags);
        live_flags = (live_flags & !step.writes_flags) | step.reads_flags;
    }

    let terminator = if ends_with_control {
        let last = &instructions[body_len];
        ips.push(last.ip32());
        lower_terminator(last)
    } else {
        let next_ip = instructions.last().map_or(0, Instruction::next_ip32);
        Terminator::Fallthrough {
            next_ip,
            target: None,
        }
    };

    let has_mem_write = lowered.iter().any(|s| s.may_write_mem);
    let ops: Box<[MicroOp]> = lowered.into_iter().map(|s| s.op).collect();
    CompiledBlock {
        ops,
        cold: cold.into_boxed_slice(),
        ips: ips.into_boxed_slice(),
        next_ips: next_ips.into_boxed_slice(),
        step_count: total as u32,
        has_terminator_step: ends_with_control,
        has_mem_write,
        terminator,
    }
}
