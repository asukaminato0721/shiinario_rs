//! Resolve operand metadata once, before an instruction enters a cached block.
use super::{RegisterView, register_view};
use iced_x86::{Instruction, OpKind, Register};
use std::ops::Deref;

#[derive(Clone, Copy)]
pub(super) struct Address {
    base: Option<usize>,
    index: Option<usize>,
    scale: u32,
    displacement: u32,
}
impl Address {
    fn decode(i: &Instruction) -> Option<Self> {
        let register = |r| {
            if r == Register::None {
                Some(None)
            } else {
                register_view(r)
                    .ok()
                    .filter(|v| v.width == 4)
                    .map(|v| Some(v.slot))
            }
        };
        matches!(
            i.memory_segment(),
            Register::DS | Register::ES | Register::SS | Register::CS
        )
        .then_some(())?;
        Some(Self {
            base: register(i.memory_base())?,
            index: register(i.memory_index())?,
            scale: i.memory_index_scale(),
            displacement: i.memory_displacement32(),
        })
    }
    pub fn evaluate(self, registers: &[u32; 8]) -> u32 {
        self.base
            .map_or(0, |r| registers[r])
            .wrapping_add(
                self.index
                    .map_or(0, |r| registers[r])
                    .wrapping_mul(self.scale),
            )
            .wrapping_add(self.displacement)
    }
}

#[derive(Clone, Copy)]
pub(super) enum Operand {
    Register(RegisterView),
    Mmx(usize),
    Memory(Address, usize),
    Immediate(u64, usize),
    Unsupported,
}
impl Operand {
    fn decode(i: &Instruction, op: u32) -> Self {
        match i.op_kind(op) {
            OpKind::Register => {
                let register = i.op_register(op);
                if (Register::MM0..=Register::MM7).contains(&register) {
                    Self::Mmx(register as usize - Register::MM0 as usize)
                } else {
                    register_view(register).map_or(Self::Unsupported, Self::Register)
                }
            }
            OpKind::Memory => {
                let width = i.memory_size().size();
                match Address::decode(i).filter(|_| matches!(width, 1 | 2 | 4 | 8)) {
                    Some(address) => Self::Memory(address, width),
                    None => Self::Unsupported,
                }
            }
            OpKind::Immediate8 => Self::Immediate(i.immediate(op), 1),
            OpKind::Immediate16 | OpKind::Immediate8to16 => Self::Immediate(i.immediate(op), 2),
            OpKind::Immediate32 | OpKind::Immediate8to32 => Self::Immediate(i.immediate(op), 4),
            OpKind::Immediate64 | OpKind::Immediate8to64 | OpKind::Immediate32to64 => {
                Self::Immediate(i.immediate(op), 8)
            }
            OpKind::NearBranch16 | OpKind::NearBranch32 => {
                Self::Immediate(i.near_branch_target(), 4)
            }
            _ => Self::Unsupported,
        }
    }
}

pub(super) struct Prepared {
    instruction: Instruction,
    pub operands: [Operand; 3],
    pub address: Option<Address>,
}
impl Prepared {
    pub fn new(instruction: Instruction) -> Self {
        Self {
            operands: std::array::from_fn(|op| {
                if op < instruction.op_count() as usize {
                    Operand::decode(&instruction, op as u32)
                } else {
                    Operand::Unsupported
                }
            }),
            address: Address::decode(&instruction),
            instruction,
        }
    }
}
impl Deref for Prepared {
    type Target = Instruction;
    fn deref(&self) -> &Self::Target {
        &self.instruction
    }
}
