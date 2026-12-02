//! Bounded 32-bit x86 interpretation for SCN 0276. No native host code executes.
mod memory;
mod prepared;
mod simd;
use super::{BinaryVm, MemoryRange, task_bank_base};
use anyhow::{Context, Result, bail, ensure};
use iced_x86::{Code, Decoder, DecoderOptions, Instruction, Mnemonic, OpKind, Register};
use memory::{FLAGS_BASE, Memory, STACK_BASE, STACK_SIZE};
use prepared::{Operand, Prepared};
use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Arc;
#[cfg(test)]
#[path = "/tmp/shiinario-x86-reference/mod.rs"]
mod reference_probe;
#[cfg(test)]
use super::{CELLS, bank_base};

const RETURN: u32 = 0xffff_fff0;
const STEP_LIMIT: u64 = 100_000_000;
const CF: u32 = 1;
const PF: u32 = 4;
const AF: u32 = 16;
const ZF: u32 = 64;
const SF: u32 = 128;
const DF: u32 = 1024;
const OF: u32 = 2048;
const EAX: usize = 0;
const ECX: usize = 1;
const EDX: usize = 2;
const ESP: usize = 4;
const EBP: usize = 5;
const ESI: usize = 6;
const EDI: usize = 7;

#[derive(Clone, Copy)]
struct RegisterView {
    slot: usize,
    width: usize,
    shift: u32,
}

pub(super) enum Write {
    Memory(MemoryRange, Vec<u8>),
    Flags(Range<usize>, Vec<u8>),
}
impl Write {
    pub(super) fn apply(self, vm: &mut BinaryVm) {
        match self {
            Self::Memory(range, bytes) => vm.memory_write(range, &bytes),
            Self::Flags(range, bytes) => {
                let flags = vm.banks.get_mut(&6).unwrap();
                for (index, value) in range.zip(bytes.as_chunks::<4>().0) {
                    flags[index] = u32::from_le_bytes(*value);
                }
            }
        }
    }
}
fn register_view(register: Register) -> Result<RegisterView> {
    use Register::*;
    let (slot, width, shift) = match register {
        EAX => (0, 4, 0),
        ECX => (1, 4, 0),
        EDX => (2, 4, 0),
        EBX => (3, 4, 0),
        ESP => (4, 4, 0),
        EBP => (5, 4, 0),
        ESI => (6, 4, 0),
        EDI => (7, 4, 0),
        AX => (0, 2, 0),
        CX => (1, 2, 0),
        DX => (2, 2, 0),
        BX => (3, 2, 0),
        SP => (4, 2, 0),
        BP => (5, 2, 0),
        SI => (6, 2, 0),
        DI => (7, 2, 0),
        AL => (0, 1, 0),
        CL => (1, 1, 0),
        DL => (2, 1, 0),
        BL => (3, 1, 0),
        AH => (0, 1, 8),
        CH => (1, 1, 8),
        DH => (2, 1, 8),
        BH => (3, 1, 8),
        _ => bail!("unsupported native x86 register {register:?}"),
    };
    Ok(RegisterView { slot, width, shift })
}
fn mask(width: usize) -> u64 {
    if width == 8 {
        u64::MAX
    } else {
        (1u64 << (width * 8)) - 1
    }
}
fn signed(value: u64, width: usize) -> i64 {
    ((value << (64 - width * 8)) as i64) >> (64 - width * 8)
}

struct Cpu<'a> {
    memory: Memory<'a>,
    registers: [u32; 8],
    mmx: [u64; 8],
    flags: u32,
    ip: u32,
    steps: u64,
    cache: BTreeMap<u32, Arc<[Prepared]>>,
    decoded: usize,
    code_revision: u64,
}
impl BinaryVm {
    pub(super) fn emulate_native(&self, address: u32) -> Result<Vec<Write>> {
        let mut cpu = Cpu {
            memory: Memory::new(self),
            registers: [0; 8],
            mmx: [0; 8],
            flags: 0x202,
            ip: address,
            steps: 0,
            cache: BTreeMap::new(),
            decoded: 0,
            code_revision: 0,
        };
        let context = STACK_BASE;
        for (index, bank) in [14, 10, 6, 12, 8].into_iter().enumerate() {
            // The native ABI exposes flags as DWORDs. SCN address operands
            // expose the same flags as bytes; Memory preserves both views.
            let base = if bank == 6 {
                FLAGS_BASE
            } else {
                task_bank_base(self.current_task, bank)
            };
            let pointer = base + if bank == 8 { self.sp as u32 * 4 } else { 0 };
            cpu.memory
                .write(context + index as u32 * 4, 4, u64::from(pointer))?;
        }
        cpu.registers[ESP] = STACK_BASE + STACK_SIZE as u32 - 256;
        cpu.memory.write(cpu.registers[ESP], 4, u64::from(RETURN))?;
        cpu.memory
            .write(cpu.registers[ESP] + 4, 4, u64::from(context))?;
        while cpu.ip != RETURN {
            let block = cpu.block()?;
            let revision = cpu.memory.code_revision;
            let mut index = 0;
            while index < block.len() && revision == cpu.memory.code_revision {
                let instruction = &block[index];
                cpu.charge()?;
                let at = cpu.ip;
                cpu.ip = instruction.next_ip32();
                cpu.execute(instruction)
                    .with_context(|| format!("native x86 {at:#x}: {:?}", instruction.mnemonic()))?;
                index += 1;
            }
        }
        cpu.memory.finish()
    }
}
impl Cpu<'_> {
    fn charge(&mut self) -> Result<()> {
        ensure!(
            self.steps < STEP_LIMIT,
            "native x86 execution exceeds {STEP_LIMIT} steps"
        );
        self.steps += 1;
        Ok(())
    }
    fn block(&mut self) -> Result<Arc<[Prepared]>> {
        if self.code_revision != self.memory.code_revision {
            self.cache.clear();
            self.decoded = 0;
            self.code_revision = self.memory.code_revision;
        }
        if let Some(block) = self.cache.get(&self.ip) {
            return Ok(block.clone());
        }
        let mut block = Vec::new();
        let mut address = self.ip;
        let mut finished = false;
        while !finished && block.len() < 64 {
            match self.decode(address) {
                Ok(instruction) => {
                    address = instruction.next_ip32();
                    finished = instruction.flow_control() != iced_x86::FlowControl::Next;
                    block.push(Prepared::new(instruction));
                }
                Err(error) => {
                    if block.is_empty() {
                        return Err(error);
                    }
                    // Report a later decode failure only after earlier steps run.
                    finished = true;
                }
            }
        }
        let block: Arc<[Prepared]> = block.into();
        self.cache.insert(self.ip, block.clone());
        Ok(block)
    }
    fn decode(&mut self, address: u32) -> Result<Instruction> {
        ensure!(
            self.decoded < 16384,
            "native x86 decoded instruction limit exceeded"
        );
        let bytes = self.memory.instruction(address)?;
        let instruction =
            Decoder::with_ip(32, bytes, u64::from(address), DecoderOptions::NONE).decode();
        ensure!(
            !instruction.is_invalid(),
            "invalid native x86 instruction at {address:#x}"
        );
        ensure!(
            !instruction.has_lock_prefix(),
            "native x86 LOCK is unsupported"
        );
        self.decoded += 1;
        Ok(instruction)
    }
    fn flag(&self, flag: u32) -> bool {
        self.flags & flag != 0
    }
    fn set_flag(&mut self, flag: u32, value: bool) {
        self.flags = (self.flags & !flag) | if value { flag } else { 0 };
    }
    fn set_register(&mut self, register: Register, value: u64) -> Result<()> {
        if (Register::MM0..=Register::MM7).contains(&register) {
            self.mmx[register as usize - Register::MM0 as usize] = value;
            return Ok(());
        }
        let view = register_view(register)?;
        let bits = (mask(view.width) as u32) << view.shift;
        self.registers[view.slot] =
            (self.registers[view.slot] & !bits) | (((value as u32) << view.shift) & bits);
        Ok(())
    }
    fn address(&self, i: &Prepared) -> Result<u32> {
        Ok(i.address
            .context("unsupported native x86 memory address")?
            .evaluate(&self.registers))
    }
    fn width(&self, i: &Prepared, op: u32) -> Result<usize> {
        Ok(match i.operands[op as usize] {
            Operand::Register(view) => view.width,
            Operand::Mmx(_) => 8,
            Operand::Memory(_, width) | Operand::Immediate(_, width) => width,
            Operand::Unsupported => {
                bail!("unsupported native x86 operand kind {:?}", i.op_kind(op))
            }
        })
    }
    fn read(&mut self, i: &Prepared, op: u32) -> Result<u64> {
        match i.operands[op as usize] {
            Operand::Register(view) => {
                Ok(u64::from(self.registers[view.slot] >> view.shift) & mask(view.width))
            }
            Operand::Mmx(slot) => Ok(self.mmx[slot]),
            Operand::Memory(address, width) => {
                self.memory.read(address.evaluate(&self.registers), width)
            }
            Operand::Immediate(value, _) => Ok(value),
            Operand::Unsupported => {
                bail!("unsupported native x86 read operand {:?}", i.op_kind(op))
            }
        }
    }
    fn write(&mut self, i: &Prepared, op: u32, value: u64) -> Result<()> {
        match i.operands[op as usize] {
            Operand::Register(view) => {
                let bits = (mask(view.width) as u32) << view.shift;
                self.registers[view.slot] =
                    (self.registers[view.slot] & !bits) | (((value as u32) << view.shift) & bits);
                Ok(())
            }
            Operand::Mmx(slot) => {
                self.mmx[slot] = value;
                Ok(())
            }
            Operand::Memory(address, width) => {
                self.memory
                    .write(address.evaluate(&self.registers), width, value)
            }
            _ => bail!("unsupported native x86 destination {:?}", i.op_kind(op)),
        }
    }
    fn push(&mut self, value: u64, width: usize) -> Result<()> {
        self.registers[ESP] = self.registers[ESP].wrapping_sub(width as u32);
        self.memory.write(self.registers[ESP], width, value)
    }
    fn pop(&mut self, width: usize) -> Result<u64> {
        let value = self.memory.read(self.registers[ESP], width)?;
        self.registers[ESP] = self.registers[ESP].wrapping_add(width as u32);
        Ok(value)
    }
    fn zsp(&mut self, value: u64, width: usize) {
        let value = value & mask(width);
        self.set_flag(ZF, value == 0);
        self.set_flag(SF, value & (1 << (width * 8 - 1)) != 0);
        self.set_flag(PF, (value as u8).count_ones().is_multiple_of(2));
    }
    fn arithmetic(&mut self, a: u64, b: u64, carry: bool, width: usize, subtract: bool) -> u64 {
        let a = a & mask(width);
        let b = b & mask(width);
        let amount = b + u64::from(carry);
        let result = if subtract {
            a.wrapping_sub(amount)
        } else {
            a + amount
        };
        let sign = 1 << (width * 8 - 1);
        self.set_flag(
            CF,
            if subtract {
                a < amount
            } else {
                result > mask(width)
            },
        );
        self.set_flag(
            OF,
            if subtract {
                (a ^ b) & (a ^ result) & sign != 0
            } else {
                (!(a ^ b)) & (a ^ result) & sign != 0
            },
        );
        self.set_flag(AF, (a ^ b ^ result) & 16 != 0);
        self.zsp(result, width);
        result & mask(width)
    }
    fn condition(&self, m: Mnemonic) -> Option<bool> {
        use Mnemonic::*;
        Some(match m {
            Je => self.flag(ZF),
            Jne => !self.flag(ZF),
            Ja => !self.flag(CF) && !self.flag(ZF),
            Jae => !self.flag(CF),
            Jb => self.flag(CF),
            Jbe => self.flag(CF) || self.flag(ZF),
            Jg => !self.flag(ZF) && self.flag(SF) == self.flag(OF),
            Jge => self.flag(SF) == self.flag(OF),
            Jl => self.flag(SF) != self.flag(OF),
            Jle => self.flag(ZF) || self.flag(SF) != self.flag(OF),
            Jo => self.flag(OF),
            Jno => !self.flag(OF),
            Js => self.flag(SF),
            Jns => !self.flag(SF),
            Jp => self.flag(PF),
            Jnp => !self.flag(PF),
            Jecxz => self.registers[ECX] == 0,
            Jcxz => self.registers[ECX] as u16 == 0,
            _ => return None,
        })
    }
    fn execute(&mut self, i: &Prepared) -> Result<()> {
        use Mnemonic::*;
        let m = i.mnemonic();
        if let Some(taken) = self.condition(m) {
            if taken {
                self.ip = self.read(i, 0)? as u32;
            }
            return Ok(());
        }
        match m {
            Nop | Emms => {}
            Mov | Movzx | Movd | Movq => {
                let value = self.read(i, 1)?;
                let value = if m == Movd {
                    value & u64::from(u32::MAX)
                } else {
                    value
                };
                self.write(i, 0, value)?;
            }
            Movsx => {
                let value = self.read(i, 1)?;
                let width = self.width(i, 1)?;
                self.write(i, 0, signed(value, width) as u64)?;
            }
            Lea => {
                let value = self.address(i)?;
                self.write(i, 0, u64::from(value))?;
            }
            Xchg => {
                let a = self.read(i, 0)?;
                let b = self.read(i, 1)?;
                self.write(i, 0, b)?;
                self.write(i, 1, a)?;
            }
            Push => {
                let value = self.read(i, 0)?;
                let width = if self.width(i, 0)? == 2 { 2 } else { 4 };
                self.push(value, width)?;
            }
            Pop => {
                let width = self.width(i, 0)?;
                let value = self.pop(width)?;
                self.write(i, 0, value)?;
            }
            Pushfd => self.push(u64::from(self.flags), 4)?,
            Popfd => {
                self.flags = (self.pop(4)? as u32) | 2;
            }
            Pushad => {
                let values = self.registers;
                for value in values {
                    self.push(u64::from(value), 4)?;
                }
            }
            Popad => {
                for slot in (0..8).rev() {
                    let value = self.pop(4)? as u32;
                    if slot != ESP {
                        self.registers[slot] = value;
                    }
                }
            }
            Clc => self.set_flag(CF, false),
            Stc => self.set_flag(CF, true),
            Cmc => self.set_flag(CF, !self.flag(CF)),
            Cld => self.set_flag(DF, false),
            Std => self.set_flag(DF, true),
            Add | Adc | Sub | Sbb | Cmp => {
                let a = self.read(i, 0)?;
                let b = self.read(i, 1)?;
                let width = self.width(i, 0)?;
                ensure!(
                    width <= 4,
                    "native x86 integer arithmetic width exceeds 32 bits"
                );
                let carry = matches!(m, Adc | Sbb) && self.flag(CF);
                let value = self.arithmetic(a, b, carry, width, matches!(m, Sub | Sbb | Cmp));
                if m != Cmp {
                    self.write(i, 0, value)?;
                }
            }
            Inc | Dec => {
                let a = self.read(i, 0)?;
                let width = self.width(i, 0)?;
                let cf = self.flag(CF);
                let value = self.arithmetic(a, 1, false, width, m == Dec);
                self.set_flag(CF, cf);
                self.write(i, 0, value)?;
            }
            Neg => {
                let a = self.read(i, 0)?;
                let width = self.width(i, 0)?;
                let value = self.arithmetic(0, a, false, width, true);
                self.write(i, 0, value)?;
            }
            Not => {
                let a = self.read(i, 0)?;
                self.write(i, 0, !a)?;
            }
            And | Or | Xor | Test => {
                let a = self.read(i, 0)?;
                let b = self.read(i, 1)?;
                let value = match m {
                    Or => a | b,
                    Xor => a ^ b,
                    _ => a & b,
                };
                let width = self.width(i, 0)?;
                self.zsp(value, width);
                self.set_flag(CF, false);
                self.set_flag(OF, false);
                self.set_flag(AF, false);
                if m != Test {
                    self.write(i, 0, value)?;
                }
            }
            Shl | Shr | Sar | Rol | Ror => self.shift(i)?,
            Bswap => {
                let value = self.read(i, 0)? as u32;
                self.write(i, 0, u64::from(value.swap_bytes()))?;
            }
            Cdq => {
                self.registers[EDX] = if self.registers[EAX] & 0x8000_0000 != 0 {
                    u32::MAX
                } else {
                    0
                }
            }
            Cwde => self.registers[EAX] = (self.registers[EAX] as i16 as i32) as u32,
            Cwd => {
                let value = if self.registers[EAX] & 0x8000 != 0 {
                    u16::MAX
                } else {
                    0
                };
                self.set_register(Register::DX, u64::from(value))?;
            }
            Cbw => {
                let value = self.registers[EAX] as i8 as i16;
                self.set_register(Register::AX, value as u64)?;
            }
            Mul | Imul => self.multiply(i)?,
            Div | Idiv => self.divide(i)?,
            Jmp => self.ip = self.read(i, 0)? as u32,
            Call => {
                ensure!(
                    matches!(i.code(), Code::Call_rel32_32 | Code::Call_rm32),
                    "native x86 CALL requires a 32-bit target"
                );
                let target = self.read(i, 0)? as u32;
                self.push(u64::from(self.ip), 4)?;
                self.ip = target;
            }
            Ret => {
                ensure!(
                    matches!(i.code(), Code::Retnd | Code::Retnd_imm16),
                    "native x86 RET requires a 32-bit target"
                );
                self.ip = self.pop(4)? as u32;
                if i.op_count() != 0 {
                    self.registers[ESP] = self.registers[ESP].wrapping_add(i.immediate16() as u32);
                }
            }
            Leave => {
                ensure!(
                    i.code() == Code::Leaved,
                    "native x86 LEAVE requires 32 bits"
                );
                self.registers[ESP] = self.registers[EBP];
                self.registers[EBP] = self.pop(4)? as u32;
            }
            Loop | Loope | Loopne => {
                ensure!(
                    matches!(
                        i.code(),
                        Code::Loop_rel8_32_ECX | Code::Loope_rel8_32_ECX | Code::Loopne_rel8_32_ECX
                    ),
                    "native x86 LOOP requires a 32-bit counter"
                );
                self.registers[ECX] = self.registers[ECX].wrapping_sub(1);
                let taken = self.registers[ECX] != 0
                    && match m {
                        Loope => self.flag(ZF),
                        Loopne => !self.flag(ZF),
                        _ => true,
                    };
                if taken {
                    self.ip = self.read(i, 0)? as u32;
                }
            }
            Movsb | Movsw | Movsd | Stosb | Stosw | Stosd | Lodsb | Lodsw | Lodsd => {
                self.string(i)?
            }
            _ => {
                ensure!(self.simd(i)?, "unsupported native x86 instruction {m:?}");
            }
        }
        Ok(())
    }
    fn shift(&mut self, i: &Prepared) -> Result<()> {
        use Mnemonic::*;
        let m = i.mnemonic();
        let value = self.read(i, 0)?;
        let width = self.width(i, 0)?;
        let bits = width * 8;
        ensure!(width <= 4, "native x86 shift width exceeds 32 bits");
        let amount = (self.read(i, 1)? & 31) as usize;
        if amount == 0 {
            return Ok(());
        }
        let value = value & mask(width);
        let result = match m {
            Rol => {
                let n = amount % bits;
                ((value << n) | (value >> (bits - n))) & mask(width)
            }
            Ror => {
                let n = amount % bits;
                ((value >> n) | (value << (bits - n))) & mask(width)
            }
            Shl => (value << amount) & mask(width),
            Shr => value >> amount,
            Sar => (signed(value, width) >> amount) as u64 & mask(width),
            _ => unreachable!(),
        };
        self.set_flag(
            CF,
            match m {
                Rol => result & 1 != 0,
                Ror => result & (1 << (bits - 1)) != 0,
                Shl => amount <= bits && value & (1 << (bits - amount)) != 0,
                Sar => (signed(value, width) >> (amount - 1)) & 1 != 0,
                _ => amount <= bits && value & (1 << (amount - 1)) != 0,
            },
        );
        if amount == 1 {
            self.set_flag(
                OF,
                match m {
                    Shl | Rol => (result & (1 << (bits - 1)) != 0) ^ self.flag(CF),
                    Shr => value & (1 << (bits - 1)) != 0,
                    Ror => (result >> (bits - 2)) & 1 != (result >> (bits - 1)) & 1,
                    _ => false,
                },
            );
        }
        if !matches!(m, Rol | Ror) {
            self.zsp(result, width);
        }
        self.write(i, 0, result)
    }
    fn multiply(&mut self, i: &Prepared) -> Result<()> {
        let signed_mul = i.mnemonic() == Mnemonic::Imul;
        let (a, b, width) = if i.op_count() == 1 {
            let width = self.width(i, 0)?;
            (
                u64::from(self.registers[EAX]) & mask(width),
                self.read(i, 0)?,
                width,
            )
        } else if i.op_count() == 2 {
            (self.read(i, 0)?, self.read(i, 1)?, self.width(i, 0)?)
        } else {
            (self.read(i, 1)?, self.read(i, 2)?, self.width(i, 0)?)
        };
        ensure!(width <= 4, "native x86 multiply width exceeds 32 bits");
        let product = if signed_mul {
            signed(a, width).wrapping_mul(signed(b, width)) as u64
        } else {
            (a & mask(width)) * (b & mask(width))
        };
        let overflow = if signed_mul {
            signed(product, width) as u64 != product
        } else {
            product > mask(width)
        };
        self.set_flag(CF, overflow);
        self.set_flag(OF, overflow);
        if i.op_count() != 1 {
            self.write(i, 0, product)?;
        } else if width == 1 {
            self.set_register(Register::AX, product)?;
        } else {
            self.set_register(
                if width == 2 {
                    Register::AX
                } else {
                    Register::EAX
                },
                product,
            )?;
            self.set_register(
                if width == 2 {
                    Register::DX
                } else {
                    Register::EDX
                },
                product >> (width * 8),
            )?;
        }
        Ok(())
    }
    fn divide(&mut self, i: &Prepared) -> Result<()> {
        let width = self.width(i, 0)?;
        ensure!(width <= 4, "native x86 divide width exceeds 32 bits");
        let divisor = self.read(i, 0)? & mask(width);
        ensure!(divisor != 0, "native x86 division by zero");
        let dividend = if width == 1 {
            u64::from(self.registers[EAX] & 0xffff)
        } else {
            ((u64::from(self.registers[EDX]) & mask(width)) << (width * 8))
                | (u64::from(self.registers[EAX]) & mask(width))
        };
        let (quotient, remainder) = if i.mnemonic() == Mnemonic::Idiv {
            let dividend = signed(dividend, width * 2);
            let divisor = signed(divisor, width);
            let quotient = dividend
                .checked_div(divisor)
                .context("native x86 signed division overflow")?;
            ensure!(
                quotient == signed(quotient as u64, width),
                "native x86 quotient exceeds register width"
            );
            (quotient as u64, (dividend % divisor) as u64)
        } else {
            let quotient = dividend / divisor;
            ensure!(
                quotient <= mask(width),
                "native x86 quotient exceeds register width"
            );
            (quotient, dividend % divisor)
        };
        self.set_register(
            match width {
                1 => Register::AL,
                2 => Register::AX,
                _ => Register::EAX,
            },
            quotient,
        )?;
        self.set_register(
            match width {
                1 => Register::AH,
                2 => Register::DX,
                _ => Register::EDX,
            },
            remainder,
        )
    }
    fn string(&mut self, i: &Prepared) -> Result<()> {
        use Mnemonic::*;
        let m = i.mnemonic();
        let width = match m {
            Movsb | Stosb | Lodsb => 1,
            Movsw | Stosw | Lodsw => 2,
            _ => 4,
        };
        ensure!(
            i.op_kinds()
                .any(|kind| matches!(kind, OpKind::MemorySegESI | OpKind::MemoryESEDI))
                && i.op_kinds().all(|kind| matches!(
                    kind,
                    OpKind::MemorySegESI | OpKind::MemoryESEDI | OpKind::Register
                )),
            "native x86 string address size is unsupported"
        );
        ensure!(
            !matches!(i.segment_prefix(), Register::FS | Register::GS),
            "native x86 string segment is unsupported"
        );
        let repeated = i.has_rep_prefix() || i.has_repne_prefix();
        let count = if repeated { self.registers[ECX] } else { 1 };
        for _ in 0..count {
            self.charge()?;
            let value = if matches!(m, Stosb | Stosw | Stosd) {
                u64::from(self.registers[EAX])
            } else {
                self.memory.read(self.registers[ESI], width)?
            };
            if matches!(m, Lodsb | Lodsw | Lodsd) {
                self.set_register(
                    match width {
                        1 => Register::AL,
                        2 => Register::AX,
                        _ => Register::EAX,
                    },
                    value,
                )?;
            } else {
                self.memory.write(self.registers[EDI], width, value)?;
            }
            let step = if self.flag(DF) {
                0u32.wrapping_sub(width as u32)
            } else {
                width as u32
            };
            if !matches!(m, Stosb | Stosw | Stosd) {
                self.registers[ESI] = self.registers[ESI].wrapping_add(step);
            }
            if !matches!(m, Lodsb | Lodsw | Lodsd) {
                self.registers[EDI] = self.registers[EDI].wrapping_add(step);
            }
            if repeated {
                self.registers[ECX] -= 1;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod probe {
    use super::*;
    #[test]
    #[ignore]
    fn compare_pixel_kernel() {
        let code = std::fs::read("/tmp/shiinario-native-10064db6.bin").unwrap();
        for size in [32u32, 128, 320] {
            let mut vm = BinaryVm::new("probe.scn", code.clone()).unwrap();
            let (source, target, table) = (0x2000_0000u32, 0x2100_0000u32, 0x2200_0000u32);
            let stride = (size + 1) * 4;
            vm.allocations.insert(source, (0..stride * (size + 1)).map(|i| (i.wrapping_mul(71) >> 3) as u8).collect());
            vm.allocations.insert(target, vec![13; (size * 2 * size * 2 * 4) as usize]);
            vm.allocations.insert(table, vec![57; size as usize * 16 * 8]);
            vm.sp = 0;
            let args = [target, size * 2 * 4, 0, 0, size * 2 * 16, size * 2 * 16, source, stride, 0, 0, size * 16, size * 16, table];
            vm.banks.get_mut(&8).unwrap()[..args.len()].copy_from_slice(&args);
            let started = std::time::Instant::now();
            let reference = vm.emulate_native_reference(0x1000_0000).unwrap();
            let reference_time = started.elapsed();
            let started = std::time::Instant::now();
            let actual = vm.emulate_native(0x1000_0000).unwrap();
            let actual_time = started.elapsed();
            fn values(writes: Vec<Write>) -> Vec<Vec<u8>> { writes.into_iter().map(|w| match w { Write::Memory(_, b) | Write::Flags(_, b) => b }).collect() }
            assert_eq!(values(reference), values(actual));
            eprintln!("{size}: reference={reference_time:?} prepared={actual_time:?}");
        }
    }
}
