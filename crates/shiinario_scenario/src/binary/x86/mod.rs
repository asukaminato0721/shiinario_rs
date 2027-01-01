//! Bounded 32-bit x86 execution for SCN 0276 (dynasm template JIT on x86-64/aarch64, Micro-IR interpreter fallback).
pub mod audit;
mod ir;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod jit;
#[cfg(any(target_arch = "aarch64", all(test, target_arch = "x86_64")))]
mod jit_aarch64;
#[cfg(target_arch = "x86_64")]
mod jit_x64;
mod lower;
mod memory;
mod simd;

use super::{BinaryVm, MemoryRange, task_bank_base};
use anyhow::{Context, Result, bail, ensure};
use iced_x86::{Decoder, DecoderOptions, FlowControl, Instruction};
use ir::{
    AddSubOp, AluOp, BlockId, ColdOp, CompiledBlock, Cond, HotBinOp, HotShiftOp, IntWidth, LogicOp,
    LoopKind, MicroOp, Operand, RegSlot, RegView, ShiftOp, StringOp, Terminator, XmmAluOp, XmmOp,
    XmmShiftImmOp,
};
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use jit::{JitOutcome, JitRegion};
pub(super) use memory::MemoryScratch;
use memory::{FLAGS_BASE, Memory, STACK_BASE, STACK_SIZE};
use std::collections::HashMap;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use std::collections::VecDeque;
use std::hash::{BuildHasherDefault, Hasher};
use std::ops::Range;
use std::sync::OnceLock;

const RETURN: u32 = 0xffff_fff0;
const STEP_LIMIT: u64 = 1_000_000_000;
const DECODE_LIMIT: usize = 16384;
const MAX_BLOCK_LEN: usize = 64;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const MAX_REGION_BLOCKS: usize = 512;
/// Maximum genuine SMC exits tolerated in JIT per call before backing off to
/// the Micro-IR interpreter, preventing repeated dynasm/W^X recompilation storms.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const SMC_JIT_BACKOFF_THRESHOLD: u32 = 4;

/// Deterministic slow-path telemetry collected per native x86 invocation.
/// Hot JIT paths never touch these counters; only slow helpers, cache events,
/// and CoW page allocations update them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct JitStats {
    pub slow_reads: u64,
    pub slow_writes: u64,
    pub cold_ops: u64,
    pub smc_events: u64,
    pub cache_clears: u64,
    pub regions_compiled: u64,
    pub blocks_decoded: u64,
    pub cow_bytes_copied: u64,
    pub commit_bytes_written: u64,
    pub jit_steps: u64,
    pub interpreter_steps: u64,
    pub jit_backoff_triggered: bool,
}

fn jit_audit_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("SHIINARIO_JIT_AUDIT").is_some())
}

fn audit_jit_stats(entry_ip: u32, stats: &JitStats) {
    if !jit_audit_enabled() {
        return;
    }
    let total_steps = stats.jit_steps + stats.interpreter_steps;
    let high_smc = stats.smc_events >= 3 || stats.cache_clears >= 2;
    let high_slow_mem =
        total_steps >= 1024 && (stats.slow_reads + stats.slow_writes) * 100 > total_steps;
    let high_cold = total_steps >= 1024 && stats.cold_ops * 20 > total_steps;
    let high_copy = stats.cow_bytes_copied > 1024 * 1024 && total_steps < 65_536;
    if high_smc || high_slow_mem || high_cold || high_copy || stats.jit_backoff_triggered {
        eprintln!(
            "[shiinario jit audit] entry={entry_ip:#x} steps=(jit={}, interp={}) slow=(r={}, w={}, cold={}) smc=(events={}, clears={}, backoff={}) compiled=(blocks={}, regions={}) bytes=(cow={}, commit={})",
            stats.jit_steps,
            stats.interpreter_steps,
            stats.slow_reads,
            stats.slow_writes,
            stats.cold_ops,
            stats.smc_events,
            stats.cache_clears,
            stats.jit_backoff_triggered,
            stats.blocks_decoded,
            stats.regions_compiled,
            stats.cow_bytes_copied,
            stats.commit_bytes_written,
        );
    }
}

const CF: u32 = 1;
const PF: u32 = 4;
const AF: u32 = 16;
const ZF: u32 = 64;
const SF: u32 = 128;
const DF: u32 = 1024;
const OF: u32 = 2048;
const ALU_FLAG_MASK: u32 = CF | PF | AF | ZF | SF | OF;

#[derive(Default)]
struct AddrHasher(u64);
impl Hasher for AddrHasher {
    #[inline(always)]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline(always)]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = self.0.wrapping_mul(0x517c_c1b7_2722_0a95) ^ u64::from(b);
        }
    }
    #[inline(always)]
    fn write_u32(&mut self, i: u32) {
        self.0 = u64::from(i).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
}
type AddrMap<V> = HashMap<u32, V, BuildHasherDefault<AddrHasher>>;

/// Persistent cross-call block cache owned by `BinaryVm`.
/// Invariant: cached blocks are reused only after verifying every decoded code
/// byte slice still matches VM memory identically.
#[derive(Default)]
pub(super) struct CodeCache {
    blocks: Vec<CompiledBlock>,
    index: AddrMap<BlockId>,
    verified_slices: Vec<(u32, Box<[u8]>)>,
    decoded_instructions: usize,
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    jit_regions: AddrMap<Option<JitRegion>>,
    last_stats: JitStats,
}
impl CodeCache {
    fn clear(&mut self, stats: &mut JitStats) {
        if !self.blocks.is_empty() {
            stats.cache_clears += 1;
        }
        self.blocks.clear();
        self.index.clear();
        self.verified_slices.clear();
        self.decoded_instructions = 0;
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        self.jit_regions.clear();
    }

    fn verify_against(&mut self, memory: &mut Memory<'_>, stats: &mut JitStats) {
        if self.blocks.is_empty() {
            return;
        }
        let still_valid = self
            .verified_slices
            .iter()
            .all(|(addr, bytes)| memory.verify_executable_bytes(*addr, bytes));
        if !still_valid {
            self.clear(stats);
            memory.clear_executable();
        }
    }

    fn get_or_compile(
        &mut self,
        start_ip: u32,
        memory: &mut Memory<'_>,
        call_decoded: &mut usize,
        stats: &mut JitStats,
    ) -> Result<BlockId> {
        if let Some(&id) = self.index.get(&start_ip) {
            return Ok(id);
        }
        if self.decoded_instructions + MAX_BLOCK_LEN > DECODE_LIMIT && *call_decoded == 0 {
            self.clear(stats);
            memory.clear_executable();
        }
        let mut instructions = Vec::with_capacity(16);
        let mut raw_bytes = Vec::with_capacity(64);
        let mut address = start_ip;
        let mut finished = false;
        while !finished && instructions.len() < MAX_BLOCK_LEN {
            match decode_one(address, memory, call_decoded) {
                Ok((instruction, bytes, byte_len)) => {
                    raw_bytes.extend_from_slice(&bytes[..byte_len]);
                    address = instruction.next_ip32();
                    finished = instruction.flow_control() != FlowControl::Next;
                    instructions.push(instruction);
                }
                Err(error) => {
                    if instructions.is_empty() {
                        return Err(error);
                    }
                    // Report a later decode failure only after earlier steps run.
                    finished = true;
                }
            }
        }
        let compiled = lower::lower_block(&instructions);
        let id = BlockId(self.blocks.len() as u32);
        self.decoded_instructions += instructions.len();
        stats.blocks_decoded += 1;
        self.verified_slices
            .push((start_ip, raw_bytes.into_boxed_slice()));
        self.blocks.push(compiled);
        self.index.insert(start_ip, id);
        Ok(id)
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    fn get_or_compile_region(
        &mut self,
        entry_ip: u32,
        memory: &mut Memory<'_>,
        call_decoded: &mut usize,
        stats: &mut JitStats,
    ) -> Result<Option<&JitRegion>> {
        if !self.jit_regions.contains_key(&entry_ip) {
            let entry_id = self.get_or_compile(entry_ip, memory, call_decoded, stats)?;
            let mut region_blocks: Vec<(u32, BlockId)> = Vec::with_capacity(16);
            let mut visited: AddrMap<()> = AddrMap::default();
            let mut queue: VecDeque<(u32, BlockId)> = VecDeque::new();
            visited.insert(entry_ip, ());
            queue.push_back((entry_ip, entry_id));

            while let Some((ip, id)) = queue.pop_front() {
                region_blocks.push((ip, id));
                if region_blocks.len() < MAX_REGION_BLOCKS {
                    let mut next_ips = [None; 2];
                    match &self.blocks[id.0 as usize].terminator {
                        Terminator::Fallthrough { next_ip, .. } => {
                            next_ips[0] = Some(*next_ip);
                        }
                        Terminator::JumpDirect { target_ip, .. } => {
                            next_ips[0] = Some(*target_ip);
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
                            next_ips[0] = Some(*taken_ip);
                            next_ips[1] = Some(*fallthrough_ip);
                        }
                        Terminator::CallDirect {
                            target_ip,
                            return_ip,
                            ..
                        } => {
                            next_ips[0] = Some(*target_ip);
                            next_ips[1] = Some(*return_ip);
                        }
                        Terminator::JumpIndirect { .. }
                        | Terminator::CallIndirect { .. }
                        | Terminator::Ret { .. }
                        | Terminator::Trap { .. } => {}
                    }
                    for candidate in next_ips.into_iter().flatten() {
                        let room = region_blocks.len() + queue.len() < MAX_REGION_BLOCKS;
                        if room && candidate != RETURN && !visited.contains_key(&candidate) {
                            // Secondary block decode errors stay deferred until actually reached.
                            if let Ok(target_id) =
                                self.get_or_compile(candidate, memory, call_decoded, stats)
                            {
                                visited.insert(candidate, ());
                                queue.push_back((candidate, target_id));
                            }
                        }
                    }
                }
            }

            if region_blocks.len() > 2 {
                // Keep entry at index 0; sort remaining blocks by guest IP to preserve
                // straight-line fallthrough layout and enable jump elision + cache carry.
                region_blocks[1..].sort_by_key(|&(ip, _)| ip);
            }

            #[cfg(target_arch = "x86_64")]
            let compiled = jit_x64::compile_region(&region_blocks, &self.blocks).ok();
            #[cfg(target_arch = "aarch64")]
            let compiled = jit_aarch64::compile_region(&region_blocks, &self.blocks).ok();
            if compiled.is_some() {
                stats.regions_compiled += 1;
            }
            self.jit_regions.insert(entry_ip, compiled);
        }
        Ok(self.jit_regions.get(&entry_ip).and_then(Option::as_ref))
    }

    fn patch_edge(&mut self, from: BlockId, edge: EdgeSlot, to: BlockId) {
        let term = &mut self.blocks[from.0 as usize].terminator;
        match (term, edge) {
            (Terminator::Fallthrough { target, .. }, EdgeSlot::Primary)
            | (Terminator::JumpDirect { target, .. }, EdgeSlot::Primary)
            | (Terminator::CallDirect { target, .. }, EdgeSlot::Primary) => {
                *target = Some(to);
            }
            (Terminator::Branch { taken, .. }, EdgeSlot::Taken)
            | (Terminator::Loop { taken, .. }, EdgeSlot::Taken) => {
                *taken = Some(to);
            }
            (Terminator::Branch { fallthrough, .. }, EdgeSlot::Fallthrough)
            | (Terminator::Loop { fallthrough, .. }, EdgeSlot::Fallthrough) => {
                *fallthrough = Some(to);
            }
            _ => {}
        }
    }
}

#[derive(Clone, Copy)]
enum EdgeSlot {
    Primary,
    Taken,
    Fallthrough,
}

fn decode_one(
    address: u32,
    memory: &mut Memory<'_>,
    call_decoded: &mut usize,
) -> Result<(Instruction, [u8; 15], usize)> {
    ensure!(
        *call_decoded < DECODE_LIMIT,
        "native x86 decoded instruction limit exceeded"
    );
    let (bytes, avail) = memory.instruction_bytes(address)?;
    let instruction = Decoder::with_ip(
        32,
        &bytes[..avail],
        u64::from(address),
        DecoderOptions::NONE,
    )
    .decode();
    ensure!(
        !instruction.is_invalid(),
        "invalid native x86 instruction at {address:#x}"
    );
    ensure!(
        !instruction.has_lock_prefix(),
        "native x86 LOCK is unsupported"
    );
    let len = instruction.len();
    memory.mark_executable(address, len)?;
    *call_decoded += 1;
    Ok((instruction, bytes, len))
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

#[inline(always)]
fn zsp_bits(value: u32, width: IntWidth) -> u32 {
    let mut bits = 0u32;
    if value == 0 {
        bits |= ZF;
    }
    if (value & width.sign_bit32()) != 0 {
        bits |= SF;
    }
    if (value as u8).count_ones().is_multiple_of(2) {
        bits |= PF;
    }
    bits
}

/// Lazy arithmetic EFLAGS representation (DF is stored separately).
/// Invariant: `a`, `b`, `res` are masked to `width.mask32()`.
#[derive(Clone, Copy, Debug)]
enum FlagState {
    Materialized(u32),
    Add {
        a: u32,
        b: u32,
        res: u32,
        width: IntWidth,
    },
    Sub {
        a: u32,
        b: u32,
        res: u32,
        width: IntWidth,
    },
    Inc {
        a: u32,
        res: u32,
        width: IntWidth,
        cf: bool,
    },
    Dec {
        a: u32,
        res: u32,
        width: IntWidth,
        cf: bool,
    },
    Logic {
        res: u32,
        width: IntWidth,
    },
}
impl FlagState {
    #[inline(always)]
    fn cf(self) -> bool {
        match self {
            Self::Materialized(bits) => (bits & CF) != 0,
            Self::Add { a, b, width, .. } => u64::from(a) + u64::from(b) > width.mask64(),
            Self::Sub { a, b, .. } => a < b,
            Self::Inc { cf, .. } | Self::Dec { cf, .. } => cf,
            Self::Logic { .. } => false,
        }
    }

    #[inline(always)]
    fn zf(self) -> bool {
        match self {
            Self::Materialized(bits) => (bits & ZF) != 0,
            Self::Add { res, .. }
            | Self::Sub { res, .. }
            | Self::Inc { res, .. }
            | Self::Dec { res, .. }
            | Self::Logic { res, .. } => res == 0,
        }
    }

    #[inline(always)]
    fn sf(self) -> bool {
        match self {
            Self::Materialized(bits) => (bits & SF) != 0,
            Self::Add { res, width, .. }
            | Self::Sub { res, width, .. }
            | Self::Inc { res, width, .. }
            | Self::Dec { res, width, .. }
            | Self::Logic { res, width } => (res & width.sign_bit32()) != 0,
        }
    }

    #[inline]
    fn materialize(self) -> u32 {
        match self {
            Self::Materialized(bits) => bits,
            Self::Add { a, b, res, width } => {
                let mut bits = zsp_bits(res, width);
                if u64::from(a) + u64::from(b) > width.mask64() {
                    bits |= CF;
                }
                if (!(a ^ b) & (a ^ res) & width.sign_bit32()) != 0 {
                    bits |= OF;
                }
                if ((a ^ b ^ res) & 16) != 0 {
                    bits |= AF;
                }
                bits
            }
            Self::Sub { a, b, res, width } => {
                let mut bits = zsp_bits(res, width);
                if a < b {
                    bits |= CF;
                }
                if ((a ^ b) & (a ^ res) & width.sign_bit32()) != 0 {
                    bits |= OF;
                }
                if ((a ^ b ^ res) & 16) != 0 {
                    bits |= AF;
                }
                bits
            }
            Self::Inc { a, res, width, cf } => {
                let mut bits = zsp_bits(res, width);
                if cf {
                    bits |= CF;
                }
                if (!(a ^ 1) & (a ^ res) & width.sign_bit32()) != 0 {
                    bits |= OF;
                }
                if ((a ^ 1 ^ res) & 16) != 0 {
                    bits |= AF;
                }
                bits
            }
            Self::Dec { a, res, width, cf } => {
                let mut bits = zsp_bits(res, width);
                if cf {
                    bits |= CF;
                }
                if ((a ^ 1) & (a ^ res) & width.sign_bit32()) != 0 {
                    bits |= OF;
                }
                if ((a ^ 1 ^ res) & 16) != 0 {
                    bits |= AF;
                }
                bits
            }
            Self::Logic { res, width } => zsp_bits(res, width),
        }
    }

    #[inline(always)]
    fn eval_cond(self, cond: Cond, regs: &[u32; 9]) -> bool {
        use Cond::*;
        match cond {
            E => self.zf(),
            Ne => !self.zf(),
            B => self.cf(),
            Ae => !self.cf(),
            Be => match self {
                Self::Sub { a, b, .. } => a <= b,
                _ => self.cf() || self.zf(),
            },
            A => match self {
                Self::Sub { a, b, .. } => a > b,
                _ => !self.cf() && !self.zf(),
            },
            L => match self {
                Self::Sub { a, b, width, .. } => width.signed(a) < width.signed(b),
                Self::Logic { res, width } => (res & width.sign_bit32()) != 0,
                _ => {
                    let f = self.materialize();
                    ((f & SF) != 0) != ((f & OF) != 0)
                }
            },
            Ge => match self {
                Self::Sub { a, b, width, .. } => width.signed(a) >= width.signed(b),
                Self::Logic { res, width } => (res & width.sign_bit32()) == 0,
                _ => {
                    let f = self.materialize();
                    ((f & SF) != 0) == ((f & OF) != 0)
                }
            },
            Le => match self {
                Self::Sub { a, b, width, .. } => width.signed(a) <= width.signed(b),
                Self::Logic { res, width } => res == 0 || (res & width.sign_bit32()) != 0,
                _ => {
                    let f = self.materialize();
                    (f & ZF) != 0 || (((f & SF) != 0) != ((f & OF) != 0))
                }
            },
            G => match self {
                Self::Sub { a, b, width, .. } => width.signed(a) > width.signed(b),
                Self::Logic { res, width } => res != 0 && (res & width.sign_bit32()) == 0,
                _ => {
                    let f = self.materialize();
                    (f & ZF) == 0 && (((f & SF) != 0) == ((f & OF) != 0))
                }
            },
            S => self.sf(),
            Ns => !self.sf(),
            O => (self.materialize() & OF) != 0,
            No => (self.materialize() & OF) == 0,
            P => (self.materialize() & PF) != 0,
            Np => (self.materialize() & PF) == 0,
            Ecxz => regs[RegSlot::ECX.index()] == 0,
            Cxz => (regs[RegSlot::ECX.index()] as u16) == 0,
        }
    }
}

struct CpuState {
    /// Registers 0..8 are EAX..EDI; slot 8 is invariant 0 for branchless `MemAddr`.
    regs: [u32; 9],
    mmx: [u64; 8],
    xmm: [u128; 8],
    flags: FlagState,
    df: bool,
    extra_flags: u32,
    ip: u32,
    steps: u64,
}
impl CpuState {
    fn new(entry_ip: u32) -> Self {
        Self {
            regs: [0; 9],
            mmx: [0; 8],
            xmm: [0; 8],
            flags: FlagState::Materialized(0),
            df: false,
            extra_flags: 0x202,
            ip: entry_ip,
            steps: 0,
        }
    }

    #[inline(always)]
    fn charge(&mut self) -> Result<()> {
        ensure!(
            self.steps < STEP_LIMIT,
            "native x86 execution exceeds {STEP_LIMIT} steps"
        );
        self.steps += 1;
        Ok(())
    }

    #[inline(always)]
    fn charge_many(&mut self, count: u64) -> Result<()> {
        ensure!(
            self.steps
                .checked_add(count)
                .is_some_and(|s| s <= STEP_LIMIT),
            "native x86 execution exceeds {STEP_LIMIT} steps"
        );
        self.steps += count;
        Ok(())
    }

    #[inline(always)]
    fn full_eflags(&self) -> u32 {
        (self.extra_flags & !(ALU_FLAG_MASK | DF))
            | self.flags.materialize()
            | if self.df { DF } else { 0 }
            | 2
    }

    #[inline(always)]
    fn set_full_eflags(&mut self, value: u32) {
        let value = value | 2;
        self.df = (value & DF) != 0;
        self.flags = FlagState::Materialized(value & ALU_FLAG_MASK);
        self.extra_flags = value & !(ALU_FLAG_MASK | DF);
    }

    #[inline(always)]
    fn read_reg(&self, view: RegView) -> u32 {
        (self.regs[view.slot.index()] >> view.shift) & view.width.mask32()
    }

    #[inline(always)]
    fn write_reg(&mut self, view: RegView, value: u32) {
        let bits = view.width.mask32() << view.shift;
        let slot = &mut self.regs[view.slot.index()];
        *slot = (*slot & !bits) | ((value << view.shift) & bits);
    }

    #[inline(always)]
    fn read_op(&self, memory: &mut Memory<'_>, operand: Operand) -> Result<u64> {
        match operand {
            Operand::Reg(view) => Ok(u64::from(self.read_reg(view))),
            Operand::Mmx(slot) => Ok(self.mmx[slot.index()]),
            Operand::Mem(addr, width) => memory.read(addr.evaluate(&self.regs), width),
            Operand::Imm(value, _) => Ok(value),
        }
    }

    #[inline(always)]
    fn write_op(&mut self, memory: &mut Memory<'_>, operand: Operand, value: u64) -> Result<()> {
        match operand {
            Operand::Reg(view) => {
                self.write_reg(view, value as u32);
                Ok(())
            }
            Operand::Mmx(slot) => {
                self.mmx[slot.index()] = value;
                Ok(())
            }
            Operand::Mem(addr, width) => memory.write(addr.evaluate(&self.regs), width, value),
            Operand::Imm(_, _) => bail!("unsupported native x86 destination"),
        }
    }

    #[inline(always)]
    fn push32(&mut self, memory: &mut Memory<'_>, value: u32) -> Result<()> {
        let esp = self.regs[RegSlot::ESP.index()].wrapping_sub(4);
        self.regs[RegSlot::ESP.index()] = esp;
        memory.write_u32(esp, value)
    }

    #[inline(always)]
    fn pop32(&mut self, memory: &mut Memory<'_>) -> Result<u32> {
        let esp = self.regs[RegSlot::ESP.index()];
        let value = memory.read_u32(esp)?;
        self.regs[RegSlot::ESP.index()] = esp.wrapping_add(4);
        Ok(value)
    }

    #[inline(always)]
    fn push(&mut self, memory: &mut Memory<'_>, value: u64, width: IntWidth) -> Result<()> {
        let esp = self.regs[RegSlot::ESP.index()].wrapping_sub(width.bytes() as u32);
        self.regs[RegSlot::ESP.index()] = esp;
        memory.write(esp, width.to_width(), value)
    }

    #[inline(always)]
    fn pop(&mut self, memory: &mut Memory<'_>, width: IntWidth) -> Result<u64> {
        let esp = self.regs[RegSlot::ESP.index()];
        let value = memory.read(esp, width.to_width())?;
        self.regs[RegSlot::ESP.index()] = esp.wrapping_add(width.bytes() as u32);
        Ok(value)
    }

    fn arithmetic_with_carry(
        &mut self,
        a: u32,
        b: u32,
        carry: bool,
        width: IntWidth,
        subtract: bool,
        update_flags: bool,
    ) -> u32 {
        let mask = width.mask32();
        let a = a & mask;
        let b = b & mask;
        if !carry {
            let res = if subtract {
                a.wrapping_sub(b) & mask
            } else {
                a.wrapping_add(b) & mask
            };
            if update_flags {
                self.flags = if subtract {
                    FlagState::Sub { a, b, res, width }
                } else {
                    FlagState::Add { a, b, res, width }
                };
            }
            return res;
        }
        let amount = u64::from(b) + 1;
        let a64 = u64::from(a);
        let result64 = if subtract {
            a64.wrapping_sub(amount)
        } else {
            a64 + amount
        };
        let res = (result64 as u32) & mask;
        if update_flags {
            let sign = width.sign_bit32();
            let mut bits = zsp_bits(res, width);
            let cf = if subtract {
                a64 < amount
            } else {
                result64 > width.mask64()
            };
            if cf {
                bits |= CF;
            }
            let of = if subtract {
                ((a ^ b) & (a ^ res) & sign) != 0
            } else {
                (!(a ^ b) & (a ^ res) & sign) != 0
            };
            if of {
                bits |= OF;
            }
            if ((a ^ b ^ res) & 16) != 0 {
                bits |= AF;
            }
            self.flags = FlagState::Materialized(bits);
        }
        res
    }

    #[inline(always)]
    fn exec_micro(&mut self, op: MicroOp, cold: &[ColdOp], memory: &mut Memory<'_>) -> Result<()> {
        match op {
            MicroOp::Nop => Ok(()),
            MicroOp::MovR32R32 { dst, src } => {
                self.regs[dst.index()] = self.regs[src.index()];
                Ok(())
            }
            MicroOp::MovR32Imm { dst, imm } => {
                self.regs[dst.index()] = imm;
                Ok(())
            }
            MicroOp::MovR32Mem32 { dst, addr } => {
                self.regs[dst.index()] = memory.read_u32(addr.evaluate(&self.regs))?;
                Ok(())
            }
            MicroOp::MovMem32R32 { addr, src } => {
                memory.write_u32(addr.evaluate(&self.regs), self.regs[src.index()])
            }
            MicroOp::MovMem32Imm { addr, imm } => memory.write_u32(addr.evaluate(&self.regs), imm),
            MicroOp::MovzxR32Mem8 { dst, addr } => {
                self.regs[dst.index()] = u32::from(memory.read_u8(addr.evaluate(&self.regs))?);
                Ok(())
            }
            MicroOp::MovzxR32Mem16 { dst, addr } => {
                self.regs[dst.index()] = u32::from(memory.read_u16(addr.evaluate(&self.regs))?);
                Ok(())
            }
            MicroOp::MovR8Mem8 { dst, addr } => {
                let byte = u32::from(memory.read_u8(addr.evaluate(&self.regs))?);
                let slot = &mut self.regs[dst.index()];
                *slot = (*slot & !0xff) | byte;
                Ok(())
            }
            MicroOp::MovMem8R8 { addr, src } => {
                memory.write_u8(addr.evaluate(&self.regs), self.regs[src.index()] as u8)
            }
            MicroOp::MovR8Imm { dst, imm } => {
                let slot = &mut self.regs[dst.index()];
                *slot = (*slot & !0xff) | u32::from(imm);
                Ok(())
            }
            MicroOp::MovR8R8 { dst, src } => {
                let byte = self.regs[src.index()] & 0xff;
                let slot = &mut self.regs[dst.index()];
                *slot = (*slot & !0xff) | byte;
                Ok(())
            }
            MicroOp::Lea32 { dst, addr } => {
                self.regs[dst.index()] = addr.evaluate(&self.regs);
                Ok(())
            }
            MicroOp::PushR32(src) => self.push32(memory, self.regs[src.index()]),
            MicroOp::PopR32(dst) => {
                self.regs[dst.index()] = self.pop32(memory)?;
                Ok(())
            }
            MicroOp::MovdMmR32 { dst, src } => {
                self.mmx[dst.index()] = u64::from(self.regs[src.index()]);
                Ok(())
            }
            MicroOp::MovdR32Mm { dst, src } => {
                self.regs[dst.index()] = self.mmx[src.index()] as u32;
                Ok(())
            }
            MicroOp::MovdMmMem32 { dst, addr } => {
                self.mmx[dst.index()] = u64::from(memory.read_u32(addr.evaluate(&self.regs))?);
                Ok(())
            }
            MicroOp::MovdMem32Mm { addr, src } => {
                memory.write_u32(addr.evaluate(&self.regs), self.mmx[src.index()] as u32)
            }
            MicroOp::MovqMmMm { dst, src } => {
                self.mmx[dst.index()] = self.mmx[src.index()];
                Ok(())
            }
            MicroOp::MovqMmMem64 { dst, addr } => {
                self.mmx[dst.index()] = memory.read_u64(addr.evaluate(&self.regs))?;
                Ok(())
            }
            MicroOp::MovqMem64Mm { addr, src } => {
                memory.write_u64(addr.evaluate(&self.regs), self.mmx[src.index()])
            }
            MicroOp::SimdMmMm { op, dst, src } => {
                let a = self.mmx[dst.index()];
                let b = self.mmx[src.index()];
                self.mmx[dst.index()] = simd::evaluate(op, a, b);
                Ok(())
            }
            MicroOp::SimdMmMem { op, dst, addr } => {
                let a = self.mmx[dst.index()];
                let b = memory.read_u64(addr.evaluate(&self.regs))?;
                self.mmx[dst.index()] = simd::evaluate(op, a, b);
                Ok(())
            }
            MicroOp::SimdMmImm { op, dst, imm } => {
                let a = self.mmx[dst.index()];
                self.mmx[dst.index()] = simd::evaluate(op, a, u64::from(imm));
                Ok(())
            }
            MicroOp::Xmm(xmm_op) => self.exec_xmm(xmm_op, memory),
            MicroOp::BinR32R32 {
                op,
                dst,
                src,
                flags,
            } => {
                let a = self.regs[dst.index()];
                let b = self.regs[src.index()];
                self.exec_hot_bin(op, dst, a, b, flags);
                Ok(())
            }
            MicroOp::BinR32Imm {
                op,
                dst,
                imm,
                flags,
            } => {
                let a = self.regs[dst.index()];
                self.exec_hot_bin(op, dst, a, imm, flags);
                Ok(())
            }
            MicroOp::AddSubR32Mem32 {
                op,
                dst,
                addr,
                flags,
            } => {
                let b = memory.read_u32(addr.evaluate(&self.regs))?;
                let a = self.regs[dst.index()];
                let hot = match op {
                    AddSubOp::Add => HotBinOp::Add,
                    AddSubOp::Sub => HotBinOp::Sub,
                };
                self.exec_hot_bin(hot, dst, a, b, flags);
                Ok(())
            }
            MicroOp::AddSubMem32R32 {
                op,
                addr,
                src,
                flags,
            } => {
                let ea = addr.evaluate(&self.regs);
                let a = memory.read_u32(ea)?;
                let b = self.regs[src.index()];
                let res = match op {
                    AddSubOp::Add => {
                        let res = a.wrapping_add(b);
                        if flags {
                            self.flags = FlagState::Add {
                                a,
                                b,
                                res,
                                width: IntWidth::Dword,
                            };
                        }
                        res
                    }
                    AddSubOp::Sub => {
                        let res = a.wrapping_sub(b);
                        if flags {
                            self.flags = FlagState::Sub {
                                a,
                                b,
                                res,
                                width: IntWidth::Dword,
                            };
                        }
                        res
                    }
                };
                memory.write_u32(ea, res)
            }
            MicroOp::CmpR32R32 { lhs, rhs } => {
                let a = self.regs[lhs.index()];
                let b = self.regs[rhs.index()];
                self.flags = FlagState::Sub {
                    a,
                    b,
                    res: a.wrapping_sub(b),
                    width: IntWidth::Dword,
                };
                Ok(())
            }
            MicroOp::CmpR32Imm { lhs, imm } => {
                let a = self.regs[lhs.index()];
                self.flags = FlagState::Sub {
                    a,
                    b: imm,
                    res: a.wrapping_sub(imm),
                    width: IntWidth::Dword,
                };
                Ok(())
            }
            MicroOp::CmpR32Mem32 { lhs, addr } => {
                let b = memory.read_u32(addr.evaluate(&self.regs))?;
                let a = self.regs[lhs.index()];
                self.flags = FlagState::Sub {
                    a,
                    b,
                    res: a.wrapping_sub(b),
                    width: IntWidth::Dword,
                };
                Ok(())
            }
            MicroOp::CmpMem32Imm { addr, imm } => {
                let a = memory.read_u32(addr.evaluate(&self.regs))?;
                self.flags = FlagState::Sub {
                    a,
                    b: imm,
                    res: a.wrapping_sub(imm),
                    width: IntWidth::Dword,
                };
                Ok(())
            }
            MicroOp::IncDecR32 { dst, dec, flags } => {
                let a = self.regs[dst.index()];
                let res = self.exec_inc_dec32(a, dec, flags);
                self.regs[dst.index()] = res;
                Ok(())
            }
            MicroOp::IncDecMem32 { addr, dec, flags } => {
                let ea = addr.evaluate(&self.regs);
                let a = memory.read_u32(ea)?;
                let res = self.exec_inc_dec32(a, dec, flags);
                memory.write_u32(ea, res)
            }
            MicroOp::TestR32R32 { lhs, rhs } => {
                let res = self.regs[lhs.index()] & self.regs[rhs.index()];
                self.flags = FlagState::Logic {
                    res,
                    width: IntWidth::Dword,
                };
                Ok(())
            }
            MicroOp::TestR32Imm { lhs, imm } => {
                let res = self.regs[lhs.index()] & imm;
                self.flags = FlagState::Logic {
                    res,
                    width: IntWidth::Dword,
                };
                Ok(())
            }
            MicroOp::TestMem8Imm { addr, imm } => {
                let byte = u32::from(memory.read_u8(addr.evaluate(&self.regs))?);
                self.flags = FlagState::Logic {
                    res: byte & u32::from(imm),
                    width: IntWidth::Byte,
                };
                Ok(())
            }
            MicroOp::AluR8R8 {
                op,
                dst,
                src,
                flags,
            } => {
                let a = self.regs[dst.index()] & 0xff;
                let b = self.regs[src.index()] & 0xff;
                let carry = matches!(op, AluOp::Adc | AluOp::Sbb) && self.flags.cf();
                let subtract = matches!(op, AluOp::Sub | AluOp::Sbb | AluOp::Cmp);
                let res = self.arithmetic_with_carry(
                    a,
                    b,
                    carry,
                    IntWidth::Byte,
                    subtract,
                    flags || op == AluOp::Cmp,
                );
                if op != AluOp::Cmp {
                    let slot = &mut self.regs[dst.index()];
                    *slot = (*slot & !0xff) | res;
                }
                Ok(())
            }
            MicroOp::AluR8Imm {
                op,
                dst,
                imm,
                flags,
            } => {
                let a = self.regs[dst.index()] & 0xff;
                let b = u32::from(imm);
                let carry = matches!(op, AluOp::Adc | AluOp::Sbb) && self.flags.cf();
                let subtract = matches!(op, AluOp::Sub | AluOp::Sbb | AluOp::Cmp);
                let res = self.arithmetic_with_carry(
                    a,
                    b,
                    carry,
                    IntWidth::Byte,
                    subtract,
                    flags || op == AluOp::Cmp,
                );
                if op != AluOp::Cmp {
                    let slot = &mut self.regs[dst.index()];
                    *slot = (*slot & !0xff) | res;
                }
                Ok(())
            }
            MicroOp::LogicR8Imm {
                op,
                dst,
                imm,
                flags,
            } => {
                let a = self.regs[dst.index()] & 0xff;
                let b = u32::from(imm);
                let res = match op {
                    LogicOp::Or => a | b,
                    LogicOp::Xor => a ^ b,
                    LogicOp::And | LogicOp::Test => a & b,
                } & 0xff;
                if flags || op == LogicOp::Test {
                    self.flags = FlagState::Logic {
                        res,
                        width: IntWidth::Byte,
                    };
                }
                if op != LogicOp::Test {
                    let slot = &mut self.regs[dst.index()];
                    *slot = (*slot & !0xff) | res;
                }
                Ok(())
            }
            MicroOp::LogicR8R8 {
                op,
                dst,
                src,
                flags,
            } => {
                let a = self.regs[dst.index()] & 0xff;
                let b = self.regs[src.index()] & 0xff;
                let res = match op {
                    LogicOp::Or => a | b,
                    LogicOp::Xor => a ^ b,
                    LogicOp::And | LogicOp::Test => a & b,
                } & 0xff;
                if flags || op == LogicOp::Test {
                    self.flags = FlagState::Logic {
                        res,
                        width: IntWidth::Byte,
                    };
                }
                if op != LogicOp::Test {
                    let slot = &mut self.regs[dst.index()];
                    *slot = (*slot & !0xff) | res;
                }
                Ok(())
            }
            MicroOp::NotR32 { dst } => {
                self.regs[dst.index()] = !self.regs[dst.index()];
                Ok(())
            }
            MicroOp::Cdq => {
                self.regs[RegSlot::EDX.index()] =
                    ((self.regs[RegSlot::EAX.index()] as i32) >> 31) as u32;
                Ok(())
            }
            MicroOp::ImulR32R32 { dst, src, flags } => {
                let a = i64::from(self.regs[dst.index()] as i32);
                let b = i64::from(self.regs[src.index()] as i32);
                let product = a.wrapping_mul(b);
                let low = product as u32;
                self.regs[dst.index()] = low;
                if flags {
                    let overflow = i64::from(low as i32) != product;
                    let mut bits = self.flags.materialize() & !(CF | OF);
                    if overflow {
                        bits |= CF | OF;
                    }
                    self.flags = FlagState::Materialized(bits);
                }
                Ok(())
            }
            MicroOp::Mul32R32 { src, flags } => {
                let a = u64::from(self.regs[RegSlot::EAX.index()]);
                let b = u64::from(self.regs[src.index()]);
                let product = a * b;
                let hi = (product >> 32) as u32;
                self.regs[RegSlot::EAX.index()] = product as u32;
                self.regs[RegSlot::EDX.index()] = hi;
                if flags {
                    let mut bits = self.flags.materialize() & !(CF | OF);
                    if hi != 0 {
                        bits |= CF | OF;
                    }
                    self.flags = FlagState::Materialized(bits);
                }
                Ok(())
            }
            MicroOp::Mul32Mem32 { addr, flags } => {
                let b = u64::from(memory.read_u32(addr.evaluate(&self.regs))?);
                let a = u64::from(self.regs[RegSlot::EAX.index()]);
                let product = a * b;
                let hi = (product >> 32) as u32;
                self.regs[RegSlot::EAX.index()] = product as u32;
                self.regs[RegSlot::EDX.index()] = hi;
                if flags {
                    let mut bits = self.flags.materialize() & !(CF | OF);
                    if hi != 0 {
                        bits |= CF | OF;
                    }
                    self.flags = FlagState::Materialized(bits);
                }
                Ok(())
            }
            MicroOp::IdivR32 { divisor } => {
                let div = self.regs[divisor.index()];
                ensure!(div != 0, "native x86 division by zero");
                let dividend = ((u64::from(self.regs[RegSlot::EDX.index()]) << 32)
                    | u64::from(self.regs[RegSlot::EAX.index()]))
                    as i64;
                let divisor_i64 = i64::from(div as i32);
                let quotient = dividend
                    .checked_div(divisor_i64)
                    .context("native x86 signed division overflow")?;
                ensure!(
                    quotient == i64::from(quotient as i32),
                    "native x86 quotient exceeds register width"
                );
                self.regs[RegSlot::EAX.index()] = quotient as u32;
                self.regs[RegSlot::EDX.index()] = (dividend % divisor_i64) as u32;
                Ok(())
            }
            MicroOp::AdcSbbR32R32 {
                sub,
                dst,
                src,
                flags,
            } => {
                let a = self.regs[dst.index()];
                let b = self.regs[src.index()];
                let carry = self.flags.cf();
                let res = self.arithmetic_with_carry(a, b, carry, IntWidth::Dword, sub, flags);
                self.regs[dst.index()] = res;
                Ok(())
            }
            MicroOp::AdcSbbR32Imm {
                sub,
                dst,
                imm,
                flags,
            } => {
                let a = self.regs[dst.index()];
                let carry = self.flags.cf();
                let res = self.arithmetic_with_carry(a, imm, carry, IntWidth::Dword, sub, flags);
                self.regs[dst.index()] = res;
                Ok(())
            }
            MicroOp::ShiftR32Imm {
                op,
                dst,
                count,
                flags,
            } => {
                self.exec_hot_shift32(op, dst, count, flags);
                Ok(())
            }
            MicroOp::ShiftR32Cl { op, dst, flags } => {
                let count = (self.regs[RegSlot::ECX.index()] & 31) as u8;
                if count != 0 {
                    self.exec_hot_shift32(op, dst, count, flags);
                }
                Ok(())
            }
            MicroOp::Cold(idx) => self.exec_cold(&cold[idx as usize], memory),
        }
    }

    #[inline(always)]
    fn exec_hot_shift32(&mut self, op: HotShiftOp, dst: RegSlot, count: u8, flags: bool) {
        let v = self.regs[dst.index()];
        let (res, cf, of_one) = match op {
            HotShiftOp::Shl => {
                let res = v << count;
                let cf = (v & (1u32 << (32 - count))) != 0;
                let of = ((res & 0x8000_0000) != 0) ^ cf;
                (res, cf, of)
            }
            HotShiftOp::Shr => {
                let res = v >> count;
                let cf = (v & (1u32 << (count - 1))) != 0;
                let of = (v & 0x8000_0000) != 0;
                (res, cf, of)
            }
            HotShiftOp::Sar => {
                let res = ((v as i32) >> count) as u32;
                let cf = (((v as i32) >> (count - 1)) & 1) != 0;
                (res, cf, false)
            }
        };
        self.regs[dst.index()] = res;
        if flags {
            let mut bits = (self.flags.materialize() & (AF | OF)) | zsp_bits(res, IntWidth::Dword);
            if cf {
                bits |= CF;
            }
            if count == 1 {
                bits &= !OF;
                if of_one {
                    bits |= OF;
                }
            }
            self.flags = FlagState::Materialized(bits);
        }
    }

    #[inline(always)]
    fn exec_hot_bin(&mut self, op: HotBinOp, dst: RegSlot, a: u32, b: u32, flags: bool) {
        let res = match op {
            HotBinOp::Add => {
                let res = a.wrapping_add(b);
                if flags {
                    self.flags = FlagState::Add {
                        a,
                        b,
                        res,
                        width: IntWidth::Dword,
                    };
                }
                res
            }
            HotBinOp::Sub => {
                let res = a.wrapping_sub(b);
                if flags {
                    self.flags = FlagState::Sub {
                        a,
                        b,
                        res,
                        width: IntWidth::Dword,
                    };
                }
                res
            }
            HotBinOp::And => {
                let res = a & b;
                if flags {
                    self.flags = FlagState::Logic {
                        res,
                        width: IntWidth::Dword,
                    };
                }
                res
            }
            HotBinOp::Or => {
                let res = a | b;
                if flags {
                    self.flags = FlagState::Logic {
                        res,
                        width: IntWidth::Dword,
                    };
                }
                res
            }
            HotBinOp::Xor => {
                let res = a ^ b;
                if flags {
                    self.flags = FlagState::Logic {
                        res,
                        width: IntWidth::Dword,
                    };
                }
                res
            }
        };
        self.regs[dst.index()] = res;
    }

    #[inline(always)]
    fn exec_inc_dec32(&mut self, a: u32, dec: bool, flags: bool) -> u32 {
        let res = if dec {
            a.wrapping_sub(1)
        } else {
            a.wrapping_add(1)
        };
        if flags {
            let cf = self.flags.cf();
            self.flags = if dec {
                FlagState::Dec {
                    a,
                    res,
                    width: IntWidth::Dword,
                    cf,
                }
            } else {
                FlagState::Inc {
                    a,
                    res,
                    width: IntWidth::Dword,
                    cf,
                }
            };
        }
        res
    }

    #[cold]
    fn exec_cold(&mut self, op: &ColdOp, memory: &mut Memory<'_>) -> Result<()> {
        match *op {
            ColdOp::Mov { dst, src, mask32 } => {
                let value = self.read_op(memory, src)?;
                let value = if mask32 {
                    value & u64::from(u32::MAX)
                } else {
                    value
                };
                self.write_op(memory, dst, value)
            }
            ColdOp::Movsx {
                dst,
                src,
                src_width,
            } => {
                let value = self.read_op(memory, src)? as u32;
                self.write_op(memory, dst, i64::from(src_width.signed(value)) as u64)
            }
            ColdOp::Lea { dst, addr } => {
                let value = addr.evaluate(&self.regs);
                self.write_op(memory, dst, u64::from(value))
            }
            ColdOp::Xchg { a, b } => {
                let va = self.read_op(memory, a)?;
                let vb = self.read_op(memory, b)?;
                self.write_op(memory, a, vb)?;
                self.write_op(memory, b, va)
            }
            ColdOp::Push { src, width } => {
                let value = self.read_op(memory, src)?;
                self.push(memory, value, width)
            }
            ColdOp::Pop { dst, width } => {
                let value = self.pop(memory, width)?;
                self.write_op(memory, dst, value)
            }
            ColdOp::Pushfd => self.push32(memory, self.full_eflags()),
            ColdOp::Popfd => {
                let value = self.pop32(memory)?;
                self.set_full_eflags(value);
                Ok(())
            }
            ColdOp::Pushad => {
                let snapshot = [
                    self.regs[0],
                    self.regs[1],
                    self.regs[2],
                    self.regs[3],
                    self.regs[4],
                    self.regs[5],
                    self.regs[6],
                    self.regs[7],
                ];
                for value in snapshot {
                    self.push32(memory, value)?;
                }
                Ok(())
            }
            ColdOp::Popad => {
                for slot in (0..8).rev() {
                    let value = self.pop32(memory)?;
                    if slot != RegSlot::ESP.index() {
                        self.regs[slot] = value;
                    }
                }
                Ok(())
            }
            ColdOp::Clc => {
                let bits = self.flags.materialize() & !CF;
                self.flags = FlagState::Materialized(bits);
                Ok(())
            }
            ColdOp::Stc => {
                let bits = self.flags.materialize() | CF;
                self.flags = FlagState::Materialized(bits);
                Ok(())
            }
            ColdOp::Cmc => {
                let bits = self.flags.materialize() ^ CF;
                self.flags = FlagState::Materialized(bits);
                Ok(())
            }
            ColdOp::Cld => {
                self.df = false;
                Ok(())
            }
            ColdOp::Std => {
                self.df = true;
                Ok(())
            }
            ColdOp::Alu {
                op,
                dst,
                src,
                width,
                flags,
            } => {
                let a = self.read_op(memory, dst)? as u32;
                let b = self.read_op(memory, src)? as u32;
                let carry = matches!(op, AluOp::Adc | AluOp::Sbb) && self.flags.cf();
                let subtract = matches!(op, AluOp::Sub | AluOp::Sbb | AluOp::Cmp);
                let result = self.arithmetic_with_carry(
                    a,
                    b,
                    carry,
                    width,
                    subtract,
                    flags || op == AluOp::Cmp,
                );
                if op != AluOp::Cmp {
                    self.write_op(memory, dst, u64::from(result))?;
                }
                Ok(())
            }
            ColdOp::IncDec {
                dst,
                width,
                dec,
                flags,
            } => {
                let mask = width.mask32();
                let a = (self.read_op(memory, dst)? as u32) & mask;
                let res = if dec {
                    a.wrapping_sub(1) & mask
                } else {
                    a.wrapping_add(1) & mask
                };
                if flags {
                    let cf = self.flags.cf();
                    self.flags = if dec {
                        FlagState::Dec { a, res, width, cf }
                    } else {
                        FlagState::Inc { a, res, width, cf }
                    };
                }
                self.write_op(memory, dst, u64::from(res))
            }
            ColdOp::Neg { dst, width, flags } => {
                let a = self.read_op(memory, dst)? as u32;
                let res = self.arithmetic_with_carry(0, a, false, width, true, flags);
                self.write_op(memory, dst, u64::from(res))
            }
            ColdOp::Not { dst } => {
                let a = self.read_op(memory, dst)?;
                self.write_op(memory, dst, !a)
            }
            ColdOp::Logic {
                op,
                dst,
                src,
                width,
                flags,
            } => {
                let a = self.read_op(memory, dst)? as u32;
                let b = self.read_op(memory, src)? as u32;
                let res = match op {
                    LogicOp::Or => a | b,
                    LogicOp::Xor => a ^ b,
                    LogicOp::And | LogicOp::Test => a & b,
                } & width.mask32();
                if flags || op == LogicOp::Test {
                    self.flags = FlagState::Logic { res, width };
                }
                if op != LogicOp::Test {
                    self.write_op(memory, dst, u64::from(res))?;
                }
                Ok(())
            }
            ColdOp::Shift {
                op,
                dst,
                count,
                width,
            } => self.exec_shift(op, dst, count, width, memory),
            ColdOp::Bswap { dst } => {
                let value = self.read_op(memory, dst)? as u32;
                self.write_op(memory, dst, u64::from(value.swap_bytes()))
            }
            ColdOp::Cpuid => {
                let leaf = self.regs[RegSlot::EAX.index()];
                let (eax, ebx, ecx, edx) = match leaf {
                    0 => (1, 0, 0, 0),
                    // Report MMX and SSE2 so scripts pass baseline CPU checks.
                    1 => (0, 0, 0, (1 << 23) | (1 << 26)),
                    _ => (0, 0, 0, 0),
                };
                self.regs[RegSlot::EAX.index()] = eax;
                self.regs[RegSlot::EBX.index()] = ebx;
                self.regs[RegSlot::ECX.index()] = ecx;
                self.regs[RegSlot::EDX.index()] = edx;
                Ok(())
            }
            ColdOp::Setcc { cond, dst } => {
                let bit = u64::from(self.flags.eval_cond(cond, &self.regs));
                self.write_op(memory, dst, bit)
            }
            ColdOp::Bsr { dst, src, width } => {
                let value = (self.read_op(memory, src)? as u32) & width.mask32();
                let mut flag_bits = self.flags.materialize();
                if value == 0 {
                    flag_bits |= ZF;
                    self.flags = FlagState::Materialized(flag_bits);
                    Ok(())
                } else {
                    flag_bits &= !ZF;
                    self.flags = FlagState::Materialized(flag_bits);
                    let index = 31 - value.leading_zeros();
                    self.write_op(memory, dst, u64::from(index))
                }
            }
            ColdOp::Cwde => {
                self.regs[RegSlot::EAX.index()] =
                    (self.regs[RegSlot::EAX.index()] as i16 as i32) as u32;
                Ok(())
            }
            ColdOp::Cwd => {
                let value = if (self.regs[RegSlot::EAX.index()] & 0x8000) != 0 {
                    u16::MAX
                } else {
                    0
                };
                self.write_reg(
                    RegView {
                        slot: RegSlot::EDX,
                        width: IntWidth::Word,
                        shift: 0,
                    },
                    u32::from(value),
                );
                Ok(())
            }
            ColdOp::Cbw => {
                let value = self.regs[RegSlot::EAX.index()] as i8 as i16 as u16;
                self.write_reg(
                    RegView {
                        slot: RegSlot::EAX,
                        width: IntWidth::Word,
                        shift: 0,
                    },
                    u32::from(value),
                );
                Ok(())
            }
            ColdOp::Mul {
                signed: signed_mul,
                dst,
                lhs,
                rhs,
                width,
            } => self.exec_mul(signed_mul, dst, lhs, rhs, width, memory),
            ColdOp::Div {
                signed: signed_div,
                divisor,
                width,
            } => self.exec_div(signed_div, divisor, width, memory),
            ColdOp::Leave => {
                self.regs[RegSlot::ESP.index()] = self.regs[RegSlot::EBP.index()];
                self.regs[RegSlot::EBP.index()] = self.pop32(memory)?;
                Ok(())
            }
            ColdOp::String {
                op,
                width,
                repeated,
            } => self.exec_string(op, width, repeated, memory),
            ColdOp::Trap(ref msg) => bail!("{msg}"),
        }
    }

    fn exec_xmm(&mut self, op: XmmOp, memory: &mut Memory<'_>) -> Result<()> {
        match op {
            XmmOp::Mov128RegReg { dst, src } => {
                self.xmm[dst.index()] = self.xmm[src.index()];
                Ok(())
            }
            XmmOp::Mov128RegMem { dst, addr } => {
                self.xmm[dst.index()] = memory.read_u128(addr.evaluate(&self.regs))?;
                Ok(())
            }
            XmmOp::Mov128MemReg { addr, src } => {
                memory.write_u128(addr.evaluate(&self.regs), self.xmm[src.index()])
            }
            XmmOp::MovdXmmR32 { dst, src } => {
                self.xmm[dst.index()] = u128::from(self.regs[src.index()]);
                Ok(())
            }
            XmmOp::MovdR32Xmm { dst, src } => {
                self.regs[dst.index()] = self.xmm[src.index()] as u32;
                Ok(())
            }
            XmmOp::MovdXmmMem32 { dst, addr } => {
                self.xmm[dst.index()] = u128::from(memory.read_u32(addr.evaluate(&self.regs))?);
                Ok(())
            }
            XmmOp::MovdMem32Xmm { addr, src } => {
                memory.write_u32(addr.evaluate(&self.regs), self.xmm[src.index()] as u32)
            }
            XmmOp::MovqXmmXmm { dst, src } => {
                self.xmm[dst.index()] = u128::from(self.xmm[src.index()] as u64);
                Ok(())
            }
            XmmOp::MovqXmmMem64 { dst, addr } => {
                self.xmm[dst.index()] = u128::from(memory.read_u64(addr.evaluate(&self.regs))?);
                Ok(())
            }
            XmmOp::MovqMem64Xmm { addr, src } => {
                memory.write_u64(addr.evaluate(&self.regs), self.xmm[src.index()] as u64)
            }
            XmmOp::AluReg { op, dst, src } => {
                let a = self.xmm[dst.index()];
                let b = self.xmm[src.index()];
                self.xmm[dst.index()] = eval_xmm_alu(op, a, b);
                Ok(())
            }
            XmmOp::AluMem { op, dst, addr } => {
                let a = self.xmm[dst.index()];
                let b = memory.read_u128(addr.evaluate(&self.regs))?;
                self.xmm[dst.index()] = eval_xmm_alu(op, a, b);
                Ok(())
            }
            XmmOp::ShiftImm { op, dst, imm } => {
                let a = self.xmm[dst.index()];
                self.xmm[dst.index()] = eval_xmm_shift_imm(op, a, imm);
                Ok(())
            }
        }
    }

    fn exec_shift(
        &mut self,
        op: ShiftOp,
        dst: Operand,
        count: Operand,
        width: IntWidth,
        memory: &mut Memory<'_>,
    ) -> Result<()> {
        let amount = (self.read_op(memory, count)? & 31) as u32;
        if amount == 0 {
            return Ok(());
        }
        let bits = width.bits();
        let mask = width.mask32();
        let value = (self.read_op(memory, dst)? as u32) & mask;
        let result = match op {
            ShiftOp::Rol => {
                let n = amount % bits;
                if n == 0 {
                    value
                } else {
                    ((value << n) | (value >> (bits - n))) & mask
                }
            }
            ShiftOp::Ror => {
                let n = amount % bits;
                if n == 0 {
                    value
                } else {
                    ((value >> n) | (value << (bits - n))) & mask
                }
            }
            ShiftOp::Shl => {
                if amount >= bits {
                    0
                } else {
                    (value << amount) & mask
                }
            }
            ShiftOp::Shr => {
                if amount >= bits {
                    0
                } else {
                    value >> amount
                }
            }
            ShiftOp::Sar => {
                let shift = amount.min(31);
                ((width.signed(value) >> shift) as u32) & mask
            }
        };
        let cf = match op {
            ShiftOp::Rol => (result & 1) != 0,
            ShiftOp::Ror => (result & (1u32 << (bits - 1))) != 0,
            ShiftOp::Shl => amount <= bits && (value & (1u32 << (bits - amount))) != 0,
            ShiftOp::Sar => ((width.signed(value) >> (amount - 1)) & 1) != 0,
            ShiftOp::Shr => amount <= bits && (value & (1u32 << (amount - 1))) != 0,
        };
        let mut flag_bits = self.flags.materialize();
        flag_bits = (flag_bits & !CF) | if cf { CF } else { 0 };
        if amount == 1 {
            let of = match op {
                ShiftOp::Shl | ShiftOp::Rol => ((result & (1u32 << (bits - 1))) != 0) ^ cf,
                ShiftOp::Shr => (value & (1u32 << (bits - 1))) != 0,
                ShiftOp::Ror => ((result >> (bits - 2)) & 1) != ((result >> (bits - 1)) & 1),
                ShiftOp::Sar => false,
            };
            flag_bits = (flag_bits & !OF) | if of { OF } else { 0 };
        }
        if !matches!(op, ShiftOp::Rol | ShiftOp::Ror) {
            flag_bits = (flag_bits & !(ZF | SF | PF)) | zsp_bits(result, width);
        }
        self.flags = FlagState::Materialized(flag_bits);
        self.write_op(memory, dst, u64::from(result))
    }

    fn exec_mul(
        &mut self,
        signed_mul: bool,
        dst: Option<Operand>,
        lhs: Option<Operand>,
        rhs: Operand,
        width: IntWidth,
        memory: &mut Memory<'_>,
    ) -> Result<()> {
        let a = match lhs {
            Some(op) => (self.read_op(memory, op)? as u32) & width.mask32(),
            None => self.regs[RegSlot::EAX.index()] & width.mask32(),
        };
        let b = (self.read_op(memory, rhs)? as u32) & width.mask32();
        let product: u64 = if signed_mul {
            (i64::from(width.signed(a))).wrapping_mul(i64::from(width.signed(b))) as u64
        } else {
            u64::from(a) * u64::from(b)
        };
        let overflow = if signed_mul {
            i64::from(width.signed(product as u32)) as u64 != product
        } else {
            product > width.mask64()
        };
        let mut flag_bits = self.flags.materialize() & !(CF | OF);
        if overflow {
            flag_bits |= CF | OF;
        }
        self.flags = FlagState::Materialized(flag_bits);
        if let Some(dst_op) = dst {
            self.write_op(memory, dst_op, product)?;
        } else if width == IntWidth::Byte {
            self.write_reg(
                RegView {
                    slot: RegSlot::EAX,
                    width: IntWidth::Word,
                    shift: 0,
                },
                product as u32,
            );
        } else {
            self.write_reg(
                RegView {
                    slot: RegSlot::EAX,
                    width,
                    shift: 0,
                },
                product as u32,
            );
            self.write_reg(
                RegView {
                    slot: RegSlot::EDX,
                    width,
                    shift: 0,
                },
                (product >> width.bits()) as u32,
            );
        }
        Ok(())
    }

    fn exec_div(
        &mut self,
        signed_div: bool,
        divisor_op: Operand,
        width: IntWidth,
        memory: &mut Memory<'_>,
    ) -> Result<()> {
        let divisor = (self.read_op(memory, divisor_op)? as u32) & width.mask32();
        ensure!(divisor != 0, "native x86 division by zero");
        let dividend: u64 = if width == IntWidth::Byte {
            u64::from(self.regs[RegSlot::EAX.index()] & 0xffff)
        } else {
            ((u64::from(self.regs[RegSlot::EDX.index()] & width.mask32())) << width.bits())
                | u64::from(self.regs[RegSlot::EAX.index()] & width.mask32())
        };
        let (quotient, remainder) = if signed_div {
            let dividend_i64 = match width {
                IntWidth::Byte => i64::from(dividend as u16 as i16),
                IntWidth::Word => i64::from(dividend as u32 as i32),
                IntWidth::Dword => dividend as i64,
            };
            let divisor_i64 = i64::from(width.signed(divisor));
            let quotient = dividend_i64
                .checked_div(divisor_i64)
                .context("native x86 signed division overflow")?;
            ensure!(
                quotient == i64::from(width.signed(quotient as u32)),
                "native x86 quotient exceeds register width"
            );
            (quotient as u32, (dividend_i64 % divisor_i64) as u32)
        } else {
            let divisor_u64 = u64::from(divisor);
            let quotient = dividend / divisor_u64;
            ensure!(
                quotient <= width.mask64(),
                "native x86 quotient exceeds register width"
            );
            (quotient as u32, (dividend % divisor_u64) as u32)
        };
        self.write_reg(
            RegView {
                slot: RegSlot::EAX,
                width,
                shift: 0,
            },
            quotient,
        );
        let rem_view = if width == IntWidth::Byte {
            RegView {
                slot: RegSlot::EAX,
                width: IntWidth::Byte,
                shift: 8,
            }
        } else {
            RegView {
                slot: RegSlot::EDX,
                width,
                shift: 0,
            }
        };
        self.write_reg(rem_view, remainder);
        Ok(())
    }

    fn exec_string(
        &mut self,
        op: StringOp,
        width: IntWidth,
        repeated: bool,
        memory: &mut Memory<'_>,
    ) -> Result<()> {
        let count = if repeated {
            self.regs[RegSlot::ECX.index()]
        } else {
            1
        };
        if count == 0 {
            return Ok(());
        }
        // Bulk fast path for forward REP MOVS / REP STOS when step budget allows.
        if !self.df
            && count > 1
            && self
                .steps
                .checked_add(u64::from(count))
                .is_some_and(|s| s <= STEP_LIMIT)
        {
            let handled = match op {
                StringOp::Movs => {
                    if let Some(byte_len) = (count as usize).checked_mul(width.bytes()) {
                        let esi = self.regs[RegSlot::ESI.index()];
                        let edi = self.regs[RegSlot::EDI.index()];
                        if memory.try_bulk_copy(esi, edi, byte_len)? {
                            self.steps += u64::from(count);
                            self.regs[RegSlot::ESI.index()] = esi.wrapping_add(byte_len as u32);
                            self.regs[RegSlot::EDI.index()] = edi.wrapping_add(byte_len as u32);
                            if repeated {
                                self.regs[RegSlot::ECX.index()] = 0;
                            }
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                }
                StringOp::Stos => {
                    let edi = self.regs[RegSlot::EDI.index()];
                    let eax = self.regs[RegSlot::EAX.index()];
                    if memory.try_bulk_fill(edi, eax, width.to_width(), count as usize)? {
                        let byte_len = (count as usize) * width.bytes();
                        self.steps += u64::from(count);
                        self.regs[RegSlot::EDI.index()] = edi.wrapping_add(byte_len as u32);
                        if repeated {
                            self.regs[RegSlot::ECX.index()] = 0;
                        }
                        true
                    } else {
                        false
                    }
                }
                StringOp::Lods | StringOp::Cmps { .. } | StringOp::Scas { .. } => false,
            };
            if handled {
                return Ok(());
            }
        }

        let step = if self.df {
            0u32.wrapping_sub(width.bytes() as u32)
        } else {
            width.bytes() as u32
        };
        let mem_width = width.to_width();
        let mut remaining = count;
        let mut keep_going = true;
        while remaining > 0 && keep_going {
            self.charge()?;
            match op {
                StringOp::Movs | StringOp::Stos | StringOp::Lods => {
                    let value = match op {
                        StringOp::Stos => u64::from(self.regs[RegSlot::EAX.index()]),
                        StringOp::Movs | StringOp::Lods => {
                            memory.read(self.regs[RegSlot::ESI.index()], mem_width)?
                        }
                        StringOp::Cmps { .. } | StringOp::Scas { .. } => unreachable!(),
                    };
                    match op {
                        StringOp::Lods => {
                            self.write_reg(
                                RegView {
                                    slot: RegSlot::EAX,
                                    width,
                                    shift: 0,
                                },
                                value as u32,
                            );
                        }
                        StringOp::Movs | StringOp::Stos => {
                            memory.write(self.regs[RegSlot::EDI.index()], mem_width, value)?;
                        }
                        StringOp::Cmps { .. } | StringOp::Scas { .. } => unreachable!(),
                    }
                    if !matches!(op, StringOp::Stos) {
                        self.regs[RegSlot::ESI.index()] =
                            self.regs[RegSlot::ESI.index()].wrapping_add(step);
                    }
                    if !matches!(op, StringOp::Lods) {
                        self.regs[RegSlot::EDI.index()] =
                            self.regs[RegSlot::EDI.index()].wrapping_add(step);
                    }
                }
                StringOp::Cmps { repne } => {
                    let lhs = memory.read(self.regs[RegSlot::ESI.index()], mem_width)? as u32;
                    let rhs = memory.read(self.regs[RegSlot::EDI.index()], mem_width)? as u32;
                    let _ = self.arithmetic_with_carry(lhs, rhs, false, width, true, true);
                    self.regs[RegSlot::ESI.index()] =
                        self.regs[RegSlot::ESI.index()].wrapping_add(step);
                    self.regs[RegSlot::EDI.index()] =
                        self.regs[RegSlot::EDI.index()].wrapping_add(step);
                    if repeated {
                        keep_going = self.flags.zf() != repne;
                    }
                }
                StringOp::Scas { repne } => {
                    let lhs = self.regs[RegSlot::EAX.index()] & width.mask32();
                    let rhs = memory.read(self.regs[RegSlot::EDI.index()], mem_width)? as u32;
                    let _ = self.arithmetic_with_carry(lhs, rhs, false, width, true, true);
                    self.regs[RegSlot::EDI.index()] =
                        self.regs[RegSlot::EDI.index()].wrapping_add(step);
                    if repeated {
                        keep_going = self.flags.zf() != repne;
                    }
                }
            }
            remaining -= 1;
            if repeated {
                self.regs[RegSlot::ECX.index()] -= 1;
            }
        }
        Ok(())
    }
}

fn xmm_f32_lanes(v: u128) -> [f32; 4] {
    let bytes = v.to_le_bytes();
    std::array::from_fn(|i| {
        f32::from_le_bytes([
            bytes[4 * i],
            bytes[4 * i + 1],
            bytes[4 * i + 2],
            bytes[4 * i + 3],
        ])
    })
}

fn xmm_from_f32_lanes(lanes: [f32; 4]) -> u128 {
    let mut out = [0u8; 16];
    for (i, lane) in lanes.into_iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&lane.to_le_bytes());
    }
    u128::from_le_bytes(out)
}

fn xmm_u16_lanes(v: u128) -> [u16; 8] {
    let bytes = v.to_le_bytes();
    std::array::from_fn(|i| u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]))
}

fn xmm_from_u16_lanes(lanes: [u16; 8]) -> u128 {
    let mut out = [0u8; 16];
    for (i, lane) in lanes.into_iter().enumerate() {
        out[2 * i..2 * i + 2].copy_from_slice(&lane.to_le_bytes());
    }
    u128::from_le_bytes(out)
}

fn xmm_u32_lanes(v: u128) -> [u32; 4] {
    let bytes = v.to_le_bytes();
    std::array::from_fn(|i| {
        u32::from_le_bytes([
            bytes[4 * i],
            bytes[4 * i + 1],
            bytes[4 * i + 2],
            bytes[4 * i + 3],
        ])
    })
}

fn xmm_from_u32_lanes(lanes: [u32; 4]) -> u128 {
    let mut out = [0u8; 16];
    for (i, lane) in lanes.into_iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&lane.to_le_bytes());
    }
    u128::from_le_bytes(out)
}

fn xmm_u64_lanes(v: u128) -> [u64; 2] {
    [v as u64, (v >> 64) as u64]
}

fn xmm_from_u64_lanes(lanes: [u64; 2]) -> u128 {
    u128::from(lanes[0]) | (u128::from(lanes[1]) << 64)
}

fn f32_to_i32_sse(value: f32) -> i32 {
    if value.is_nan() || !(-2_147_483_648.0..2_147_483_648.0).contains(&value) {
        i32::MIN
    } else {
        value as i32
    }
}

fn eval_xmm_alu(op: XmmAluOp, a: u128, b: u128) -> u128 {
    match op {
        XmmAluOp::Addps => {
            let la = xmm_f32_lanes(a);
            let lb = xmm_f32_lanes(b);
            xmm_from_f32_lanes(std::array::from_fn(|i| la[i] + lb[i]))
        }
        XmmAluOp::Subps => {
            let la = xmm_f32_lanes(a);
            let lb = xmm_f32_lanes(b);
            xmm_from_f32_lanes(std::array::from_fn(|i| la[i] - lb[i]))
        }
        XmmAluOp::Mulps => {
            let la = xmm_f32_lanes(a);
            let lb = xmm_f32_lanes(b);
            xmm_from_f32_lanes(std::array::from_fn(|i| la[i] * lb[i]))
        }
        XmmAluOp::Divps => {
            let la = xmm_f32_lanes(a);
            let lb = xmm_f32_lanes(b);
            xmm_from_f32_lanes(std::array::from_fn(|i| la[i] / lb[i]))
        }
        XmmAluOp::Rcpps => {
            let lb = xmm_f32_lanes(b);
            xmm_from_f32_lanes(std::array::from_fn(|i| 1.0_f32 / lb[i]))
        }
        XmmAluOp::Cvtdq2ps => {
            let lb = xmm_u32_lanes(b);
            xmm_from_f32_lanes(std::array::from_fn(|i| (lb[i] as i32) as f32))
        }
        XmmAluOp::Cvtps2dq => {
            let lb = xmm_f32_lanes(b);
            xmm_from_u32_lanes(std::array::from_fn(|i| {
                f32_to_i32_sse(lb[i].round_ties_even()) as u32
            }))
        }
        XmmAluOp::Cvttps2dq => {
            let lb = xmm_f32_lanes(b);
            xmm_from_u32_lanes(std::array::from_fn(|i| {
                f32_to_i32_sse(lb[i].trunc()) as u32
            }))
        }
        XmmAluOp::Pxor => a ^ b,
        XmmAluOp::Por => a | b,
        XmmAluOp::Pand => a & b,
        XmmAluOp::Pandn => (!a) & b,
        XmmAluOp::Paddb => {
            let ab = a.to_le_bytes();
            let bb = b.to_le_bytes();
            u128::from_le_bytes(std::array::from_fn(|i| ab[i].wrapping_add(bb[i])))
        }
        XmmAluOp::Paddw => {
            let la = xmm_u16_lanes(a);
            let lb = xmm_u16_lanes(b);
            xmm_from_u16_lanes(std::array::from_fn(|i| la[i].wrapping_add(lb[i])))
        }
        XmmAluOp::Paddd => {
            let la = xmm_u32_lanes(a);
            let lb = xmm_u32_lanes(b);
            xmm_from_u32_lanes(std::array::from_fn(|i| la[i].wrapping_add(lb[i])))
        }
        XmmAluOp::Psubb => {
            let ab = a.to_le_bytes();
            let bb = b.to_le_bytes();
            u128::from_le_bytes(std::array::from_fn(|i| ab[i].wrapping_sub(bb[i])))
        }
        XmmAluOp::Psubw => {
            let la = xmm_u16_lanes(a);
            let lb = xmm_u16_lanes(b);
            xmm_from_u16_lanes(std::array::from_fn(|i| la[i].wrapping_sub(lb[i])))
        }
        XmmAluOp::Psubd => {
            let la = xmm_u32_lanes(a);
            let lb = xmm_u32_lanes(b);
            xmm_from_u32_lanes(std::array::from_fn(|i| la[i].wrapping_sub(lb[i])))
        }
        XmmAluOp::Pmullw => {
            let la = xmm_u16_lanes(a);
            let lb = xmm_u16_lanes(b);
            xmm_from_u16_lanes(std::array::from_fn(|i| {
                ((la[i] as i16).wrapping_mul(lb[i] as i16)) as u16
            }))
        }
        XmmAluOp::Pmulhw => {
            let la = xmm_u16_lanes(a);
            let lb = xmm_u16_lanes(b);
            xmm_from_u16_lanes(std::array::from_fn(|i| {
                ((i32::from(la[i] as i16) * i32::from(lb[i] as i16)) >> 16) as u16
            }))
        }
        XmmAluOp::Pmulhuw => {
            let la = xmm_u16_lanes(a);
            let lb = xmm_u16_lanes(b);
            xmm_from_u16_lanes(std::array::from_fn(|i| {
                ((u32::from(la[i]) * u32::from(lb[i])) >> 16) as u16
            }))
        }
        XmmAluOp::Pmaddwd => {
            let la = xmm_u16_lanes(a);
            let lb = xmm_u16_lanes(b);
            xmm_from_u32_lanes(std::array::from_fn(|i| {
                let p0 = i32::from(la[2 * i] as i16) * i32::from(lb[2 * i] as i16);
                let p1 = i32::from(la[2 * i + 1] as i16) * i32::from(lb[2 * i + 1] as i16);
                p0.wrapping_add(p1) as u32
            }))
        }
        XmmAluOp::Pcmpeqb => {
            let ab = a.to_le_bytes();
            let bb = b.to_le_bytes();
            u128::from_le_bytes(std::array::from_fn(
                |i| if ab[i] == bb[i] { 0xff } else { 0 },
            ))
        }
        XmmAluOp::Pcmpgtw => {
            let la = xmm_u16_lanes(a);
            let lb = xmm_u16_lanes(b);
            xmm_from_u16_lanes(std::array::from_fn(|i| {
                if (la[i] as i16) > (lb[i] as i16) {
                    0xffff
                } else {
                    0
                }
            }))
        }
        XmmAluOp::Punpcklbw => {
            let ab = a.to_le_bytes();
            let bb = b.to_le_bytes();
            u128::from_le_bytes(std::array::from_fn(|i| {
                if i % 2 == 0 { ab[i / 2] } else { bb[i / 2] }
            }))
        }
        XmmAluOp::Punpckhbw => {
            let ab = a.to_le_bytes();
            let bb = b.to_le_bytes();
            u128::from_le_bytes(std::array::from_fn(|i| {
                if i % 2 == 0 {
                    ab[8 + i / 2]
                } else {
                    bb[8 + i / 2]
                }
            }))
        }
        XmmAluOp::Punpcklwd => {
            let la = xmm_u16_lanes(a);
            let lb = xmm_u16_lanes(b);
            xmm_from_u16_lanes(std::array::from_fn(|i| {
                if i % 2 == 0 { la[i / 2] } else { lb[i / 2] }
            }))
        }
        XmmAluOp::Punpckhwd => {
            let la = xmm_u16_lanes(a);
            let lb = xmm_u16_lanes(b);
            xmm_from_u16_lanes(std::array::from_fn(|i| {
                if i % 2 == 0 {
                    la[4 + i / 2]
                } else {
                    lb[4 + i / 2]
                }
            }))
        }
        XmmAluOp::Punpckldq => {
            let la = xmm_u32_lanes(a);
            let lb = xmm_u32_lanes(b);
            xmm_from_u32_lanes([la[0], lb[0], la[1], lb[1]])
        }
        XmmAluOp::Punpckhdq => {
            let la = xmm_u32_lanes(a);
            let lb = xmm_u32_lanes(b);
            xmm_from_u32_lanes([la[2], lb[2], la[3], lb[3]])
        }
        XmmAluOp::Packuswb => {
            let la = xmm_u16_lanes(a);
            let lb = xmm_u16_lanes(b);
            u128::from_le_bytes(std::array::from_fn(|i| {
                let signed = if i < 8 {
                    la[i] as i16
                } else {
                    lb[i - 8] as i16
                };
                signed.clamp(0, 255) as u8
            }))
        }
        XmmAluOp::Packsswb => {
            let la = xmm_u16_lanes(a);
            let lb = xmm_u16_lanes(b);
            u128::from_le_bytes(std::array::from_fn(|i| {
                let signed = if i < 8 {
                    la[i] as i16
                } else {
                    lb[i - 8] as i16
                };
                signed.clamp(-128, 127) as i8 as u8
            }))
        }
        XmmAluOp::Packssdw => {
            let la = xmm_u32_lanes(a);
            let lb = xmm_u32_lanes(b);
            xmm_from_u16_lanes(std::array::from_fn(|i| {
                let signed = if i < 4 {
                    la[i] as i32
                } else {
                    lb[i - 4] as i32
                };
                signed.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16 as u16
            }))
        }
        XmmAluOp::Psrlw => {
            let count = b as u64;
            let la = xmm_u16_lanes(a);
            xmm_from_u16_lanes(std::array::from_fn(|i| {
                if count >= 16 { 0 } else { la[i] >> count }
            }))
        }
        XmmAluOp::Psrld => {
            let count = b as u64;
            let la = xmm_u32_lanes(a);
            xmm_from_u32_lanes(std::array::from_fn(|i| {
                if count >= 32 { 0 } else { la[i] >> count }
            }))
        }
        XmmAluOp::Psrlq => {
            let count = b as u64;
            let la = xmm_u64_lanes(a);
            xmm_from_u64_lanes(std::array::from_fn(|i| {
                if count >= 64 { 0 } else { la[i] >> count }
            }))
        }
        XmmAluOp::Psllw => {
            let count = b as u64;
            let la = xmm_u16_lanes(a);
            xmm_from_u16_lanes(std::array::from_fn(|i| {
                if count >= 16 { 0 } else { la[i] << count }
            }))
        }
        XmmAluOp::Pslld => {
            let count = b as u64;
            let la = xmm_u32_lanes(a);
            xmm_from_u32_lanes(std::array::from_fn(|i| {
                if count >= 32 { 0 } else { la[i] << count }
            }))
        }
        XmmAluOp::Psllq => {
            let count = b as u64;
            let la = xmm_u64_lanes(a);
            xmm_from_u64_lanes(std::array::from_fn(|i| {
                if count >= 64 { 0 } else { la[i] << count }
            }))
        }
        XmmAluOp::Psraw => {
            let count = (b as u64).min(15) as u32;
            let la = xmm_u16_lanes(a);
            xmm_from_u16_lanes(std::array::from_fn(|i| ((la[i] as i16) >> count) as u16))
        }
        XmmAluOp::Psrad => {
            let count = (b as u64).min(31) as u32;
            let la = xmm_u32_lanes(a);
            xmm_from_u32_lanes(std::array::from_fn(|i| ((la[i] as i32) >> count) as u32))
        }
    }
}

fn eval_xmm_shift_imm(op: XmmShiftImmOp, a: u128, imm: u8) -> u128 {
    let count = u64::from(imm);
    match op {
        XmmShiftImmOp::Psrlw => eval_xmm_alu(XmmAluOp::Psrlw, a, u128::from(count)),
        XmmShiftImmOp::Psrld => eval_xmm_alu(XmmAluOp::Psrld, a, u128::from(count)),
        XmmShiftImmOp::Psrlq => eval_xmm_alu(XmmAluOp::Psrlq, a, u128::from(count)),
        XmmShiftImmOp::Psllw => eval_xmm_alu(XmmAluOp::Psllw, a, u128::from(count)),
        XmmShiftImmOp::Pslld => eval_xmm_alu(XmmAluOp::Pslld, a, u128::from(count)),
        XmmShiftImmOp::Psllq => eval_xmm_alu(XmmAluOp::Psllq, a, u128::from(count)),
        XmmShiftImmOp::Psraw => eval_xmm_alu(XmmAluOp::Psraw, a, u128::from(count)),
        XmmShiftImmOp::Psrad => eval_xmm_alu(XmmAluOp::Psrad, a, u128::from(count)),
        XmmShiftImmOp::Pslldq => {
            let bytes = u32::from(imm).min(16);
            if bytes >= 16 { 0 } else { a << (bytes * 8) }
        }
        XmmShiftImmOp::Psrldq => {
            let bytes = u32::from(imm).min(16);
            if bytes >= 16 { 0 } else { a >> (bytes * 8) }
        }
    }
}

enum StepNext {
    Direct(BlockId),
    Resolve {
        from: BlockId,
        edge: EdgeSlot,
        next_ip: u32,
    },
    Indirect(u32),
    Smc(u32),
    Returned,
}

fn execute_block(
    block_id: BlockId,
    block: &CompiledBlock,
    state: &mut CpuState,
    memory: &mut Memory<'_>,
) -> Result<StepNext> {
    let revision = memory.code_revision;
    let ops = &block.ops;
    let cold = &block.cold;
    let fast_budget = state
        .steps
        .checked_add(u64::from(block.step_count))
        .is_some_and(|total| total <= STEP_LIMIT);

    let mut index = 0usize;
    if fast_budget && !block.has_mem_write {
        for (i, &op) in ops.iter().enumerate() {
            if let Err(err) = state.exec_micro(op, cold, memory) {
                let at = block.ips[i];
                return Err(err.context(format!("native x86 {at:#x}")));
            }
        }
    } else if fast_budget {
        while index < ops.len() && memory.code_revision == revision {
            let op = ops[index];
            if let Err(err) = state.exec_micro(op, cold, memory) {
                let at = block.ips[index];
                return Err(err.context(format!("native x86 {at:#x}")));
            }
            index += 1;
        }
    } else {
        while index < ops.len() && memory.code_revision == revision {
            state.charge()?;
            let op = ops[index];
            if let Err(err) = state.exec_micro(op, cold, memory) {
                let at = block.ips[index];
                return Err(err.context(format!("native x86 {at:#x}")));
            }
            index += 1;
        }
    }

    if block.has_mem_write && memory.code_revision != revision {
        if fast_budget {
            state.charge_many(index as u64)?;
        }
        let next_ip = block.next_ips[index - 1];
        state.ip = next_ip;
        return Ok(StepNext::Smc(next_ip));
    }

    if fast_budget {
        state.steps += u64::from(block.step_count);
    } else if block.has_terminator_step {
        state.charge()?;
    }

    let term_ip = *block.ips.last().unwrap_or(&state.ip);
    let next = match &block.terminator {
        Terminator::Fallthrough { next_ip, target } => {
            state.ip = *next_ip;
            if *next_ip == RETURN {
                StepNext::Returned
            } else if let Some(id) = *target {
                StepNext::Direct(id)
            } else {
                StepNext::Resolve {
                    from: block_id,
                    edge: EdgeSlot::Primary,
                    next_ip: *next_ip,
                }
            }
        }
        Terminator::JumpDirect { target_ip, target } => {
            state.ip = *target_ip;
            if *target_ip == RETURN {
                StepNext::Returned
            } else if let Some(id) = *target {
                StepNext::Direct(id)
            } else {
                StepNext::Resolve {
                    from: block_id,
                    edge: EdgeSlot::Primary,
                    next_ip: *target_ip,
                }
            }
        }
        Terminator::JumpIndirect { src } => {
            let target_ip = state
                .read_op(memory, *src)
                .with_context(|| format!("native x86 {term_ip:#x}"))?
                as u32;
            state.ip = target_ip;
            if target_ip == RETURN {
                StepNext::Returned
            } else {
                StepNext::Indirect(target_ip)
            }
        }
        Terminator::Branch {
            cond,
            taken_ip,
            fallthrough_ip,
            taken,
            fallthrough,
        } => {
            let take = state.flags.eval_cond(*cond, &state.regs);
            let (next_ip, cached, edge) = if take {
                (*taken_ip, *taken, EdgeSlot::Taken)
            } else {
                (*fallthrough_ip, *fallthrough, EdgeSlot::Fallthrough)
            };
            state.ip = next_ip;
            if next_ip == RETURN {
                StepNext::Returned
            } else if let Some(id) = cached {
                StepNext::Direct(id)
            } else {
                StepNext::Resolve {
                    from: block_id,
                    edge,
                    next_ip,
                }
            }
        }
        Terminator::Loop {
            kind,
            taken_ip,
            fallthrough_ip,
            taken,
            fallthrough,
        } => {
            let ecx = state.regs[RegSlot::ECX.index()].wrapping_sub(1);
            state.regs[RegSlot::ECX.index()] = ecx;
            let take = ecx != 0
                && match kind {
                    LoopKind::Loop => true,
                    LoopKind::Loope => state.flags.zf(),
                    LoopKind::Loopne => !state.flags.zf(),
                };
            let (next_ip, cached, edge) = if take {
                (*taken_ip, *taken, EdgeSlot::Taken)
            } else {
                (*fallthrough_ip, *fallthrough, EdgeSlot::Fallthrough)
            };
            state.ip = next_ip;
            if next_ip == RETURN {
                StepNext::Returned
            } else if let Some(id) = cached {
                StepNext::Direct(id)
            } else {
                StepNext::Resolve {
                    from: block_id,
                    edge,
                    next_ip,
                }
            }
        }
        Terminator::CallDirect {
            target_ip,
            return_ip,
            target,
        } => {
            state
                .push32(memory, *return_ip)
                .with_context(|| format!("native x86 {term_ip:#x}"))?;
            state.ip = *target_ip;
            if memory.code_revision != revision {
                StepNext::Smc(*target_ip)
            } else if *target_ip == RETURN {
                StepNext::Returned
            } else if let Some(id) = *target {
                StepNext::Direct(id)
            } else {
                StepNext::Resolve {
                    from: block_id,
                    edge: EdgeSlot::Primary,
                    next_ip: *target_ip,
                }
            }
        }
        Terminator::CallIndirect { src, return_ip } => {
            let target_ip = state
                .read_op(memory, *src)
                .with_context(|| format!("native x86 {term_ip:#x}"))?
                as u32;
            state
                .push32(memory, *return_ip)
                .with_context(|| format!("native x86 {term_ip:#x}"))?;
            state.ip = target_ip;
            if memory.code_revision != revision {
                StepNext::Smc(target_ip)
            } else if target_ip == RETURN {
                StepNext::Returned
            } else {
                StepNext::Indirect(target_ip)
            }
        }
        Terminator::Ret { pop_bytes } => {
            let target_ip = state
                .pop32(memory)
                .with_context(|| format!("native x86 {term_ip:#x}"))?;
            if *pop_bytes != 0 {
                state.regs[RegSlot::ESP.index()] =
                    state.regs[RegSlot::ESP.index()].wrapping_add(*pop_bytes);
            }
            state.ip = target_ip;
            if target_ip == RETURN {
                StepNext::Returned
            } else {
                StepNext::Indirect(target_ip)
            }
        }
        Terminator::Trap { ip, message } => {
            bail!("native x86 {ip:#x}: {message}");
        }
    };
    Ok(next)
}

impl BinaryVm {
    pub(super) fn emulate_native(&self, address: u32) -> Result<Vec<Write>> {
        self.emulate_native_with_mode(address, true)
    }

    #[cfg(test)]
    fn emulate_native_interpreted(&self, address: u32) -> Result<Vec<Write>> {
        self.emulate_native_with_mode(address, false)
    }

    fn emulate_native_with_mode(&self, address: u32, allow_jit: bool) -> Result<Vec<Write>> {
        let mut scratch = self.x86_scratch.borrow_mut();
        let mut memory = Memory::new(self, &mut scratch);
        let mut state = CpuState::new(address);
        let mut stats = JitStats::default();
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
            memory.write_u32(context + index as u32 * 4, pointer)?;
        }
        state.regs[RegSlot::ESP.index()] = STACK_BASE + STACK_SIZE as u32 - 256;
        memory.write_u32(state.regs[RegSlot::ESP.index()], RETURN)?;
        memory.write_u32(state.regs[RegSlot::ESP.index()] + 4, context)?;

        let mut cache = self.x86_cache.borrow_mut();
        cache.verify_against(&mut memory, &mut stats);
        let mut call_decoded = 0usize;
        let mut code_revision = memory.code_revision;

        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        let mut use_jit = allow_jit;
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        let mut smc_strikes = 0u32;
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let _ = allow_jit;

        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        while use_jit && state.ip != RETURN {
            if state.steps + (MAX_BLOCK_LEN as u64) > STEP_LIMIT {
                use_jit = false;
            } else if let Some(region) =
                cache.get_or_compile_region(state.ip, &mut memory, &mut call_decoded, &mut stats)?
            {
                let steps_before = state.steps;
                let outcome = region.run(&mut state, &mut memory, &mut stats);
                stats.jit_steps += state.steps.saturating_sub(steps_before);
                match outcome {
                    JitOutcome::Returned => {
                        state.ip = RETURN;
                    }
                    JitOutcome::ContinueAt(next_ip) => {
                        state.ip = next_ip;
                    }
                    JitOutcome::Smc(next_ip) => {
                        stats.smc_events += 1;
                        smc_strikes += 1;
                        if memory.code_revision != code_revision {
                            cache.clear(&mut stats);
                            memory.clear_executable();
                            call_decoded = 0;
                            code_revision = memory.code_revision;
                        }
                        if smc_strikes >= SMC_JIT_BACKOFF_THRESHOLD {
                            stats.jit_backoff_triggered = true;
                            use_jit = false;
                        }
                        state.ip = next_ip;
                    }
                    JitOutcome::StepLimit(next_ip) => {
                        state.ip = next_ip;
                        use_jit = false;
                    }
                    JitOutcome::Error(err) => return Err(err),
                }
            } else {
                use_jit = false;
            }
        }

        let interp_steps_before = state.steps;
        let mut current = if state.ip == RETURN {
            None
        } else {
            Some(cache.get_or_compile(state.ip, &mut memory, &mut call_decoded, &mut stats)?)
        };

        while let Some(block_id) = current {
            let mut next = StepNext::Direct(block_id);
            {
                let blocks = &cache.blocks;
                while let StepNext::Direct(id) = next {
                    next = execute_block(id, &blocks[id.0 as usize], &mut state, &mut memory)?;
                }
            }
            current = match next {
                StepNext::Direct(next_id) => Some(next_id),
                StepNext::Resolve {
                    from,
                    edge,
                    next_ip,
                } => {
                    let next_id = cache.get_or_compile(
                        next_ip,
                        &mut memory,
                        &mut call_decoded,
                        &mut stats,
                    )?;
                    cache.patch_edge(from, edge, next_id);
                    Some(next_id)
                }
                StepNext::Indirect(next_ip) => Some(cache.get_or_compile(
                    next_ip,
                    &mut memory,
                    &mut call_decoded,
                    &mut stats,
                )?),
                StepNext::Smc(next_ip) => {
                    stats.smc_events += 1;
                    if memory.code_revision != code_revision {
                        cache.clear(&mut stats);
                        memory.clear_executable();
                        call_decoded = 0;
                        code_revision = memory.code_revision;
                    }
                    if next_ip == RETURN {
                        None
                    } else {
                        Some(cache.get_or_compile(
                            next_ip,
                            &mut memory,
                            &mut call_decoded,
                            &mut stats,
                        )?)
                    }
                }
                StepNext::Returned => None,
            };
        }
        stats.interpreter_steps = state.steps.saturating_sub(interp_steps_before);
        stats.cow_bytes_copied = memory.cow_bytes_copied;
        let (writes, commit_bytes) = memory.finish()?;
        stats.commit_bytes_written = commit_bytes;
        audit_jit_stats(address, &stats);
        cache.last_stats = stats;
        Ok(writes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ir::SimdOp;

    #[test]
    fn lazy_flags_match_materialized_across_all_conditions() {
        let all_conds = [
            Cond::E,
            Cond::Ne,
            Cond::A,
            Cond::Ae,
            Cond::B,
            Cond::Be,
            Cond::G,
            Cond::Ge,
            Cond::L,
            Cond::Le,
            Cond::O,
            Cond::No,
            Cond::S,
            Cond::Ns,
            Cond::P,
            Cond::Np,
        ];
        let regs = [0u32; 9];
        let samples = [
            0u32,
            1,
            2,
            0x7f,
            0x80,
            0xff,
            0x7fff,
            0x8000,
            0xffff,
            0x7fff_ffff,
            0x8000_0000,
            0xffff_ffff,
        ];
        for width in [IntWidth::Byte, IntWidth::Word, IntWidth::Dword] {
            let m = width.mask32();
            for &a_raw in &samples {
                let a = a_raw & m;
                for &b_raw in &samples {
                    let b = b_raw & m;
                    let states = [
                        FlagState::Add {
                            a,
                            b,
                            res: a.wrapping_add(b) & m,
                            width,
                        },
                        FlagState::Sub {
                            a,
                            b,
                            res: a.wrapping_sub(b) & m,
                            width,
                        },
                        FlagState::Inc {
                            a,
                            res: a.wrapping_add(1) & m,
                            width,
                            cf: (b & 1) != 0,
                        },
                        FlagState::Dec {
                            a,
                            res: a.wrapping_sub(1) & m,
                            width,
                            cf: (b & 1) != 0,
                        },
                        FlagState::Logic { res: a & b, width },
                    ];
                    for state in states {
                        let materialized = FlagState::Materialized(state.materialize());
                        for cond in all_conds {
                            assert_eq!(
                                state.eval_cond(cond, &regs),
                                materialized.eval_cond(cond, &regs),
                                "mismatch for {state:?} cond={cond:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn simd_backend_matches_scalar_reference() {
        let ops = [
            SimdOp::Pxor,
            SimdOp::Por,
            SimdOp::Pand,
            SimdOp::Pandn,
            SimdOp::Paddb,
            SimdOp::Paddw,
            SimdOp::Paddd,
            SimdOp::Psubb,
            SimdOp::Psubw,
            SimdOp::Psubd,
            SimdOp::Pmullw,
            SimdOp::Pmulhw,
            SimdOp::Pmulhuw,
            SimdOp::Pmaddwd,
            SimdOp::Pcmpeqb,
            SimdOp::Pcmpgtw,
            SimdOp::Punpcklbw,
            SimdOp::Punpcklwd,
            SimdOp::Punpckldq,
            SimdOp::Punpckhbw,
            SimdOp::Punpckhwd,
            SimdOp::Punpckhdq,
            SimdOp::Packuswb,
            SimdOp::Packsswb,
            SimdOp::Packssdw,
            SimdOp::Psrlw,
            SimdOp::Psrld,
            SimdOp::Psrlq,
            SimdOp::Psllw,
            SimdOp::Pslld,
            SimdOp::Psllq,
            SimdOp::Psraw,
            SimdOp::Psrad,
        ];
        let vals = [
            0u64,
            1,
            7,
            15,
            16,
            31,
            32,
            63,
            64,
            255,
            0x0123_4567_89ab_cdef,
            0x8000_7fff_ffff_0001,
            0xffff_ffff_ffff_ffff,
        ];
        for op in ops {
            for &a in &vals {
                for &b in &vals {
                    assert_eq!(
                        simd::evaluate(op, a, b),
                        simd::scalar(op, a, b),
                        "SIMD mismatch for {op:?} a={a:#x} b={b:#x}"
                    );
                }
            }
        }
    }

    #[test]
    fn executes_mmx_pixel_blend_kernel_and_reuses_cache() {
        // 32-bit x86 MMX alpha-blend kernel:
        // Context at [esp+4]: dword[4] points to bank 8 args = [dst, src, table, count]
        // Loop: blends 4-byte pixel from [esi] with [edi] via MMX, writes to [edi], advances esi/edi.
        #[rustfmt::skip]
        let code: Vec<u8> = vec![
            0x55,                         // push ebp
            0x89, 0xe5,                   // mov ebp, esp
            0x53,                         // push ebx
            0x56,                         // push esi
            0x57,                         // push edi
            0x8b, 0x45, 0x08,             // mov eax, [ebp+8]    ; context
            0x8b, 0x40, 0x10,             // mov eax, [eax+16]   ; args (bank 8)
            0x8b, 0x38,                   // mov edi, [eax]      ; dst
            0x8b, 0x70, 0x04,             // mov esi, [eax+4]    ; src
            0x8b, 0x58, 0x08,             // mov ebx, [eax+8]    ; weight table (qword)
            0x8b, 0x48, 0x0c,             // mov ecx, [eax+12]   ; pixel count
            0x0f, 0xef, 0xff,             // pxor mm7, mm7
            0x0f, 0x6f, 0x33,             // movq mm6, [ebx]     ; 4x u16 weight (e.g. 128)
            // loop_top (offset 28):
            0x0f, 0x6e, 0x06,             // movd mm0, [esi]
            0x0f, 0x6e, 0x0f,             // movd mm1, [edi]
            0x0f, 0x60, 0xc7,             // punpcklbw mm0, mm7
            0x0f, 0x60, 0xcf,             // punpcklbw mm1, mm7
            0x0f, 0xd5, 0xc6,             // pmullw mm0, mm6
            0x0f, 0xd5, 0xce,             // pmullw mm1, mm6
            0x0f, 0xfd, 0xc1,             // paddw mm0, mm1
            0x0f, 0x71, 0xd0, 0x08,       // psrlw mm0, 8
            0x0f, 0x67, 0xc7,             // packuswb mm0, mm7
            0x0f, 0x7e, 0x07,             // movd [edi], mm0
            0x83, 0xc6, 0x04,             // add esi, 4
            0x83, 0xc7, 0x04,             // add edi, 4
            0x49,                         // dec ecx
            0x75, 0xd8,                   // jnz loop_top (-40)
            0x0f, 0x77,                   // emms
            0x5f,                         // pop edi
            0x5e,                         // pop esi
            0x5b,                         // pop ebx
            0x5d,                         // pop ebp
            0xc3,                         // ret
        ];

        let mut vm = BinaryVm::new("mmx-blend.scn", code).unwrap();
        let (src, dst, table) = (0x2000_0000u32, 0x2100_0000u32, 0x2200_0000u32);
        let pixels = 1024usize;
        let src_bytes: Vec<u8> = (0..pixels * 4).map(|i| ((i * 37) & 0xff) as u8).collect();
        let dst_init: Vec<u8> = (0..pixels * 4)
            .map(|i| ((i * 19 + 7) & 0xff) as u8)
            .collect();
        let weight_bytes: Vec<u8> = [128u16; 4].into_iter().flat_map(u16::to_le_bytes).collect();
        vm.allocations.insert(src, src_bytes.clone());
        vm.allocations.insert(dst, dst_init.clone());
        vm.allocations.insert(table, weight_bytes);
        vm.sp = 0;
        vm.banks.get_mut(&8).unwrap()[..4].copy_from_slice(&[dst, src, table, pixels as u32]);

        // Compare JIT vs Interpreter on the same kernel.
        let interp_writes = vm.emulate_native_interpreted(0x1000_0000).unwrap();
        let jit_writes = vm.emulate_native(0x1000_0000).unwrap();
        assert_eq!(jit_writes.len(), 1);
        assert_eq!(interp_writes.len(), 1);
        let extract = |ws: Vec<Write>| -> Vec<u8> {
            ws.into_iter()
                .flat_map(|w| match w {
                    Write::Memory(_, b) | Write::Flags(_, b) => b,
                })
                .collect()
        };
        assert_eq!(extract(jit_writes), extract(interp_writes));
        for w in vm.emulate_native(0x1000_0000).unwrap() {
            w.apply(&mut vm);
        }
        let expected: Vec<u8> = src_bytes
            .iter()
            .zip(dst_init.iter())
            .map(|(&s, &d)| (((u32::from(s) * 128 + u32::from(d) * 128) >> 8) & 0xff) as u8)
            .collect();
        assert_eq!(vm.allocations[&dst], expected);

        // Second call reuses the verified persistent cache without recompiling.
        let cached_blocks = vm.x86_cache.borrow().blocks.len();
        assert!(cached_blocks > 0);
        vm.allocations.insert(dst, dst_init);
        let writes2 = vm.emulate_native(0x1000_0000).unwrap();
        for w in writes2 {
            w.apply(&mut vm);
        }
        assert_eq!(vm.allocations[&dst], expected);
        assert_eq!(vm.x86_cache.borrow().blocks.len(), cached_blocks);
    }

    #[test]
    fn rep_movsb_and_stosd_fast_path_and_overlap() {
        // rep stosd fills 16 dwords, then rep movsd copies them to another buffer.
        #[rustfmt::skip]
        let code: Vec<u8> = vec![
            0x57,                   // push edi
            0x56,                   // push esi
            0x8b, 0x44, 0x24, 0x0c, // mov eax, [esp+12] ; context
            0x8b, 0x50, 0x10,       // mov edx, [eax+16] ; args
            0x8b, 0x3a,             // mov edi, [edx]    ; buf_a
            0x8b, 0x42, 0x08,       // mov eax, [edx+8]  ; pattern
            0xb9, 0x10, 0x00, 0x00, 0x00, // mov ecx, 16
            0xfc,                   // cld
            0xf3, 0xab,             // rep stosd
            0x8b, 0x32,             // mov esi, [edx]    ; buf_a
            0x8b, 0x7a, 0x04,       // mov edi, [edx+4]  ; buf_b
            0xb9, 0x10, 0x00, 0x00, 0x00, // mov ecx, 16
            0xf3, 0xa5,             // rep movsd
            0x5e,                   // pop esi
            0x5f,                   // pop edi
            0xc3,                   // ret
        ];
        let mut vm = BinaryVm::new("rep.scn", code).unwrap();
        let (buf_a, buf_b) = (0x2000_0000u32, 0x2100_0000u32);
        vm.allocations.insert(buf_a, vec![0; 64]);
        vm.allocations.insert(buf_b, vec![0; 64]);
        vm.sp = 0;
        let pattern = 0xdead_beefu32;
        vm.banks.get_mut(&8).unwrap()[..3].copy_from_slice(&[buf_a, buf_b, pattern]);
        for w in vm.emulate_native(0x1000_0000).unwrap() {
            w.apply(&mut vm);
        }
        let expected: Vec<u8> = [pattern; 16]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        assert_eq!(vm.allocations[&buf_a], expected);
        assert_eq!(vm.allocations[&buf_b], expected);
    }

    #[test]
    fn self_modifying_code_invalidates_block_mid_execution() {
        // Modifies the immediate byte of the following `mov eax, 0x11111111` to `0x22`
        // and stores eax to [edi].
        #[rustfmt::skip]
        let code: Vec<u8> = vec![
            0x8b, 0x44, 0x24, 0x04,       // mov eax, [esp+4]   ; context
            0x8b, 0x40, 0x10,             // mov eax, [eax+16]  ; args
            0x8b, 0x00,                   // mov eax, [eax]     ; dst
            0xc6, 0x05, 0x11, 0x00, 0x00, 0x10, 0x22, // mov byte ptr [0x10000011], 0x22
            0xba, 0x11, 0x00, 0x00, 0x00, // mov edx, 0x11      ; immediate byte at 0x10000011
            0x89, 0x10,                   // mov [eax], edx
            0xc3,                         // ret
        ];
        let mut vm = BinaryVm::new("smc.scn", code).unwrap();
        let dst = 0x2000_0000u32;
        vm.allocations.insert(dst, vec![0; 4]);
        vm.sp = 0;
        vm.banks.get_mut(&8).unwrap()[0] = dst;
        for w in vm.emulate_native(0x1000_0000).unwrap() {
            w.apply(&mut vm);
        }
        assert_eq!(
            u32::from_le_bytes(vm.allocations[&dst][..4].try_into().unwrap()),
            0x22
        );
    }

    #[test]
    fn same_segment_scratch_buffer_adjacent_to_ret_triggers_no_smc() {
        // Mirrors CHIPPANA's SSE2 blur routine: a scratch buffer starts at the
        // very next byte after `ret` (same segment and same 4 KiB page) and spans
        // across multiple pages.
        #[rustfmt::skip]
        let mut code: Vec<u8> = vec![
            0xe8, 0x00, 0x00, 0x00, 0x00, // 00: call +0
            0x5b,                         // 05: pop ebx            ; ebx = 0x10000005
            0x83, 0xc3, 0x13,             // 06: add ebx, 0x13      ; ebx = 0x10000018 (byte right after ret!)
            0xb9, 0x00, 0x08, 0x00, 0x00, // 09: mov ecx, 2048      ; 2048 dwords = 8 KiB
            // loop @ 0x0e:
            0x89, 0x0b,                   // 0e: mov [ebx], ecx
            0x83, 0xc3, 0x04,             // 10: add ebx, 4
            0x49,                         // 13: dec ecx
            0x75, 0xf8,                   // 14: jne -8 (-> 0x0e)
            0xc3,                         // 16: ret                ; 1 byte @ 0x16..0x17
            0x90,                         // 17: padding unused byte
        ];
        // Scratch buffer right at offset 0x18 (and test offset 0x17 directly too):
        code.pop(); // remove padding so scratch buffer starts at 0x17 immediately after `ret`!
        code[8] = 0x12; // 0x05 + 0x12 = 0x17 (zero-byte gap after `ret` at 0x16!)
        let scratch_off = code.len();
        assert_eq!(scratch_off, 0x17);
        code.resize(scratch_off + 2048 * 4, 0);

        let mut vm = BinaryVm::new("scratch_in_script.scn", code.clone()).unwrap();
        let jit_writes = vm.emulate_native(0x1000_0000).unwrap();
        for w in jit_writes {
            w.apply(&mut vm);
        }
        assert!(
            !vm.x86_cache.borrow().blocks.is_empty(),
            "cache must remain populated without false SMC clears"
        );
        // Verify exact written buffer matches interpreted run.
        let mut vm_interp = BinaryVm::new("scratch_in_script.scn", code).unwrap();
        for w in vm_interp.emulate_native_interpreted(0x1000_0000).unwrap() {
            w.apply(&mut vm_interp);
        }
        assert_eq!(vm.data, vm_interp.data);
        assert_eq!(
            u32::from_le_bytes(vm.data[scratch_off..scratch_off + 4].try_into().unwrap()),
            2048
        );
        assert_eq!(
            u32::from_le_bytes(
                vm.data[scratch_off + 8188..scratch_off + 8192]
                    .try_into()
                    .unwrap()
            ),
            1
        );
    }

    #[test]
    #[ignore]
    fn bench_mmx_pixel_blend_640x480() {
        #[rustfmt::skip]
        let code: Vec<u8> = vec![
            0x55, 0x89, 0xe5, 0x53, 0x56, 0x57,
            0x8b, 0x45, 0x08, 0x8b, 0x40, 0x10,
            0x8b, 0x38, 0x8b, 0x70, 0x04, 0x8b, 0x58, 0x08, 0x8b, 0x48, 0x0c,
            0x0f, 0xef, 0xff, 0x0f, 0x6f, 0x33,
            0x0f, 0x6e, 0x06, 0x0f, 0x6e, 0x0f,
            0x0f, 0x60, 0xc7, 0x0f, 0x60, 0xcf,
            0x0f, 0xd5, 0xc6, 0x0f, 0xd5, 0xce,
            0x0f, 0xfd, 0xc1, 0x0f, 0x71, 0xd0, 0x08,
            0x0f, 0x67, 0xc7, 0x0f, 0x7e, 0x07,
            0x83, 0xc6, 0x04, 0x83, 0xc7, 0x04,
            0x49, 0x75, 0xd8,
            0x0f, 0x77, 0x5f, 0x5e, 0x5b, 0x5d, 0xc3,
        ];
        let mut vm = BinaryVm::new("bench.scn", code).unwrap();
        let (src, dst, table) = (0x2000_0000u32, 0x2100_0000u32, 0x2200_0000u32);
        let pixels = 640usize * 480;
        vm.allocations.insert(src, vec![0x5a; pixels * 4]);
        vm.allocations.insert(dst, vec![0xa5; pixels * 4]);
        vm.allocations.insert(
            table,
            [128u16; 4].into_iter().flat_map(u16::to_le_bytes).collect(),
        );
        vm.sp = 0;
        vm.banks.get_mut(&8).unwrap()[..4].copy_from_slice(&[dst, src, table, pixels as u32]);

        // Warmup + 10 frames
        let _ = vm.emulate_native(0x1000_0000).unwrap();
        let frames = 10u32;
        let started = std::time::Instant::now();
        for _ in 0..frames {
            let writes = vm.emulate_native(0x1000_0000).unwrap();
            for w in writes {
                w.apply(&mut vm);
            }
        }
        let elapsed = started.elapsed();
        let per_frame_ms = elapsed.as_secs_f64() * 1000.0 / f64::from(frames);
        let total_insns = (pixels as f64) * 14.0 * f64::from(frames);
        let mips = total_insns / elapsed.as_secs_f64() / 1e6;
        eprintln!("640x480 MMX blend (JIT): {per_frame_ms:.2} ms/frame ({mips:.1} MIPS)");

        // Also compare interpreter speed on the exact same workload.
        let started_interp = std::time::Instant::now();
        for _ in 0..frames {
            let writes = vm.emulate_native_interpreted(0x1000_0000).unwrap();
            for w in writes {
                w.apply(&mut vm);
            }
        }
        let elapsed_interp = started_interp.elapsed();
        let interp_ms = elapsed_interp.as_secs_f64() * 1000.0 / f64::from(frames);
        let interp_mips = total_insns / elapsed_interp.as_secs_f64() / 1e6;
        eprintln!(
            "640x480 MMX blend (Interp): {interp_ms:.2} ms/frame ({interp_mips:.1} MIPS) -> JIT speedup: {:.1}x",
            interp_ms / per_frame_ms
        );
    }

    #[test]
    fn jit_matches_interpreter_on_memory_rmw_and_calls() {
        // Exercises add [esp+...], reg; sub [esp+...], reg; dec dword ptr [esp+...];
        // call rel32 / ret; conditional branches; and compares JIT vs interpreter bit-for-bit.
        #[rustfmt::skip]
        let code: Vec<u8> = vec![
            0x55,                         // push ebp
            0x89, 0xe5,                   // mov ebp, esp
            0x83, 0xec, 0x10,             // sub esp, 16
            0x8b, 0x45, 0x08,             // mov eax, [ebp+8]    ; context
            0x8b, 0x40, 0x10,             // mov eax, [eax+16]   ; args
            0x8b, 0x10,                   // mov edx, [eax]      ; dst
            0xc7, 0x44, 0x24, 0x00, 0x00, 0x00, 0x00, 0x00, // mov dword ptr [esp+0], 0 (acc)
            0xc7, 0x44, 0x24, 0x04, 0x0a, 0x00, 0x00, 0x00, // mov dword ptr [esp+4], 10 (cnt)
            // loop_top (offset 29):
            0x8b, 0x4c, 0x24, 0x04,       // mov ecx, [esp+4]
            0xe8, 0x10, 0x00, 0x00, 0x00, // call add_double (+16 -> offset 54)
            0x01, 0x44, 0x24, 0x00,       // add [esp+0], eax
            0xff, 0x4c, 0x24, 0x04,       // dec dword ptr [esp+4]
            0x75, 0xed,                   // jnz loop_top (-19 -> offset 29)
            0x8b, 0x44, 0x24, 0x00,       // mov eax, [esp+0]
            0x89, 0x02,                   // mov [edx], eax
            0xc9,                         // leave
            0xc3,                         // ret
            // add_double (offset 54? check below!)
        ];
        // Compute exact call offset cleanly:
        let mut program = code;
        let call_patch = 35; // offset of rel32 inside `e8 xx xx xx xx`
        let target = program.len();
        let rel = (target as isize - (call_patch + 4) as isize) as i32;
        program[call_patch..call_patch + 4].copy_from_slice(&rel.to_le_bytes());
        // add_double: eax = ecx * 2 + 1; ret
        program.extend_from_slice(&[
            0x8d, 0x44, 0x09, 0x01, // lea eax, [ecx + ecx + 1]
            0xc3, // ret
        ]);

        let mut vm = BinaryVm::new("rmw-call.scn", program).unwrap();
        let dst = 0x2000_0000u32;
        vm.allocations.insert(dst, vec![0; 4]);
        vm.sp = 0;
        vm.banks.get_mut(&8).unwrap()[0] = dst;

        let interp = vm.emulate_native_interpreted(0x1000_0000).unwrap();
        let jit = vm.emulate_native(0x1000_0000).unwrap();
        let bytes_of = |ws: Vec<Write>| -> Vec<u8> {
            ws.into_iter()
                .flat_map(|w| match w {
                    Write::Memory(_, b) | Write::Flags(_, b) => b,
                })
                .collect()
        };
        let interp_bytes = bytes_of(interp);
        let jit_bytes = bytes_of(jit);
        assert_eq!(jit_bytes, interp_bytes);
        // sum_{k=1..=10} (2*k + 1) = 2*55 + 10 = 120
        assert_eq!(u32::from_le_bytes(jit_bytes[..4].try_into().unwrap()), 120);
    }

    #[test]
    fn jit_matches_interpreter_on_sib_ebp_esi_disp_mmx() {
        // Exercises `movd mm2, [ebp + esi]` and `movd mm1, [ebp + esi + 4]`
        // (R13 base + R14 index + disp in dynasm x64) plus MMX unpack/add/shift/pack.
        #[rustfmt::skip]
        let code: Vec<u8> = vec![
            0x9c, 0x60,                         // pushfd; pushad
            0x8b, 0x6c, 0x24, 0x28,             // mov ebp, [esp+0x28]
            0x8b, 0x5d, 0x10,                   // mov ebx, [ebp+0x10] ; args
            0x8b, 0x3b,                         // mov edi, [ebx]      ; dst
            0x8b, 0x73, 0x04,                   // mov esi, [ebx+4]    ; src
            0x8b, 0x6b, 0x08,                   // mov ebp, [ebx+8]    ; pitch
            0x8b, 0x4b, 0x0c,                   // mov ecx, [ebx+12]   ; count
            0x0f, 0xef, 0xff,                   // pxor mm7, mm7
            // loop_top:
            0x0f, 0x6e, 0x06,                   // movd mm0, [esi]
            0x0f, 0x6e, 0x4e, 0x04,             // movd mm1, [esi+4]
            0x0f, 0x60, 0xc7,                   // punpcklbw mm0, mm7
            0x0f, 0x60, 0xcf,                   // punpcklbw mm1, mm7
            0x0f, 0x6e, 0x54, 0x35, 0x00,       // movd mm2, [ebp+esi+0]
            0x0f, 0x60, 0xd7,                   // punpcklbw mm2, mm7
            0x0f, 0xfd, 0xc1,                   // paddw mm0, mm1
            0x0f, 0x6e, 0x4c, 0x35, 0x04,       // movd mm1, [ebp+esi+4]
            0x0f, 0x60, 0xcf,                   // punpcklbw mm1, mm7
            0x0f, 0xfd, 0xc2,                   // paddw mm0, mm2
            0x0f, 0xfd, 0xc1,                   // paddw mm0, mm1
            0x0f, 0x71, 0xd0, 0x02,             // psrlw mm0, 2
            0x0f, 0x67, 0xc7,                   // packuswb mm0, mm7
            0x0f, 0x7e, 0x07,                   // movd [edi], mm0
            0x83, 0xc6, 0x04,                   // add esi, 4
            0x83, 0xc7, 0x04,                   // add edi, 4
            0x49,                               // dec ecx
            0x75, 0xc7,                         // jne loop_top (-57)
            0x0f, 0x77,                         // emms
            0x61, 0x9d,                         // popad; popfd
            0xc2, 0x04, 0x00,                   // ret 4
        ];
        let mut vm = BinaryVm::new("sib-mmx.scn", code).unwrap();
        let (src, dst) = (0x2000_0000u32, 0x2100_0000u32);
        let pitch = 64u32;
        let src_bytes: Vec<u8> = (0..(pitch * 2))
            .map(|i| (i.wrapping_mul(37) & 0xff) as u8)
            .collect();
        vm.allocations.insert(src, src_bytes);
        vm.allocations.insert(dst, vec![0; 64]);
        vm.sp = 0;
        vm.banks.get_mut(&8).unwrap()[..4].copy_from_slice(&[dst, src, pitch, 8]);

        let interp = vm.emulate_native_interpreted(0x1000_0000).unwrap();
        let jit = vm.emulate_native(0x1000_0000).unwrap();
        for w in interp {
            w.apply(&mut vm);
        }
        let dst_interp = vm.allocations[&dst].clone();
        vm.allocations.get_mut(&dst).unwrap().fill(0);
        for w in jit {
            w.apply(&mut vm);
        }
        let dst_jit = vm.allocations[&dst].clone();
        assert_eq!(dst_jit, dst_interp);
    }

    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    #[test]
    fn aarch64_jit_assembles_mmx_rmw_sib_and_branches_cleanly() {
        // Exercises AArch64 dynasm codegen across ALU, RMW, calls, branches,
        // SIB addressing, and MMX/NEON SIMD ops (even when tested on an x86_64 host).
        #[rustfmt::skip]
        let code: Vec<u8> = vec![
            0x55, 0x89, 0xe5,                   // push ebp; mov ebp, esp
            0x0f, 0xef, 0xff,                   // pxor mm7, mm7
            0x0f, 0x6e, 0x06,                   // movd mm0, [esi]
            0x0f, 0x6e, 0x4c, 0x35, 0x04,       // movd mm1, [ebp+esi+4]
            0x0f, 0x60, 0xc7,                   // punpcklbw mm0, mm7
            0x0f, 0xd5, 0xc1,                   // pmullw mm0, mm1
            0x0f, 0xfd, 0xc1,                   // paddw mm0, mm1
            0x0f, 0x71, 0xd0, 0x08,             // psrlw mm0, 8
            0x0f, 0x67, 0xc7,                   // packuswb mm0, mm7
            0x0f, 0x7e, 0x07,                   // movd [edi], mm0
            0x01, 0x44, 0x24, 0x00,             // add [esp], eax
            0xff, 0x4c, 0x24, 0x04,             // dec dword ptr [esp+4]
            0x75, 0xd9,                         // jne loop_top
            0xc9, 0xc3,                         // leave; ret
        ];
        let code_len = code.len();
        let vm = BinaryVm::new("a64-smoke.scn", code).unwrap();
        let mut scratch = MemoryScratch::default();
        let mut memory = Memory::new(&vm, &mut scratch);
        let mut cache = CodeCache::default();
        let mut decoded = 0usize;
        let mut stats = JitStats::default();
        let b0 = cache
            .get_or_compile(0x1000_0000, &mut memory, &mut decoded, &mut stats)
            .unwrap();
        let b1 = cache
            .get_or_compile(0x1000_0000 + 3, &mut memory, &mut decoded, &mut stats)
            .unwrap();
        let b2_ip = 0x1000_0000 + (code_len - 2) as u32;
        let b2 = cache
            .get_or_compile(b2_ip, &mut memory, &mut decoded, &mut stats)
            .unwrap();
        let region = jit_aarch64::compile_region(
            &[(0x1000_0000, b0), (0x1000_0003, b1), (b2_ip, b2)],
            &cache.blocks,
        )
        .unwrap();
        // `leave` in b2 lowers to a ColdOp, proving both hot and cold AArch64 paths assembled.
        assert!(!region.cold_ops.is_empty());
    }

    #[test]
    fn jit_matches_interpreter_on_xmm_integer_and_float_ops() {
        // Exercises SSE/SSE2 128-bit moves, movd, movq, integer ALU/unpack/pack/compare/madd/shifts,
        // byte shifts, and float ops/conversions, comparing JIT vs interpreter bit-for-bit.
        #[rustfmt::skip]
        let code: Vec<u8> = vec![
            0x55,                         // push ebp
            0x89, 0xe5,                   // mov ebp, esp
            0x53,                         // push ebx
            0x56,                         // push esi
            0x57,                         // push edi
            0x8b, 0x45, 0x08,             // mov eax, [ebp+8]    ; context
            0x8b, 0x40, 0x10,             // mov eax, [eax+16]   ; args
            0x8b, 0x38,                   // mov edi, [eax]      ; dst
            0x8b, 0x70, 0x04,             // mov esi, [eax+4]    ; src
            0x8b, 0x58, 0x08,             // mov ebx, [eax+8]    ; floats
            // Part 1: 128-bit integer ops + memory source + byte/bit shifts
            0x66, 0x0f, 0xef, 0xff,       // pxor xmm7, xmm7
            0xf3, 0x0f, 0x6f, 0x06,       // movdqu xmm0, [esi]
            0xf3, 0x0f, 0x6f, 0x4e, 0x10, // movdqu xmm1, [esi+16]
            0x66, 0x0f, 0x6f, 0xd0,       // movdqa xmm2, xmm0
            0x66, 0x0f, 0x60, 0xc7,       // punpcklbw xmm0, xmm7
            0x66, 0x0f, 0x68, 0xd7,       // punpckhbw xmm2, xmm7
            0x66, 0x0f, 0x60, 0xcf,       // punpcklbw xmm1, xmm7
            0x66, 0x0f, 0xfd, 0xc1,       // paddw xmm0, xmm1
            0x66, 0x0f, 0xd5, 0xc2,       // pmullw xmm0, xmm2
            0x66, 0x0f, 0xe5, 0xd1,       // pmulhw xmm2, xmm1
            0x66, 0x0f, 0xe4, 0xd2,       // pmulhuw xmm2, xmm2
            0x66, 0x0f, 0xf5, 0xc2,       // pmaddwd xmm0, xmm2
            0x66, 0x0f, 0x72, 0xe0, 0x04, // psrad xmm0, 4
            0x66, 0x0f, 0x6b, 0xc2,       // packssdw xmm0, xmm2
            0x66, 0x0f, 0x67, 0xc7,       // packuswb xmm0, xmm7
            0x66, 0x0f, 0x74, 0x06,       // pcmpeqb xmm0, [esi]
            0x66, 0x0f, 0x65, 0xc1,       // pcmpgtw xmm0, xmm1
            0x66, 0x0f, 0x73, 0xf8, 0x03, // pslldq xmm0, 3
            0x66, 0x0f, 0x73, 0xd8, 0x01, // psrldq xmm0, 1
            0xf3, 0x0f, 0x7f, 0x07,       // movdqu [edi], xmm0
            // Part 2: movd / movq / reg-count shift
            0xb9, 0x03, 0x00, 0x00, 0x00, // mov ecx, 3
            0x66, 0x0f, 0x6e, 0xd9,       // movd xmm3, ecx
            0xf3, 0x0f, 0x7e, 0x26,       // movq xmm4, [esi]
            0x66, 0x0f, 0xd1, 0xe3,       // psrlw xmm4, xmm3
            0x66, 0x0f, 0xd6, 0x67, 0x10, // movq [edi+16], xmm4
            0x66, 0x0f, 0x7e, 0xe2,       // movd edx, xmm4
            0x89, 0x57, 0x18,             // mov [edi+24], edx
            // Part 3: float ops & conversions (including negative / fractional values)
            0x0f, 0x10, 0x03,             // movups xmm0, [ebx]
            0x0f, 0x10, 0x4b, 0x10,       // movups xmm1, [ebx+16]
            0x0f, 0x58, 0xc1,             // addps xmm0, xmm1
            0x0f, 0x59, 0xc1,             // mulps xmm0, xmm1
            0x0f, 0x5c, 0x03,             // subps xmm0, [ebx]
            0x0f, 0x5e, 0xc1,             // divps xmm0, xmm1
            0x66, 0x0f, 0x5b, 0xc8,       // cvtps2dq xmm1, xmm0
            0xf3, 0x0f, 0x5b, 0xd0,       // cvttps2dq xmm2, xmm0
            0x0f, 0x5b, 0xd9,             // cvtdq2ps xmm3, xmm1
            0x0f, 0x11, 0x4f, 0x20,       // movups [edi+32], xmm1
            0x0f, 0x11, 0x57, 0x30,       // movups [edi+48], xmm2
            0x0f, 0x11, 0x5f, 0x40,       // movups [edi+64], xmm3
            0x5f, 0x5e, 0x5b, 0x5d, 0xc3, // pop edi; pop esi; pop ebx; pop ebp; ret
        ];

        let mut vm = BinaryVm::new("xmm-ops.scn", code).unwrap();
        let (src, dst, floats) = (0x2000_0000u32, 0x2100_0000u32, 0x2200_0000u32);
        let src_bytes: Vec<u8> = (0..32u8)
            .map(|i| i.wrapping_mul(29).wrapping_add(5))
            .collect();
        let float_vals: [f32; 8] = [1.5, -2.75, 100.25, -0.5, 2.0, -4.0, 0.5, 8.0];
        let float_bytes: Vec<u8> = float_vals.into_iter().flat_map(f32::to_le_bytes).collect();
        vm.allocations.insert(src, src_bytes);
        vm.allocations.insert(dst, vec![0; 80]);
        vm.allocations.insert(floats, float_bytes);
        vm.sp = 0;
        vm.banks.get_mut(&8).unwrap()[..3].copy_from_slice(&[dst, src, floats]);

        let interp = vm.emulate_native_interpreted(0x1000_0000).unwrap();
        let jit = vm.emulate_native(0x1000_0000).unwrap();
        for w in interp {
            w.apply(&mut vm);
        }
        let dst_interp = vm.allocations[&dst].clone();
        vm.allocations.get_mut(&dst).unwrap().fill(0);
        for w in jit {
            w.apply(&mut vm);
        }
        let dst_jit = vm.allocations[&dst].clone();
        assert_eq!(dst_jit, dst_interp);
        // Verify the region used ZERO cold ops (everything ran natively in JIT!).
        assert!(
            vm.x86_cache
                .borrow()
                .blocks
                .iter()
                .all(|b| b.cold.is_empty())
        );
    }

    #[test]
    fn jit_matches_interpreter_on_mixed_mmx_and_xmm_region() {
        // Exercises VectorMap::XmmInRegsMmxInMem (x86-64) and simultaneous D8..D15 + Q16..Q23 (AArch64),
        // plus newly promoted SimdOp::{Pmaddwd, Pcmpeqb, Pcmpgtw} on MMX.
        #[rustfmt::skip]
        let code: Vec<u8> = vec![
            0x8b, 0x44, 0x24, 0x04,       // mov eax, [esp+4]   ; context
            0x8b, 0x40, 0x10,             // mov eax, [eax+16]  ; args
            0x8b, 0x10,                   // mov edx, [eax]     ; dst
            0x8b, 0x48, 0x04,             // mov ecx, [eax+4]   ; src
            // MMX ops
            0x0f, 0x6f, 0x01,             // movq mm0, [ecx]
            0x0f, 0x6f, 0x49, 0x08,       // movq mm1, [ecx+8]
            0x0f, 0xf5, 0xc1,             // pmaddwd mm0, mm1
            0x0f, 0x74, 0xc9,             // pcmpeqb mm1, mm1
            0x0f, 0x65, 0xc1,             // pcmpgtw mm0, mm1
            0x0f, 0x7f, 0x02,             // movq [edx], mm0
            // XMM ops in the same block
            0xf3, 0x0f, 0x6f, 0x01,       // movdqu xmm0, [ecx]
            0x66, 0x0f, 0xfd, 0x01,       // paddw xmm0, [ecx]
            0xf3, 0x0f, 0x7f, 0x42, 0x08, // movdqu [edx+8], xmm0
            0x0f, 0x77,                   // emms
            0xc3,                         // ret
        ];

        let mut vm = BinaryVm::new("mixed-mmx-xmm.scn", code).unwrap();
        let (src, dst) = (0x2000_0000u32, 0x2100_0000u32);
        let src_bytes: Vec<u8> = (0..16u8)
            .map(|i| i.wrapping_mul(17).wrapping_add(3))
            .collect();
        vm.allocations.insert(src, src_bytes);
        vm.allocations.insert(dst, vec![0; 24]);
        vm.sp = 0;
        vm.banks.get_mut(&8).unwrap()[..2].copy_from_slice(&[dst, src]);

        let interp = vm.emulate_native_interpreted(0x1000_0000).unwrap();
        let jit = vm.emulate_native(0x1000_0000).unwrap();
        for w in interp {
            w.apply(&mut vm);
        }
        let dst_interp = vm.allocations[&dst].clone();
        vm.allocations.get_mut(&dst).unwrap().fill(0);
        for w in jit {
            w.apply(&mut vm);
        }
        let dst_jit = vm.allocations[&dst].clone();
        assert_eq!(dst_jit, dst_interp);
    }

    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    #[test]
    fn aarch64_jit_assembles_xmm_and_mixed_mmx_cleanly() {
        #[rustfmt::skip]
        let code: Vec<u8> = vec![
            0xf3, 0x0f, 0x6f, 0x06,       // movdqu xmm0, [esi]
            0x66, 0x0f, 0x6f, 0xc8,       // movdqa xmm1, xmm0
            0x0f, 0x58, 0xc1,             // addps xmm0, xmm1
            0x0f, 0x53, 0xc8,             // rcpps xmm1, xmm0
            0x66, 0x0f, 0x5b, 0xd1,       // cvtps2dq xmm2, xmm1
            0xf3, 0x0f, 0x5b, 0xd9,       // cvttps2dq xmm3, xmm1
            0x0f, 0x5b, 0xc2,             // cvtdq2ps xmm0, xmm2
            0x66, 0x0f, 0xf5, 0xc1,       // pmaddwd xmm0, xmm1
            0x66, 0x0f, 0x74, 0xc1,       // pcmpeqb xmm0, xmm1
            0x66, 0x0f, 0x65, 0xc1,       // pcmpgtw xmm0, xmm1
            0x66, 0x0f, 0x67, 0xc1,       // packuswb xmm0, xmm1
            0x66, 0x0f, 0x73, 0xf8, 0x04, // pslldq xmm0, 4
            0x66, 0x0f, 0x73, 0xd8, 0x02, // psrldq xmm0, 2
            0x66, 0x0f, 0xd3, 0xc1,       // psrlq xmm0, xmm1
            0x66, 0x0f, 0xe1, 0xc1,       // psraw xmm0, xmm1
            0xf3, 0x0f, 0x7f, 0x07,       // movdqu [edi], xmm0
            0x0f, 0xf5, 0xc1,             // pmaddwd mm0, mm1
            0xc3,                         // ret
        ];
        let vm = BinaryVm::new("a64-xmm-smoke.scn", code).unwrap();
        let mut scratch = MemoryScratch::default();
        let mut memory = Memory::new(&vm, &mut scratch);
        let mut cache = CodeCache::default();
        let mut decoded = 0usize;
        let mut stats = JitStats::default();
        let b0 = cache
            .get_or_compile(0x1000_0000, &mut memory, &mut decoded, &mut stats)
            .unwrap();
        let region = jit_aarch64::compile_region(&[(0x1000_0000, b0)], &cache.blocks).unwrap();
        assert!(region.cold_ops.is_empty());
    }

    #[test]
    fn jit_matches_interpreter_on_byte_bitstream_and_adc_loop() {
        // Exercises the exact LZSS/bitstream hot instructions (`add dl, dl`, `adc dl, dl`,
        // `mov dl, [ebx]`, `test byte ptr [ebp], 0x80`, `adc eax, 0`, `or dl, 0x40`, `mov [edi], al`)
        // plus AArch64 assembly smoke check.
        #[rustfmt::skip]
        let code: Vec<u8> = vec![
            0x55,                         // push ebp
            0x89, 0xe5,                   // mov ebp, esp
            0x53,                         // push ebx
            0x56,                         // push esi
            0x57,                         // push edi
            0x8b, 0x45, 0x08,             // mov eax, [ebp+8]    ; context
            0x8b, 0x40, 0x10,             // mov eax, [eax+16]   ; args
            0x8b, 0x38,                   // mov edi, [eax]      ; dst
            0x8b, 0x58, 0x04,             // mov ebx, [eax+4]    ; src
            0x8b, 0x48, 0x08,             // mov ecx, [eax+8]    ; count
            0x31, 0xc0,                   // xor eax, eax
            0xba, 0x00, 0xaa, 0xbb, 0xcc, // mov edx, 0xccbb_aa00 (upper 24 bits must stay intact)
            // loop_top (offset 27):
            0x8a, 0x13,                   // mov dl, [ebx]
            0xf6, 0x03, 0x80,             // test byte ptr [ebx], 0x80
            0x74, 0x03,                   // jz +3
            0x80, 0xca, 0x40,             // or dl, 0x40
            0x00, 0xd2,                   // add dl, dl
            0x83, 0xd0, 0x00,             // adc eax, 0
            0x10, 0xd2,                   // adc dl, dl
            0x83, 0xd8, 0x00,             // sbb eax, 0
            0x88, 0x17,                   // mov [edi], dl
            0x43,                         // inc ebx
            0x47,                         // inc edi
            0x49,                         // dec ecx
            0x75, 0xe5,                   // jnz loop_top (-27)
            0x89, 0x07,                   // mov [edi], eax
            0x89, 0x57, 0x04,             // mov [edi+4], edx
            0x5f, 0x5e, 0x5b, 0x5d, 0xc3, // pop edi; pop esi; pop ebx; pop ebp; ret
        ];

        let mut vm = BinaryVm::new("bitstream-byte.scn", code).unwrap();
        let (src, dst) = (0x2000_0000u32, 0x2100_0000u32);
        let src_bytes: Vec<u8> = (0..64u8)
            .map(|i| i.wrapping_mul(53).wrapping_add(11))
            .collect();
        vm.allocations.insert(src, src_bytes);
        vm.allocations.insert(dst, vec![0; 72]);
        vm.sp = 0;
        vm.banks.get_mut(&8).unwrap()[..3].copy_from_slice(&[dst, src, 64]);

        let interp = vm.emulate_native_interpreted(0x1000_0000).unwrap();
        let jit = vm.emulate_native(0x1000_0000).unwrap();
        for w in interp {
            w.apply(&mut vm);
        }
        let dst_interp = vm.allocations[&dst].clone();
        vm.allocations.get_mut(&dst).unwrap().fill(0);
        for w in jit {
            w.apply(&mut vm);
        }
        let dst_jit = vm.allocations[&dst].clone();
        assert_eq!(dst_jit, dst_interp);
        assert!(
            vm.x86_cache
                .borrow()
                .blocks
                .iter()
                .all(|b| b.cold.is_empty())
        );
        // Verify upper 24 bits of EDX survived all 8-bit operations.
        let final_edx = u32::from_le_bytes(dst_jit[68..72].try_into().unwrap());
        assert_eq!(final_edx & 0xffff_ff00, 0xccbb_aa00);

        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
        {
            let cache = vm.x86_cache.borrow();
            let region_blocks: Vec<(u32, BlockId)> =
                cache.index.iter().map(|(&ip, &id)| (ip, id)).collect();
            let a64 = jit_aarch64::compile_region(&region_blocks, &cache.blocks).unwrap();
            assert!(a64.cold_ops.is_empty());
        }
    }

    #[test]
    fn jit_invariant_large_segment_scratch_buffer_no_smc_or_whole_copy() {
        #[rustfmt::skip]
        let mut code: Vec<u8> = vec![
            0xe8, 0x00, 0x00, 0x00, 0x00, // 00: call +0
            0x5b,                         // 05: pop ebx            ; ebx = 0x10000005
            0x83, 0xc3, 0x12,             // 06: add ebx, 0x12      ; ebx = 0x10000017 (right after ret)
            0xb9, 0x00, 0x08, 0x00, 0x00, // 09: mov ecx, 2048      ; 8 KiB
            0x89, 0x0b,                   // 0e: mov [ebx], ecx
            0x83, 0xc3, 0x04,             // 10: add ebx, 4
            0x49,                         // 13: dec ecx
            0x75, 0xf8,                   // 14: jne -8
            0xc3,                         // 16: ret
        ];
        // Embed inside a 4 MiB script segment so whole-segment CoW would copy 4 MiB.
        code.resize(4 * 1024 * 1024, 0);

        let mut vm = BinaryVm::new("large-script-scratch.scn", code.clone()).unwrap();
        let jit_writes = vm.emulate_native(0x1000_0000).unwrap();
        let stats = vm.x86_cache.borrow().last_stats;
        for w in jit_writes {
            w.apply(&mut vm);
        }

        let mut vm_interp = BinaryVm::new("large-script-scratch.scn", code).unwrap();
        for w in vm_interp.emulate_native_interpreted(0x1000_0000).unwrap() {
            w.apply(&mut vm_interp);
        }
        assert_eq!(vm.data, vm_interp.data);

        assert_eq!(stats.smc_events, 0);
        assert_eq!(stats.cache_clears, 0);
        // Only the 3 touched 4 KiB pages may be CoW'd / committed, never the 4 MiB segment.
        assert!(
            stats.cow_bytes_copied <= 3 * 4096,
            "unexpected CoW amplification: {stats:?}"
        );
        assert!(
            stats.commit_bytes_written <= 3 * 4096,
            "unexpected commit amplification: {stats:?}"
        );
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            assert_eq!(stats.interpreter_steps, 0);
            assert!(
                stats.slow_writes <= 16,
                "too many slow writes for 3-page scratch loop: {stats:?}"
            );
        }
    }

    #[test]
    fn jit_invariant_sparse_write_in_large_shared_memory_bounds_copy() {
        #[rustfmt::skip]
        let code: Vec<u8> = vec![
            0x8b, 0x44, 0x24, 0x04,       // mov eax, [esp+4]   ; context
            0x8b, 0x40, 0x10,             // mov eax, [eax+16]  ; args
            0x8b, 0x30,                   // mov esi, [eax]     ; src
            0x8b, 0x78, 0x04,             // mov edi, [eax+4]   ; dst
            0xb9, 0x10, 0x00, 0x00, 0x00, // mov ecx, 16        ; 64 bytes
            // loop:
            0x8b, 0x16,                   // mov edx, [esi]
            0x89, 0x17,                   // mov [edi], edx
            0x83, 0xc6, 0x04,             // add esi, 4
            0x83, 0xc7, 0x04,             // add edi, 4
            0x49,                         // dec ecx
            0x75, 0xf3,                   // jne -13
            0xc3,                         // ret
        ];

        let src_mem = crate::memory::SharedMemory::from_bytes(
            (0..(4 * 1024 * 1024)).map(|i| (i * 13 + 7) as u8).collect(),
        )
        .unwrap();
        let dst_mem = crate::memory::SharedMemory::zeroed(4 * 1024 * 1024).unwrap();
        let mut vm = BinaryVm::new("sparse-shared.scn", code).unwrap();
        let src_base = vm.map_shared_region(src_mem.clone(), None).unwrap();
        let dst_base = vm.map_shared_region(dst_mem.clone(), None).unwrap();
        let target_off = 0x0012_3400u32;
        vm.sp = 0;
        vm.banks.get_mut(&8).unwrap()[..2]
            .copy_from_slice(&[src_base + 0x40, dst_base + target_off]);

        let writes = vm.emulate_native(0x1000_0000).unwrap();
        let stats = vm.x86_cache.borrow().last_stats;
        for w in writes {
            w.apply(&mut vm);
        }

        // Verify exact written payload and untouched read-only SharedMemory revision.
        assert_eq!(src_mem.revision(), 0);
        assert_eq!(dst_mem.revision(), 1);
        assert_eq!(
            dst_mem.read(target_off as usize, 64).unwrap(),
            src_mem.read(0x40, 64).unwrap()
        );
        // At most 1 bank read (4000 B) + 1 shadowed 4 KiB page — never 4 MiB.
        assert!(
            stats.cow_bytes_copied <= 8192,
            "sparse write copied too much: {stats:?}"
        );
        assert!(
            stats.commit_bytes_written <= 4096,
            "sparse write committed too much: {stats:?}"
        );
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            assert_eq!(stats.interpreter_steps, 0);
            assert!(stats.slow_reads <= 6, "too many slow reads: {stats:?}");
            assert!(stats.slow_writes <= 2, "too many slow writes: {stats:?}");
        }
    }

    #[test]
    fn jit_invariant_hot_loop_true_smc_backs_off_without_storm() {
        // Loop 32 times: each iteration adds the patched immediate byte in `mov eax, imm32`
        // into EDX and increments that immediate byte in-place (genuine SMC on every iteration).
        #[rustfmt::skip]
        let code: Vec<u8> = vec![
            0x8b, 0x44, 0x24, 0x04,       // 00: mov eax, [esp+4]   ; context
            0x8b, 0x40, 0x10,             // 04: mov eax, [eax+16]  ; args
            0x8b, 0x38,                   // 07: mov edi, [eax]     ; dst
            0x31, 0xd2,                   // 09: xor edx, edx       ; sum = 0
            0xb9, 0x20, 0x00, 0x00, 0x00, // 0b: mov ecx, 32        ; 32 iterations
            0xbb, 0x16, 0x00, 0x00, 0x10, // 10: mov ebx, 0x10000016 (address of imm byte below)
            // loop @ 0x15:
            0xb8, 0x00, 0x00, 0x00, 0x00, // 15: mov eax, 0         ; imm byte at 0x16 is patched!
            0x01, 0xc2,                   // 1a: add edx, eax
            0xfe, 0x03,                   // 1c: inc byte ptr [ebx] ; genuine SMC!
            0x49,                         // 1e: dec ecx
            0x75, 0xf4,                   // 1f: jne -12 (-> 0x15)
            0x89, 0x17,                   // 21: mov [edi], edx
            0xc3,                         // 23: ret
        ];

        let dst = 0x2000_0000u32;
        let mut vm_jit = BinaryVm::new("true-smc-loop.scn", code.clone()).unwrap();
        vm_jit.allocations.insert(dst, vec![0; 4]);
        vm_jit.sp = 0;
        vm_jit.banks.get_mut(&8).unwrap()[0] = dst;

        let jit_writes = vm_jit.emulate_native(0x1000_0000).unwrap();
        let stats = vm_jit.x86_cache.borrow().last_stats;
        for w in jit_writes {
            w.apply(&mut vm_jit);
        }

        let mut vm_interp = BinaryVm::new("true-smc-loop.scn", code).unwrap();
        vm_interp.allocations.insert(dst, vec![0; 4]);
        vm_interp.sp = 0;
        vm_interp.banks.get_mut(&8).unwrap()[0] = dst;
        for w in vm_interp.emulate_native_interpreted(0x1000_0000).unwrap() {
            w.apply(&mut vm_interp);
        }

        // sum(0..32) = 496.
        assert_eq!(vm_jit.allocations[&dst], 496u32.to_le_bytes());
        assert_eq!(vm_jit.allocations[&dst], vm_interp.allocations[&dst]);
        assert_eq!(vm_jit.data, vm_interp.data);

        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            assert!(
                stats.jit_backoff_triggered,
                "repeated true SMC must trigger JIT backoff: {stats:?}"
            );
            assert!(
                stats.regions_compiled <= u64::from(SMC_JIT_BACKOFF_THRESHOLD) + 1,
                "SMC backoff must cap JIT recompilations: {stats:?}"
            );
        }
    }

    #[test]
    fn jit_invariant_repeated_calls_reuse_cache_without_recompilation() {
        #[rustfmt::skip]
        let code: Vec<u8> = vec![
            0x8b, 0x44, 0x24, 0x04,       // mov eax, [esp+4]
            0x8b, 0x40, 0x10,             // mov eax, [eax+16]
            0x8b, 0x38,                   // mov edi, [eax]
            0xb8, 0x78, 0x56, 0x34, 0x12, // mov eax, 0x12345678
            0x89, 0x07,                   // mov [edi], eax
            0xc3,                         // ret
        ];
        let mut vm = BinaryVm::new("reuse-cache.scn", code).unwrap();
        let dst = 0x2000_0000u32;
        vm.allocations.insert(dst, vec![0; 64]);
        vm.sp = 0;
        vm.banks.get_mut(&8).unwrap()[0] = dst;

        for w in vm.emulate_native(0x1000_0000).unwrap() {
            w.apply(&mut vm);
        }
        vm.allocations.get_mut(&dst).unwrap().fill(0);
        for w in vm.emulate_native(0x1000_0000).unwrap() {
            w.apply(&mut vm);
        }
        let stats2 = vm.x86_cache.borrow().last_stats;
        assert_eq!(&vm.allocations[&dst][..4], &0x1234_5678u32.to_le_bytes());
        assert_eq!(stats2.blocks_decoded, 0);
        assert_eq!(stats2.regions_compiled, 0);
        assert_eq!(stats2.cache_clears, 0);
        assert_eq!(stats2.smc_events, 0);
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        assert_eq!(stats2.interpreter_steps, 0);
    }

    #[test]
    fn jit_invariant_cross_page_unaligned_scalar_xmm_and_instruction_decode() {
        // Place entry right before a 4 KiB boundary so a multi-byte instruction straddles
        // page 0 / page 1, and perform unaligned 32-bit, 64-bit, and 128-bit XMM loads/stores
        // across page boundaries of 16 KiB src/dst buffers.
        let mut code = vec![0x90u8; 4094]; // NOP sled ending at offset 4094
        #[rustfmt::skip]
        code.extend_from_slice(&[
            // Offset 4094: 5-byte `mov eax, 0x11223344` straddles the 4096-byte page boundary!
            0xb8, 0x44, 0x33, 0x22, 0x11,
            0x8b, 0x54, 0x24, 0x04,       // mov edx, [esp+4]   ; context
            0x8b, 0x52, 0x10,             // mov edx, [edx+16]  ; args
            0x8b, 0x32,                   // mov esi, [edx]     ; src
            0x8b, 0x7a, 0x04,             // mov edi, [edx+4]   ; dst
            // Cross-page 32-bit read/write at offset 4094 (2 bytes in page 0, 2 in page 1).
            0x8b, 0x8e, 0xfe, 0x0f, 0x00, 0x00, // mov ecx, [esi+4094]
            0x01, 0xc1,                         // add ecx, eax
            0x89, 0x8f, 0xfe, 0x0f, 0x00, 0x00, // mov [edi+4094], ecx
            // Cross-page 128-bit XMM load/store at offset 4090 (6 bytes in page 0, 10 in page 1).
            0xf3, 0x0f, 0x6f, 0x86, 0xfa, 0x0f, 0x00, 0x00, // movdqu xmm0, [esi+4090]
            0xf3, 0x0f, 0x7f, 0x87, 0xfa, 0x0f, 0x00, 0x00, // movdqu [edi+4090], xmm0
            // Re-read across shadowed page 1 + clean page 2 boundary at offset 8186.
            0xf3, 0x0f, 0x6f, 0x8f, 0xfa, 0x1f, 0x00, 0x00, // movdqu xmm1, [edi+8186]
            0x66, 0x0f, 0xfe, 0xc1,                         // paddd xmm0, xmm1
            0xf3, 0x0f, 0x7f, 0x87, 0x00, 0x00, 0x00, 0x00, // movdqu [edi+0], xmm0
            0xc3,                                           // ret
        ]);

        let src = 0x2000_0000u32;
        let dst = 0x2100_0000u32;
        let src_bytes: Vec<u8> = (0..16384).map(|i| (i * 29 + 3) as u8).collect();
        let dst_init: Vec<u8> = (0..16384).map(|i| (i * 7 + 1) as u8).collect();

        let mut vm_jit = BinaryVm::new("cross-page.scn", code.clone()).unwrap();
        vm_jit.allocations.insert(src, src_bytes.clone());
        vm_jit.allocations.insert(dst, dst_init.clone());
        vm_jit.sp = 0;
        vm_jit.banks.get_mut(&8).unwrap()[..2].copy_from_slice(&[src, dst]);

        let jit_writes = vm_jit.emulate_native(0x1000_0000 + 4094).unwrap();
        let stats = vm_jit.x86_cache.borrow().last_stats;
        for w in jit_writes {
            w.apply(&mut vm_jit);
        }

        let mut vm_interp = BinaryVm::new("cross-page.scn", code).unwrap();
        vm_interp.allocations.insert(src, src_bytes);
        vm_interp.allocations.insert(dst, dst_init);
        vm_interp.sp = 0;
        vm_interp.banks.get_mut(&8).unwrap()[..2].copy_from_slice(&[src, dst]);
        for w in vm_interp
            .emulate_native_interpreted(0x1000_0000 + 4094)
            .unwrap()
        {
            w.apply(&mut vm_interp);
        }

        assert_eq!(vm_jit.allocations[&dst], vm_interp.allocations[&dst]);
        // Only pages 0 and 1 of `dst` were written (+ 4000 B bank read); pages 2..3 stayed clean.
        assert!(
            stats.cow_bytes_copied <= 2 * 4096 + 4096,
            "unexpected CoW on cross-page test: {stats:?}"
        );
        assert!(
            stats.commit_bytes_written <= 2 * 4096,
            "unexpected commit on cross-page test: {stats:?}"
        );
    }

    #[test]
    fn jit_invariant_streaming_xmm_keeps_slow_path_rate_low() {
        // Stream 1024 x 16-byte XMM vectors (16 KiB = 4 pages) from a 1 MiB read-only src
        // to the first 16 KiB of a 1 MiB dst.
        #[rustfmt::skip]
        let code: Vec<u8> = vec![
            0x8b, 0x44, 0x24, 0x04,       // mov eax, [esp+4]   ; context
            0x8b, 0x40, 0x10,             // mov eax, [eax+16]  ; args
            0x8b, 0x30,                   // mov esi, [eax]     ; src
            0x8b, 0x78, 0x04,             // mov edi, [eax+4]   ; dst
            0xb9, 0x00, 0x04, 0x00, 0x00, // mov ecx, 1024      ; 16 KiB
            // loop:
            0xf3, 0x0f, 0x6f, 0x06,       // movdqu xmm0, [esi]
            0xf3, 0x0f, 0x7f, 0x07,       // movdqu [edi], xmm0
            0x83, 0xc6, 0x10,             // add esi, 16
            0x83, 0xc7, 0x10,             // add edi, 16
            0x49,                         // dec ecx
            0x75, 0xef,                   // jne -17
            0xc3,                         // ret
        ];

        let src = 0x2000_0000u32;
        let dst = 0x2100_0000u32;
        let src_bytes: Vec<u8> = (0..(1024 * 1024)).map(|i| (i * 31 + 5) as u8).collect();

        let mut vm_jit = BinaryVm::new("stream-xmm.scn", code.clone()).unwrap();
        vm_jit.allocations.insert(src, src_bytes.clone());
        vm_jit.allocations.insert(dst, vec![0; 1024 * 1024]);
        vm_jit.sp = 0;
        vm_jit.banks.get_mut(&8).unwrap()[..2].copy_from_slice(&[src, dst]);

        let jit_writes = vm_jit.emulate_native(0x1000_0000).unwrap();
        let stats = vm_jit.x86_cache.borrow().last_stats;
        for w in jit_writes {
            w.apply(&mut vm_jit);
        }

        assert_eq!(&vm_jit.allocations[&dst][..16384], &src_bytes[..16384]);
        assert!(vm_jit.allocations[&dst][16384..].iter().all(|&b| b == 0));
        // Only 4 touched pages (16 KiB) + bank read, never the 1 MiB segment.
        assert!(
            stats.cow_bytes_copied <= 4 * 4096 + 4096,
            "streaming copy amplified beyond touched pages: {stats:?}"
        );
        assert_eq!(stats.commit_bytes_written, 16 * 1024);
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            assert_eq!(stats.cold_ops, 0);
            assert_eq!(stats.interpreter_steps, 0);
            assert!(stats.slow_reads <= 12, "too many slow reads: {stats:?}");
            assert!(
                stats.slow_writes <= 8,
                "aligned 16-byte XMM stores should only miss once per 4 KiB page: {stats:?}"
            );
        }
    }

    #[test]
    fn jit_matches_interpreter_on_cdq_imul_mul_idiv_not_logic8_cmpmem_shiftcl() {
        #[rustfmt::skip]
        let code: Vec<u8> = vec![
            0x8b, 0x44, 0x24, 0x04,             // mov eax, [esp+4]   ; context
            0x8b, 0x40, 0x10,                   // mov eax, [eax+16]  ; args
            0x8b, 0x38,                         // mov edi, [eax]     ; dst
            0x8b, 0x70, 0x04,                   // mov esi, [eax+4]   ; src
            // 1. Cdq + IdivR32 on negative dividend (-1000 / 7 -> -142, rem -6)
            0xb8, 0x18, 0xfc, 0xff, 0xff,       // mov eax, -1000
            0x99,                               // cdq
            0xbb, 0x07, 0x00, 0x00, 0x00,       // mov ebx, 7
            0xf7, 0xfb,                         // idiv ebx
            0x89, 0x07,                         // mov [edi], eax
            0x89, 0x57, 0x04,                   // mov [edi+4], edx
            // 2. ImulR32R32 (overflowing, live OF check)
            0xb8, 0x00, 0x00, 0x01, 0x00,       // mov eax, 0x10000
            0xbb, 0x00, 0x00, 0x01, 0x00,       // mov ebx, 0x10000
            0x0f, 0xaf, 0xc3,                   // imul eax, ebx (overflow -> OF=1)
            0x71, 0x05,                         // jno +5
            0xb8, 0xef, 0xbe, 0xad, 0xde,       // mov eax, 0xdeadbeef
            0x89, 0x47, 0x08,                   // mov [edi+8], eax
            // 3. Mul32Mem32 ([esi] = 0x1_0000_0001u32 -> low/high + CF=1)
            0xb8, 0x00, 0x00, 0x00, 0x80,       // mov eax, 0x80000000
            0xf7, 0x26,                         // mul dword ptr [esi]
            0x89, 0x47, 0x0c,                   // mov [edi+12], eax
            0x89, 0x57, 0x10,                   // mov [edi+16], edx
            // 4. Mul32R32 + NotR32
            0xb8, 0x2a, 0x00, 0x00, 0x00,       // mov eax, 42
            0xbb, 0x0a, 0x00, 0x00, 0x00,       // mov ebx, 10
            0xf7, 0xe3,                         // mul ebx
            0xf7, 0xd0,                         // not eax
            0x89, 0x47, 0x14,                   // mov [edi+20], eax
            // 5. LogicR8R8 (or/xor/and/test preserving upper 24 bits)
            0xb8, 0x0f, 0xaa, 0xbb, 0xcc,       // mov eax, 0xccbbaa0f
            0xbb, 0x55, 0x11, 0x22, 0x33,       // mov ebx, 0x33221155
            0x08, 0xd8,                         // or al, bl -> 0x5f
            0x30, 0xd8,                         // xor al, bl -> 0x0a
            0x89, 0x47, 0x18,                   // mov [edi+24], eax
            // 6. CmpMem32Imm
            0x83, 0x3e, 0x05,                   // cmp dword ptr [esi], 5
            0x75, 0x05,                         // jne +5
            0xb8, 0x11, 0x22, 0x33, 0x44,       // mov eax, 0x44332211
            0x89, 0x47, 0x1c,                   // mov [edi+28], eax
            // 7. ShiftR32Cl (dead flags + live CF/ZF + cl=0 no-op)
            0xb8, 0x00, 0x00, 0x00, 0x80,       // mov eax, 0x80000000
            0xb9, 0x04, 0x00, 0x00, 0x00,       // mov ecx, 4
            0xd3, 0xe8,                         // shr eax, cl -> 0x08000000
            0xb9, 0x00, 0x00, 0x00, 0x00,       // mov ecx, 0
            0xd3, 0xf8,                         // sar eax, cl -> unchanged
            0xb9, 0x02, 0x00, 0x00, 0x00,       // mov ecx, 2
            0xd3, 0xe0,                         // shl eax, cl -> 0x20000000
            0x89, 0x47, 0x20,                   // mov [edi+32], eax
            0xc3,                               // ret
        ];

        let src = 0x2000_0000u32;
        let dst = 0x2100_0000u32;
        let mut vm_jit = BinaryVm::new("hot-arith.scn", code.clone()).unwrap();
        vm_jit.allocations.insert(src, 5u32.to_le_bytes().to_vec());
        vm_jit.allocations.insert(dst, vec![0; 40]);
        vm_jit.sp = 0;
        vm_jit.banks.get_mut(&8).unwrap()[..2].copy_from_slice(&[dst, src]);

        let jit_writes = vm_jit.emulate_native(0x1000_0000).unwrap();
        let stats = vm_jit.x86_cache.borrow().last_stats;
        for w in jit_writes {
            w.apply(&mut vm_jit);
        }

        let mut vm_interp = BinaryVm::new("hot-arith.scn", code).unwrap();
        vm_interp
            .allocations
            .insert(src, 5u32.to_le_bytes().to_vec());
        vm_interp.allocations.insert(dst, vec![0; 40]);
        vm_interp.sp = 0;
        vm_interp.banks.get_mut(&8).unwrap()[..2].copy_from_slice(&[dst, src]);
        for w in vm_interp.emulate_native_interpreted(0x1000_0000).unwrap() {
            w.apply(&mut vm_interp);
        }

        assert_eq!(vm_jit.allocations[&dst], vm_interp.allocations[&dst]);
        assert!(
            vm_jit
                .x86_cache
                .borrow()
                .blocks
                .iter()
                .all(|b| b.cold.is_empty()),
            "all new ops must lower without ColdOp"
        );
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            assert_eq!(stats.cold_ops, 0);
            assert_eq!(stats.interpreter_steps, 0);
            let cache = vm_jit.x86_cache.borrow();
            let region_blocks: Vec<(u32, BlockId)> =
                cache.index.iter().map(|(&ip, &id)| (ip, id)).collect();
            let a64 = jit_aarch64::compile_region(&region_blocks, &cache.blocks).unwrap();
            assert!(a64.cold_ops.is_empty());
        }

        // Verify IdivR32 traps cleanly on division by zero without host SIGFPE.
        let div0_code: Vec<u8> = vec![
            0xb8, 0x0a, 0x00, 0x00, 0x00, // mov eax, 10
            0x99, // cdq
            0x31, 0xdb, // xor ebx, ebx
            0xf7, 0xfb, // idiv ebx
            0xc3, // ret
        ];
        let vm_div0 = BinaryVm::new("div0.scn", div0_code).unwrap();
        let err = vm_div0.emulate_native(0x1000_0000).err().unwrap();
        assert!(
            format!("{err:#}").contains("division by zero"),
            "unexpected div0 error: {err:#}"
        );
    }

    #[test]
    fn jit_invariant_column_major_strided_dense_write_avoids_page_thrashing() {
        // Mirrors a 2-pass 1280px-wide blur (stride = 5120 > 4096):
        // Pass 1 writes densely across all 16 pages (64 KiB), consolidating `Paged -> DenseOwned`.
        // Pass 2 reads and writes column-major with stride 5120 (crossing a 4 KiB page on every step).
        // Without dense consolidation, Pass 2 would trigger ~6,144 slow reads/writes; with it, < 32.
        #[rustfmt::skip]
        let code: Vec<u8> = vec![
            0x8b, 0x44, 0x24, 0x04,             // mov eax, [esp+4]   ; context
            0x8b, 0x40, 0x10,                   // mov eax, [eax+16]  ; args
            0x8b, 0x30,                         // mov esi, [eax]     ; dst_base
            // Pass 1: fill 16384 dwords (64 KiB = 16 pages) sequentially.
            0x89, 0xf7,                         // mov edi, esi
            0xb9, 0x00, 0x40, 0x00, 0x00,       // mov ecx, 16384
            // pass1:
            0x89, 0x0f,                         // mov [edi], ecx
            0x83, 0xc7, 0x04,                   // add edi, 4
            0x49,                               // dec ecx
            0x75, 0xf8,                         // jne -8
            // Pass 2: 256 columns x 12 rows, stride = 5120 (0x1400 > 4096).
            0xbb, 0x00, 0x01, 0x00, 0x00,       // mov ebx, 256       ; cols
            // col_loop:
            0x89, 0xf7,                         // mov edi, esi       ; col ptr
            0xb9, 0x0c, 0x00, 0x00, 0x00,       // mov ecx, 12        ; rows (12 * 5120 = 61440 < 65536)
            // row_loop:
            0x8b, 0x07,                         // mov eax, [edi]
            0x40,                               // inc eax
            0x89, 0x07,                         // mov [edi], eax
            0x81, 0xc7, 0x00, 0x14, 0x00, 0x00, // add edi, 5120
            0x49,                               // dec ecx
            0x75, 0xf2,                         // jne -14
            0x83, 0xc6, 0x04,                   // add esi, 4
            0x4b,                               // dec ebx
            0x75, 0xe5,                         // jne -27
            0xc3,                               // ret
        ];

        let dst = 0x2100_0000u32;
        let mut vm_jit = BinaryVm::new("strided-dense.scn", code.clone()).unwrap();
        vm_jit.allocations.insert(dst, vec![0; 65536]);
        vm_jit.sp = 0;
        vm_jit.banks.get_mut(&8).unwrap()[0] = dst;

        let jit_writes = vm_jit.emulate_native(0x1000_0000).unwrap();
        let stats = vm_jit.x86_cache.borrow().last_stats;
        for w in jit_writes {
            w.apply(&mut vm_jit);
        }

        let mut vm_interp = BinaryVm::new("strided-dense.scn", code).unwrap();
        vm_interp.allocations.insert(dst, vec![0; 65536]);
        vm_interp.sp = 0;
        vm_interp.banks.get_mut(&8).unwrap()[0] = dst;
        for w in vm_interp.emulate_native_interpreted(0x1000_0000).unwrap() {
            w.apply(&mut vm_interp);
        }

        assert_eq!(vm_jit.allocations[&dst], vm_interp.allocations[&dst]);
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            assert_eq!(stats.cold_ops, 0);
            assert_eq!(stats.interpreter_steps, 0);
            assert!(
                stats.slow_reads <= 32,
                "strided column reads must not thrash 4 KiB pages after dense promotion: {stats:?}"
            );
            assert!(
                stats.slow_writes <= 64,
                "strided column writes must not thrash 4 KiB pages after dense promotion: {stats:?}"
            );
        }
    }
}
