//! W^X executable code buffer, JIT execution context, and FFI slow-path helpers.
use super::ir::{
    BlockId, ColdOp, CompiledBlock, IntWidth, MicroOp, Operand, RegSlot, ShiftOp, Terminator,
};
use super::memory::{JitTlbEntry, Memory, SegCacheEntry, StorageEpoch, Width};
use super::{AF, CF, CpuState, FlagState, JitStats, OF, STEP_LIMIT, zsp_bits};
use dynasmrt::{AssemblyOffset, ExecutableBuffer};
use std::marker::PhantomData;
use std::mem::offset_of;

pub(super) const STATUS_OK: u32 = 0;
pub(super) const STATUS_RETURNED: u32 = 1;
pub(super) const STATUS_CONTINUE: u32 = 2;
pub(super) const STATUS_SMC: u32 = 3;
pub(super) const STATUS_STEP_LIMIT: u32 = 4;
pub(super) const STATUS_ERROR: u32 = 5;

pub(super) const SEG_CACHE_SLOTS: usize = 9;

/// Validated 0-based index into `JitContext::{read_seg, write_seg}` decoded from a
/// non-zero ABI `slot_tag` in `1..=SEG_CACHE_SLOTS`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct SegCacheSlot(usize);
impl SegCacheSlot {
    #[inline(always)]
    const fn from_tag(tag: usize) -> Option<Self> {
        if tag > 0 && tag <= SEG_CACHE_SLOTS {
            Some(Self(tag - 1))
        } else {
            None
        }
    }

    #[inline(always)]
    const fn index(self) -> usize {
        self.0
    }
}

/// ABI-stable execution context passed to JIT-compiled regions in `RBX` (x86-64) / `X27` (AArch64).
#[repr(C, align(16))]
pub(super) struct JitContext<'a, 'b> {
    pub regs: [u32; 8],
    pub mmx: [u64; 8],
    pub xmm: [[u64; 2]; 8],
    pub xmm_scratch: [u64; 2],
    pub read_seg: [SegCacheEntry; SEG_CACHE_SLOTS],
    pub write_seg: [SegCacheEntry; SEG_CACHE_SLOTS],
    pub eflags: u32,
    pub status: u32,
    pub steps_remaining: i64,
    pub exit_ip: u32,
    pub _pad: u32,
    pub tlb: *mut JitTlbEntry,
    pub stack_ptr: *mut u8,
    pub cpu: *mut CpuState,
    /// Private so all helper mutations go through `with_memory_mut`, enforcing
    /// `storage_epoch` synchronization by construction.
    memory: *mut Memory<'a>,
    pub stats: *mut JitStats,
    pub error: *mut Option<anyhow::Error>,
    pub code_revision: u64,
    storage_epoch: StorageEpoch,
    pub cold_ops: *const ColdOp,
    _marker: PhantomData<&'b ()>,
}
impl<'a> JitContext<'a, '_> {
    #[inline(always)]
    fn sync_storage_epoch(&mut self, memory: &Memory<'_>) {
        let current = memory.storage_epoch();
        if self.storage_epoch != current {
            self.read_seg = [SegCacheEntry::EMPTY; SEG_CACHE_SLOTS];
            self.write_seg = [SegCacheEntry::EMPTY; SEG_CACHE_SLOTS];
            self.storage_epoch = current;
        }
    }

    #[cfg(debug_assertions)]
    fn assert_seg_cache_invariants(&self, memory: &Memory<'_>) {
        assert_eq!(self.storage_epoch, memory.storage_epoch());
        for &entry in &self.read_seg {
            memory.assert_seg_cache_entry_valid(entry, false);
        }
        for &entry in &self.write_seg {
            memory.assert_seg_cache_entry_valid(entry, true);
        }
    }

    /// Sole gateway for JIT helpers to mutate `Memory`.
    /// Synchronizes `storage_epoch` unconditionally via an RAII drop guard,
    /// preventing stale `read_seg`/`write_seg` pointers on both `Ok` and `Err` paths.
    #[inline(always)]
    fn with_memory_mut<R>(&mut self, f: impl FnOnce(&mut Memory<'a>) -> R) -> R {
        struct EpochSyncGuard<'c, 'a, 'b> {
            ctx: &'c mut JitContext<'a, 'b>,
        }
        impl Drop for EpochSyncGuard<'_, '_, '_> {
            #[inline(always)]
            fn drop(&mut self) {
                // SAFETY: `self.ctx.memory` is live and exclusive for the duration of the helper call.
                let memory = unsafe { &*self.ctx.memory };
                self.ctx.sync_storage_epoch(memory);
                #[cfg(debug_assertions)]
                self.ctx.assert_seg_cache_invariants(memory);
            }
        }
        let guard = EpochSyncGuard { ctx: self };
        // SAFETY: `guard.ctx.memory` is a live exclusive pointer during helper execution.
        let memory = unsafe { &mut *guard.ctx.memory };
        f(memory)
    }

    #[inline(always)]
    fn fill_seg_cache(&mut self, slot: SegCacheSlot, address: u32, for_write: bool) {
        // SAFETY: `self.memory` is live and exclusive; `storage_epoch` was already synced
        // by `with_memory_mut`.
        let memory = unsafe { &mut *self.memory };
        debug_assert_eq!(self.storage_epoch, memory.storage_epoch());
        if let Some(entry) = memory.lookup_seg_for_jit(address, for_write) {
            if for_write {
                self.write_seg[slot.index()] = entry;
            } else {
                self.read_seg[slot.index()] = entry;
            }
        }
        #[cfg(debug_assertions)]
        self.assert_seg_cache_invariants(memory);
    }

    #[inline(always)]
    fn record_error(&mut self, fault_ip: u32, err: anyhow::Error) {
        self.status = STATUS_ERROR;
        self.exit_ip = fault_ip;
        // SAFETY: `self.error` points to `error_slot` on `JitRegion::execute`'s stack frame.
        unsafe {
            *self.error = Some(err);
        }
    }
}

pub(super) const OFF_REGS: i32 = offset_of!(JitContext<'_, '_>, regs) as i32;
pub(super) const OFF_MMX: i32 = offset_of!(JitContext<'_, '_>, mmx) as i32;
pub(super) const OFF_XMM: i32 = offset_of!(JitContext<'_, '_>, xmm) as i32;
pub(super) const OFF_XMM_SCRATCH: i32 = offset_of!(JitContext<'_, '_>, xmm_scratch) as i32;
#[cfg(target_arch = "x86_64")]
pub(super) const OFF_READ_SEG: i32 = offset_of!(JitContext<'_, '_>, read_seg) as i32;
#[cfg(target_arch = "x86_64")]
pub(super) const OFF_WRITE_SEG: i32 = offset_of!(JitContext<'_, '_>, write_seg) as i32;
pub(super) const OFF_EFLAGS: i32 = offset_of!(JitContext<'_, '_>, eflags) as i32;
pub(super) const OFF_STATUS: i32 = offset_of!(JitContext<'_, '_>, status) as i32;
pub(super) const OFF_STEPS: i32 = offset_of!(JitContext<'_, '_>, steps_remaining) as i32;
pub(super) const OFF_EXIT_IP: i32 = offset_of!(JitContext<'_, '_>, exit_ip) as i32;
#[allow(dead_code)]
pub(super) const OFF_TLB: i32 = offset_of!(JitContext<'_, '_>, tlb) as i32;
pub(super) const OFF_STACK_PTR: i32 = offset_of!(JitContext<'_, '_>, stack_ptr) as i32;

const _: () = assert!(OFF_XMM % 16 == 0 && OFF_XMM_SCRATCH % 16 == 0);

#[inline(always)]
fn xmm_to_u64_pairs(src: &[u128; 8]) -> [[u64; 2]; 8] {
    std::array::from_fn(|i| [src[i] as u64, (src[i] >> 64) as u64])
}

#[inline(always)]
fn xmm_from_u64_pairs(src: &[[u64; 2]; 8]) -> [u128; 8] {
    std::array::from_fn(|i| u128::from(src[i][0]) | (u128::from(src[i][1]) << 64))
}

pub(super) type JitEntryFn = unsafe extern "C" fn(*mut JitContext<'_, '_>);

/// Owns a W^X executable mapping built by `dynasmrt`.
pub(super) struct ExecBuffer {
    buf: ExecutableBuffer,
    entry: AssemblyOffset,
}
impl ExecBuffer {
    pub fn new(buf: ExecutableBuffer, entry: AssemblyOffset) -> Self {
        Self { buf, entry }
    }

    #[inline(always)]
    pub fn entry(&self) -> JitEntryFn {
        // Ensure AArch64 instruction pipeline sees finalized code (no-op on x86_64).
        dynasmrt::cache_control::prepare_for_execution(&self.buf);
        // SAFETY: `self.entry` points to the compiled `extern "C"` prologue inside
        // `self.buf`, which `dynasmrt::ExecutableBuffer` keeps mapped RX for `&self`.
        unsafe { std::mem::transmute::<*const u8, JitEntryFn>(self.buf.ptr(self.entry)) }
    }
}

/// Local flag summary for one basic block:
/// - `reads_entry`: reads incoming arithmetic EFLAGS before overwriting all 6.
/// - `overwrites_all`: overwrites all 6 arithmetic EFLAGS before reading any.
struct BlockFlagSummary {
    reads_entry: bool,
    overwrites_all: bool,
}

fn summarize_block_flags(block: &CompiledBlock) -> BlockFlagSummary {
    let mut overwritten_all = false;
    let mut reads_before_overwrite = false;
    for &op in block.ops.iter() {
        if !overwritten_all && !reads_before_overwrite {
            match op {
                MicroOp::BinR32R32 { flags: true, .. }
                | MicroOp::BinR32Imm { flags: true, .. }
                | MicroOp::AddSubR32Mem32 { flags: true, .. }
                | MicroOp::AddSubMem32R32 { flags: true, .. }
                | MicroOp::CmpR32R32 { .. }
                | MicroOp::CmpR32Imm { .. }
                | MicroOp::CmpR32Mem32 { .. }
                | MicroOp::CmpMem32Imm { .. }
                | MicroOp::TestR32R32 { .. }
                | MicroOp::TestR32Imm { .. }
                | MicroOp::TestMem8Imm { .. }
                | MicroOp::AluR8R8 {
                    op: super::ir::AluOp::Add | super::ir::AluOp::Sub,
                    flags: true,
                    ..
                }
                | MicroOp::AluR8R8 {
                    op: super::ir::AluOp::Cmp,
                    ..
                }
                | MicroOp::AluR8Imm {
                    op: super::ir::AluOp::Add | super::ir::AluOp::Sub,
                    flags: true,
                    ..
                }
                | MicroOp::AluR8Imm {
                    op: super::ir::AluOp::Cmp,
                    ..
                }
                | MicroOp::LogicR8Imm { flags: true, .. }
                | MicroOp::LogicR8Imm {
                    op: super::ir::LogicOp::Test,
                    ..
                }
                | MicroOp::LogicR8R8 { flags: true, .. }
                | MicroOp::LogicR8R8 {
                    op: super::ir::LogicOp::Test,
                    ..
                } => {
                    overwritten_all = true;
                }
                MicroOp::IncDecR32 { flags: true, .. }
                | MicroOp::IncDecMem32 { flags: true, .. }
                | MicroOp::AluR8R8 {
                    op: super::ir::AluOp::Adc | super::ir::AluOp::Sbb,
                    ..
                }
                | MicroOp::AluR8Imm {
                    op: super::ir::AluOp::Adc | super::ir::AluOp::Sbb,
                    ..
                }
                | MicroOp::AdcSbbR32R32 { .. }
                | MicroOp::AdcSbbR32Imm { .. }
                | MicroOp::ImulR32R32 { flags: true, .. }
                | MicroOp::Mul32R32 { flags: true, .. }
                | MicroOp::Mul32Mem32 { flags: true, .. }
                | MicroOp::ShiftR32Imm { flags: true, .. }
                | MicroOp::ShiftR32Cl { flags: true, .. } => {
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
                    | ColdOp::Setcc { .. }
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
    if !overwritten_all && !reads_before_overwrite {
        let term_reads = matches!(
            block.terminator,
            Terminator::Branch { cond, .. }
                if !matches!(cond, super::ir::Cond::Ecxz | super::ir::Cond::Cxz)
        ) || matches!(
            block.terminator,
            Terminator::Loop {
                kind: super::ir::LoopKind::Loope | super::ir::LoopKind::Loopne,
                ..
            }
        );
        if term_reads {
            reads_before_overwrite = true;
        }
    }
    BlockFlagSummary {
        reads_entry: reads_before_overwrite,
        overwrites_all: overwritten_all,
    }
}

#[inline(always)]
fn operand_is_mmx(op: Operand) -> bool {
    matches!(op, Operand::Mmx(_))
}

fn cold_op_uses_mmx(op: &ColdOp) -> bool {
    match *op {
        ColdOp::Mov { dst, src, .. }
        | ColdOp::Movsx { dst, src, .. }
        | ColdOp::Alu { dst, src, .. }
        | ColdOp::Logic { dst, src, .. }
        | ColdOp::Bsr { dst, src, .. } => operand_is_mmx(dst) || operand_is_mmx(src),
        ColdOp::Xchg { a, b } => operand_is_mmx(a) || operand_is_mmx(b),
        ColdOp::Lea { dst, .. }
        | ColdOp::Pop { dst, .. }
        | ColdOp::IncDec { dst, .. }
        | ColdOp::Neg { dst, .. }
        | ColdOp::Not { dst }
        | ColdOp::Bswap { dst }
        | ColdOp::Setcc { dst, .. } => operand_is_mmx(dst),
        ColdOp::Push { src, .. } => operand_is_mmx(src),
        ColdOp::Shift { dst, count, .. } => operand_is_mmx(dst) || operand_is_mmx(count),
        ColdOp::Mul { dst, lhs, rhs, .. } => {
            dst.is_some_and(operand_is_mmx)
                || lhs.is_some_and(operand_is_mmx)
                || operand_is_mmx(rhs)
        }
        ColdOp::Div { divisor, .. } => operand_is_mmx(divisor),
        ColdOp::Pushfd
        | ColdOp::Popfd
        | ColdOp::Pushad
        | ColdOp::Popad
        | ColdOp::Clc
        | ColdOp::Stc
        | ColdOp::Cmc
        | ColdOp::Cld
        | ColdOp::Std
        | ColdOp::Cwde
        | ColdOp::Cwd
        | ColdOp::Cbw
        | ColdOp::Cpuid
        | ColdOp::Leave
        | ColdOp::String { .. }
        | ColdOp::Trap(_) => false,
    }
}

fn block_vector_usage(block: &CompiledBlock) -> (bool, bool) {
    let mut uses_mmx = matches!(
        block.terminator,
        Terminator::JumpIndirect { src } | Terminator::CallIndirect { src, .. }
            if operand_is_mmx(src)
    );
    let mut uses_xmm = false;
    for &op in block.ops.iter() {
        match op {
            MicroOp::MovdMmR32 { .. }
            | MicroOp::MovdR32Mm { .. }
            | MicroOp::MovdMmMem32 { .. }
            | MicroOp::MovdMem32Mm { .. }
            | MicroOp::MovqMmMm { .. }
            | MicroOp::MovqMmMem64 { .. }
            | MicroOp::MovqMem64Mm { .. }
            | MicroOp::SimdMmMm { .. }
            | MicroOp::SimdMmMem { .. }
            | MicroOp::SimdMmImm { .. } => {
                uses_mmx = true;
            }
            MicroOp::Xmm(_) => {
                uses_xmm = true;
            }
            MicroOp::Cold(idx) if cold_op_uses_mmx(&block.cold[idx as usize]) => {
                uses_mmx = true;
            }
            _ => {}
        }
    }
    (uses_mmx, uses_xmm)
}

/// Shared per-region metadata computed once before architecture-specific codegen.
pub(super) struct RegionPlan {
    pub block_reads_flags: Vec<bool>,
    pub cold_ops: Vec<ColdOp>,
    pub cold_bases: Vec<usize>,
    pub uses_mmx: bool,
    pub uses_xmm: bool,
}
impl RegionPlan {
    pub fn build(region_blocks: &[(u32, BlockId)], all_blocks: &[CompiledBlock]) -> Self {
        let n = region_blocks.len();
        let mut ip_to_pos = std::collections::HashMap::with_capacity(n);
        let mut summaries = Vec::with_capacity(n);
        let mut cold_ops = Vec::new();
        let mut cold_bases = Vec::with_capacity(n);
        let mut uses_mmx = false;
        let mut uses_xmm = false;
        for (pos, &(ip, id)) in region_blocks.iter().enumerate() {
            ip_to_pos.insert(ip, pos);
            let block = &all_blocks[id.0 as usize];
            summaries.push(summarize_block_flags(block));
            let (b_mmx, b_xmm) = block_vector_usage(block);
            uses_mmx |= b_mmx;
            uses_xmm |= b_xmm;
            cold_bases.push(cold_ops.len());
            cold_ops.extend_from_slice(&block.cold);
        }

        // Backward CFG fixed-point flag liveness across the region:
        // a block's entry flags are live iff it reads them locally or can reach an
        // external exit / flag-reading successor without overwriting all 6 flags.
        let mut live_in: Vec<bool> = summaries.iter().map(|s| s.reads_entry).collect();
        let mut changed = true;
        while changed {
            changed = false;
            for (pos, &(_, id)) in region_blocks.iter().enumerate().rev() {
                if !live_in[pos] && !summaries[pos].overwrites_all {
                    let succ_live = match &all_blocks[id.0 as usize].terminator {
                        Terminator::Fallthrough { next_ip, .. }
                        | Terminator::JumpDirect {
                            target_ip: next_ip, ..
                        } => ip_to_pos.get(next_ip).is_none_or(|&s| live_in[s]),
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
                            ip_to_pos.get(taken_ip).is_none_or(|&s| live_in[s])
                                || ip_to_pos.get(fallthrough_ip).is_none_or(|&s| live_in[s])
                        }
                        Terminator::CallDirect { target_ip, .. } => {
                            ip_to_pos.get(target_ip).is_none_or(|&s| live_in[s])
                        }
                        Terminator::JumpIndirect { .. }
                        | Terminator::CallIndirect { .. }
                        | Terminator::Ret { .. }
                        | Terminator::Trap { .. } => true,
                    };
                    if succ_live {
                        live_in[pos] = true;
                        changed = true;
                    }
                }
            }
        }

        Self {
            block_reads_flags: live_in,
            cold_ops,
            cold_bases,
            uses_mmx,
            uses_xmm,
        }
    }
}

/// Compiled native code for a connected multi-block region.
pub(super) struct JitRegion {
    pub buffer: ExecBuffer,
    pub cold_ops: Box<[ColdOp]>,
    pub _trap_messages: Box<[Box<str>]>,
}

pub(super) enum JitOutcome {
    Returned,
    ContinueAt(u32),
    Smc(u32),
    StepLimit(u32),
    Error(anyhow::Error),
}

impl JitRegion {
    pub fn run(
        &self,
        state: &mut CpuState,
        memory: &mut Memory<'_>,
        stats: &mut JitStats,
    ) -> JitOutcome {
        let mut error_slot: Option<anyhow::Error> = None;
        let tlb_ptr = memory.jit_tlb_ptr();
        let stack_ptr = memory.stack_ptr();
        let initial_rev = memory.code_revision;
        let initial_storage_epoch = memory.storage_epoch();
        let mut ctx = JitContext {
            regs: [
                state.regs[0],
                state.regs[1],
                state.regs[2],
                state.regs[3],
                state.regs[4],
                state.regs[5],
                state.regs[6],
                state.regs[7],
            ],
            mmx: state.mmx,
            xmm: xmm_to_u64_pairs(&state.xmm),
            xmm_scratch: [0; 2],
            read_seg: [SegCacheEntry::EMPTY; SEG_CACHE_SLOTS],
            write_seg: [SegCacheEntry::EMPTY; SEG_CACHE_SLOTS],
            eflags: state.flags.materialize(),
            status: STATUS_OK,
            steps_remaining: (STEP_LIMIT.saturating_sub(state.steps)) as i64,
            exit_ip: state.ip,
            _pad: 0,
            tlb: tlb_ptr,
            stack_ptr,
            cpu: std::ptr::from_mut(state),
            memory: std::ptr::from_mut(memory),
            stats: std::ptr::from_mut(stats),
            error: std::ptr::from_mut(&mut error_slot),
            code_revision: initial_rev,
            storage_epoch: initial_storage_epoch,
            cold_ops: self.cold_ops.as_ptr(),
            _marker: PhantomData,
        };

        let entry = self.buffer.entry();
        // SAFETY: `ctx` is live and properly aligned for the entire call;
        // `JitRegion` owns `buffer` and `cold_ops` for the call duration.
        unsafe {
            entry(std::ptr::from_mut(&mut ctx));
        }
        #[cfg(debug_assertions)]
        {
            memory.assert_invariants();
            ctx.assert_seg_cache_invariants(memory);
        }

        state.regs[..8].copy_from_slice(&ctx.regs);
        state.regs[8] = 0;
        state.mmx = ctx.mmx;
        state.xmm = xmm_from_u64_pairs(&ctx.xmm);
        state.flags = FlagState::Materialized(ctx.eflags);
        let remaining = ctx.steps_remaining.max(0) as u64;
        state.steps = STEP_LIMIT.saturating_sub(remaining);
        state.ip = ctx.exit_ip;

        match ctx.status {
            STATUS_RETURNED => JitOutcome::Returned,
            STATUS_CONTINUE => JitOutcome::ContinueAt(ctx.exit_ip),
            STATUS_SMC => JitOutcome::Smc(ctx.exit_ip),
            STATUS_STEP_LIMIT => JitOutcome::StepLimit(ctx.exit_ip),
            _ => {
                let err = error_slot.unwrap_or_else(|| {
                    anyhow::anyhow!("native x86 JIT failed at {:#x}", ctx.exit_ip)
                });
                JitOutcome::Error(err)
            }
        }
    }
}

/// Slow-path memory read called from JIT on cache miss or flag-bank access.
/// `width_and_slot` packs `width_bytes | (slot_tag << 8)` where `slot_tag == 0` skips segment cache fill
/// and `1..=SEG_CACHE_SLOTS` populates `ctx.read_seg[slot_tag - 1]`.
pub(super) extern "C" fn helper_read(
    ctx_ptr: *mut JitContext<'_, '_>,
    addr: u64,
    width_and_slot: u64,
    fault_ip: u64,
) -> u64 {
    let ctx = unsafe { &mut *ctx_ptr };
    unsafe { (*ctx.stats).slow_reads += 1 };
    let width_bytes = (width_and_slot & 0xff) as usize;
    let slot = SegCacheSlot::from_tag(((width_and_slot >> 8) & 0xff) as usize);
    let Some(width) = Width::from_bytes(width_bytes) else {
        ctx.record_error(
            fault_ip as u32,
            anyhow::anyhow!("native x86 {:#x}: invalid read width", fault_ip as u32),
        );
        return 0;
    };
    match ctx.with_memory_mut(|memory| memory.read(addr as u32, width)) {
        Ok(value) => {
            if let Some(slot) = slot {
                ctx.fill_seg_cache(slot, addr as u32, false);
            }
            value
        }
        Err(err) => {
            ctx.record_error(
                fault_ip as u32,
                err.context(format!("native x86 {:#x}", fault_ip as u32)),
            );
            0
        }
    }
}

/// Slow-path memory write called from JIT on cache miss, CoW promotion, flag access, or SMC.
/// `width_and_ip` packs `(fault_ip << 32) | (slot_tag << 8) | width_bytes`.
pub(super) extern "C" fn helper_write(
    ctx_ptr: *mut JitContext<'_, '_>,
    addr: u64,
    width_and_ip: u64,
    value: u64,
) {
    let ctx = unsafe { &mut *ctx_ptr };
    unsafe { (*ctx.stats).slow_writes += 1 };
    let width_bytes = (width_and_ip & 0xff) as usize;
    let slot = SegCacheSlot::from_tag(((width_and_ip >> 8) & 0xff) as usize);
    let fault_ip = (width_and_ip >> 32) as u32;
    let Some(width) = Width::from_bytes(width_bytes) else {
        ctx.record_error(
            fault_ip,
            anyhow::anyhow!("native x86 {fault_ip:#x}: invalid write width"),
        );
        return;
    };
    let expected_rev = ctx.code_revision;
    let (result, smc) = ctx.with_memory_mut(|memory| {
        let res = memory.write_for_jit(addr as u32, width, value);
        (res, memory.code_revision != expected_rev)
    });
    match result {
        Ok(()) => {
            if smc {
                ctx.status = STATUS_SMC;
            } else if let Some(slot) = slot {
                ctx.fill_seg_cache(slot, addr as u32, true);
            }
        }
        Err(err) => {
            ctx.record_error(fault_ip, err.context(format!("native x86 {fault_ip:#x}")));
        }
    }
}

/// Slow-path 128-bit memory read called from JIT on cache miss or flag-bank access.
/// Writes the 128-bit result into `ctx.xmm_scratch`.
pub(super) extern "C" fn helper_read128(
    ctx_ptr: *mut JitContext<'_, '_>,
    addr: u64,
    fault_ip: u64,
    slot_tag: u64,
) {
    let ctx = unsafe { &mut *ctx_ptr };
    unsafe { (*ctx.stats).slow_reads += 1 };
    let slot = SegCacheSlot::from_tag(slot_tag as usize);
    match ctx.with_memory_mut(|memory| memory.read_u128(addr as u32)) {
        Ok(value) => {
            ctx.xmm_scratch = [value as u64, (value >> 64) as u64];
            if let Some(slot) = slot {
                ctx.fill_seg_cache(slot, addr as u32, false);
            }
        }
        Err(err) => {
            ctx.record_error(
                fault_ip as u32,
                err.context(format!("native x86 {:#x}", fault_ip as u32)),
            );
        }
    }
}

/// Slow-path 128-bit memory write called from JIT on cache miss, CoW promotion, flag access, or SMC.
/// Reads the 128-bit value from `ctx.xmm_scratch`.
pub(super) extern "C" fn helper_write128(
    ctx_ptr: *mut JitContext<'_, '_>,
    addr: u64,
    fault_ip: u64,
    slot_tag: u64,
) {
    let ctx = unsafe { &mut *ctx_ptr };
    unsafe { (*ctx.stats).slow_writes += 1 };
    let [lo, hi] = ctx.xmm_scratch;
    let value = u128::from(lo) | (u128::from(hi) << 64);
    let slot = SegCacheSlot::from_tag(slot_tag as usize);
    let expected_rev = ctx.code_revision;
    let (result, smc) = ctx.with_memory_mut(|memory| {
        let res = memory.write_u128_for_jit(addr as u32, value);
        (res, memory.code_revision != expected_rev)
    });
    match result {
        Ok(()) => {
            if smc {
                ctx.status = STATUS_SMC;
            } else if let Some(slot) = slot {
                ctx.fill_seg_cache(slot, addr as u32, true);
            }
        }
        Err(err) => {
            ctx.record_error(
                fault_ip as u32,
                err.context(format!("native x86 {:#x}", fault_ip as u32)),
            );
        }
    }
}

/// Cold instruction fallback called from JIT (all guest regs/mmx/xmm/eflags/steps synced in `ctx`).
pub(super) extern "C" fn helper_cold(
    ctx_ptr: *mut JitContext<'_, '_>,
    cold_index: u64,
    fault_ip: u64,
    _unused: u64,
) {
    let ctx = unsafe { &mut *ctx_ptr };
    let cpu = unsafe { &mut *ctx.cpu };
    unsafe { (*ctx.stats).cold_ops += 1 };
    let cold_op = unsafe { &*ctx.cold_ops.add(cold_index as usize) };

    cpu.regs[..8].copy_from_slice(&ctx.regs);
    cpu.regs[8] = 0;
    cpu.mmx = ctx.mmx;
    cpu.xmm = xmm_from_u64_pairs(&ctx.xmm);
    cpu.flags = FlagState::Materialized(ctx.eflags);
    let remaining = ctx.steps_remaining.max(0) as u64;
    cpu.steps = STEP_LIMIT.saturating_sub(remaining);

    let expected_rev = ctx.code_revision;
    let (result, smc) = ctx.with_memory_mut(|memory| {
        let res = cpu.exec_cold(cold_op, memory);
        (res, memory.code_revision != expected_rev)
    });

    ctx.regs.copy_from_slice(&cpu.regs[..8]);
    ctx.mmx = cpu.mmx;
    ctx.xmm = xmm_to_u64_pairs(&cpu.xmm);
    ctx.eflags = cpu.flags.materialize();
    ctx.steps_remaining = (STEP_LIMIT.saturating_sub(cpu.steps)) as i64;

    match result {
        Ok(()) => {
            if smc {
                ctx.status = STATUS_SMC;
            }
        }
        Err(err) => {
            ctx.record_error(
                fault_ip as u32,
                err.context(format!("native x86 {:#x}", fault_ip as u32)),
            );
        }
    }
}

/// Exact shift-with-flags helper for `Shl/Shr/Sar { flags: true }` preserving AF and OF when count != 1.
/// `op_and_count` packs `(ShiftOp as u8) | ((count as u64) << 8)`.
pub(super) extern "C" fn helper_shift_flags(
    ctx_ptr: *mut JitContext<'_, '_>,
    op_and_count: u64,
    reg_index: u64,
    _unused: u64,
) {
    let ctx = unsafe { &mut *ctx_ptr };
    let op_kind = (op_and_count & 0xff) as u8;
    let count = ((op_and_count >> 8) & 31) as u32;
    if count == 0 {
        return;
    }
    let slot = (reg_index as usize) & 7;
    let v = ctx.regs[slot];
    let (res, cf, of_one) = if op_kind == ShiftOp::Shl as u8 {
        let res = v << count;
        let cf = (v & (1u32 << (32 - count))) != 0;
        let of = ((res & 0x8000_0000) != 0) ^ cf;
        (res, cf, of)
    } else if op_kind == ShiftOp::Shr as u8 {
        let res = v >> count;
        let cf = (v & (1u32 << (count - 1))) != 0;
        let of = (v & 0x8000_0000) != 0;
        (res, cf, of)
    } else {
        let res = ((v as i32) >> count) as u32;
        let cf = (((v as i32) >> (count - 1)) & 1) != 0;
        (res, cf, false)
    };
    ctx.regs[slot] = res;
    let mut bits = (ctx.eflags & (AF | OF)) | zsp_bits(res, IntWidth::Dword);
    if cf {
        bits |= CF;
    }
    if count == 1 {
        bits &= !OF;
        if of_one {
            bits |= OF;
        }
    }
    ctx.eflags = bits;
}

/// Deferred terminator trap helper.
pub(super) extern "C" fn helper_trap(
    ctx_ptr: *mut JitContext<'_, '_>,
    fault_ip: u64,
    msg_ptr: u64,
    msg_len: u64,
) {
    let ctx = unsafe { &mut *ctx_ptr };
    let bytes = unsafe { std::slice::from_raw_parts(msg_ptr as *const u8, msg_len as usize) };
    let msg = std::str::from_utf8(bytes).unwrap_or("unsupported native x86 instruction");
    ctx.status = STATUS_ERROR;
    ctx.exit_ip = fault_ip as u32;
    unsafe {
        *ctx.error = Some(anyhow::anyhow!("native x86 {:#x}: {msg}", fault_ip as u32));
    }
}

/// Helper for indirect jump/call operand read (only used when terminator is JumpIndirect/CallIndirect).
pub(super) extern "C" fn helper_read_reg_view(
    ctx_ptr: *mut JitContext<'_, '_>,
    slot_shift_width: u64,
    _a2: u64,
    _a3: u64,
) -> u64 {
    let ctx = unsafe { &mut *ctx_ptr };
    let slot = (slot_shift_width & 7) as usize;
    let shift = ((slot_shift_width >> 8) & 31) as u32;
    let width = match (slot_shift_width >> 16) & 7 {
        1 => IntWidth::Byte,
        2 => IntWidth::Word,
        _ => IntWidth::Dword,
    };
    let _ = RegSlot::EAX;
    u64::from((ctx.regs[slot] >> shift) & width.mask32())
}
