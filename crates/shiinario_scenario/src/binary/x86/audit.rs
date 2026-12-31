//! Offline static auditor for embedded 32-bit x86 (`0x0276`) native routines in `.scn` files.
//!
//! Uses the exact same `iced_x86` decoder, `lower::lower_block` Micro-IR lowering,
//! and native JIT region compiler as runtime execution so static reports stay
//! invariant-consistent with runtime behavior.
use super::ir::{BlockId, ColdOp, CompiledBlock, MicroOp, Terminator};
use super::{DECODE_LIMIT, MAX_BLOCK_LEN, lower};
use iced_x86::{Decoder, DecoderOptions, FlowControl, Instruction, Mnemonic, OpKind};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

const SCRIPT_BASE: u32 = 0x1000_0000;
const AUDIT_MAX_REGION_BLOCKS: usize = 512;

/// Static `0x0276` callsite offset and target offset inside a `.scn` binary.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
struct ScnOffset(u32);

/// One static trap or decode failure encountered while traversing a routine's CFG.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct TrapSite {
    pub offset: u32,
    pub in_loop: bool,
    pub message: String,
}

/// Static JIT readiness and risk report for one `0x0276` native x86 routine.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct RoutineAudit {
    pub entry_offset: u32,
    pub callsites: Vec<u32>,
    pub blocks: usize,
    pub loop_blocks: usize,
    pub instructions: usize,
    pub loop_instructions: usize,
    pub code_bytes: usize,
    pub has_ret: bool,
    pub uses_mmx: bool,
    pub uses_xmm: bool,
    pub mixed_mmx_xmm: bool,
    pub pic_self_base: bool,
    pub mem_writes_total: usize,
    pub mem_writes_in_loops: usize,
    pub has_indirect_jump: bool,
    pub has_indirect_call: bool,
    pub exceeded_region_limit: bool,
    pub cold_ops_total: usize,
    pub cold_ops_in_loops: usize,
    pub cold_mnemonics: BTreeMap<String, usize>,
    pub loop_cold_mnemonics: BTreeMap<String, usize>,
    pub loop_cold_forms: BTreeMap<String, usize>,
    pub traps: Vec<TrapSite>,
    pub jit_compile_error: Option<String>,
}

/// Static audit report for all native x86 routines discovered in one `.scn` file.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct ScnX86Audit {
    pub name: String,
    pub size_bytes: usize,
    pub rejected_candidates: usize,
    pub routines: Vec<RoutineAudit>,
}

/// Aggregated static audit across one or more `.scn` files (e.g., an entire game archive set).
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct AggregateX86Audit {
    pub scn_files_scanned: usize,
    pub scn_files_with_x86: usize,
    pub rejected_candidates: usize,
    pub routines_total: usize,
    pub routines_with_traps: usize,
    pub routines_with_loop_cold_ops: usize,
    pub routines_with_pic_self_base: usize,
    pub routines_with_mixed_mmx_xmm: usize,
    pub routines_with_jit_compile_error: usize,
    pub top_loop_cold_mnemonics: Vec<(String, usize)>,
    pub top_loop_cold_forms: Vec<(String, usize)>,
    pub top_cold_mnemonics: Vec<(String, usize)>,
    pub top_traps: Vec<(String, usize)>,
    pub files: Vec<ScnX86Audit>,
}

impl AggregateX86Audit {
    pub fn from_files(all_files: Vec<ScnX86Audit>, include_empty_files: bool) -> Self {
        let mut scn_files_with_x86 = 0usize;
        let mut rejected_candidates = 0usize;
        let mut routines_total = 0usize;
        let mut routines_with_traps = 0usize;
        let mut routines_with_loop_cold_ops = 0usize;
        let mut routines_with_pic_self_base = 0usize;
        let mut routines_with_mixed_mmx_xmm = 0usize;
        let mut routines_with_jit_compile_error = 0usize;
        let mut loop_cold_totals = BTreeMap::<String, usize>::new();
        let mut loop_cold_form_totals = BTreeMap::<String, usize>::new();
        let mut cold_totals = BTreeMap::<String, usize>::new();
        let mut trap_totals = BTreeMap::<String, usize>::new();
        let mut files = Vec::new();
        let scn_files_scanned = all_files.len();

        for file in all_files {
            rejected_candidates += file.rejected_candidates;
            if !file.routines.is_empty() {
                scn_files_with_x86 += 1;
            }
            for routine in &file.routines {
                routines_total += 1;
                if !routine.traps.is_empty() {
                    routines_with_traps += 1;
                }
                if routine.cold_ops_in_loops > 0 {
                    routines_with_loop_cold_ops += 1;
                }
                if routine.pic_self_base {
                    routines_with_pic_self_base += 1;
                }
                if routine.mixed_mmx_xmm {
                    routines_with_mixed_mmx_xmm += 1;
                }
                if routine.jit_compile_error.is_some() {
                    routines_with_jit_compile_error += 1;
                }
                for (mnemonic, &count) in &routine.loop_cold_mnemonics {
                    *loop_cold_totals.entry(mnemonic.clone()).or_default() += count;
                }
                for (form, &count) in &routine.loop_cold_forms {
                    *loop_cold_form_totals.entry(form.clone()).or_default() += count;
                }
                for (mnemonic, &count) in &routine.cold_mnemonics {
                    *cold_totals.entry(mnemonic.clone()).or_default() += count;
                }
                for trap in &routine.traps {
                    *trap_totals.entry(trap.message.clone()).or_default() += 1;
                }
            }
            if include_empty_files || !file.routines.is_empty() {
                files.push(file);
            }
        }

        Self {
            scn_files_scanned,
            scn_files_with_x86,
            rejected_candidates,
            routines_total,
            routines_with_traps,
            routines_with_loop_cold_ops,
            routines_with_pic_self_base,
            routines_with_mixed_mmx_xmm,
            routines_with_jit_compile_error,
            top_loop_cold_mnemonics: sorted_counts_desc(loop_cold_totals),
            top_loop_cold_forms: sorted_counts_desc(loop_cold_form_totals),
            top_cold_mnemonics: sorted_counts_desc(cold_totals),
            top_traps: sorted_counts_desc(trap_totals),
            files,
        }
    }
}

fn sorted_counts_desc(map: BTreeMap<String, usize>) -> Vec<(String, usize)> {
    let mut pairs: Vec<(String, usize)> = map.into_iter().collect();
    pairs.sort_by(|(ka, va), (kb, vb)| vb.cmp(va).then_with(|| ka.cmp(kb)));
    pairs
}

/// Scan a `.scn` binary for static `0x0276` native x86 callsites (`[0x76, 0x02, tag, offset_le32]`
/// where `tag` encodes a `script_base + offset` operand: `0x44`, `0x84`, or `0xc4`).
fn discover_static_entries(data: &[u8]) -> BTreeMap<ScnOffset, Vec<u32>> {
    let mut entries: BTreeMap<ScnOffset, Vec<u32>> = BTreeMap::new();
    if data.len() < 7 {
        return entries;
    }
    let last_start = data.len() - 7;
    for pos in 0..=last_start {
        if data[pos] == 0x76 && data[pos + 1] == 0x02 {
            let tag = data[pos + 2];
            if matches!(tag, 0x44 | 0x84 | 0xc4) {
                let target = u32::from_le_bytes([
                    data[pos + 3],
                    data[pos + 4],
                    data[pos + 5],
                    data[pos + 6],
                ]);
                if (target as usize) < data.len() {
                    entries
                        .entry(ScnOffset(target))
                        .or_default()
                        .push(pos as u32);
                }
            }
        }
    }
    entries
}

/// Decode one x86 instruction at `ip` inside `data` (mapped at `SCRIPT_BASE`).
fn decode_static_instruction(data: &[u8], ip: u32) -> Result<(Instruction, usize), String> {
    let offset = ip
        .checked_sub(SCRIPT_BASE)
        .map(|o| o as usize)
        .filter(|&o| o < data.len())
        .ok_or_else(|| format!("instruction address {ip:#x} outside script"))?;
    let end = (offset + 15).min(data.len());
    let instr =
        Decoder::with_ip(32, &data[offset..end], u64::from(ip), DecoderOptions::NONE).decode();
    if instr.is_invalid() {
        return Err(format!("invalid native x86 instruction at {ip:#x}"));
    }
    if instr.has_lock_prefix() {
        return Err(format!("native x86 LOCK is unsupported at {ip:#x}"));
    }
    let len = instr.len();
    if offset + len > data.len() {
        return Err(format!("truncated native x86 instruction at {ip:#x}"));
    }
    Ok((instr, len))
}

struct DecodedStaticBlock {
    ip: u32,
    instructions: Vec<Instruction>,
    compiled: CompiledBlock,
    decode_error: Option<(u32, String)>,
}

fn decode_static_block(
    data: &[u8],
    start_ip: u32,
    decoded_budget: &mut usize,
) -> Result<DecodedStaticBlock, String> {
    let mut instructions = Vec::with_capacity(16);
    let mut address = start_ip;
    let mut finished = false;
    let mut decode_error = None;

    while !finished && instructions.len() < MAX_BLOCK_LEN {
        if *decoded_budget >= DECODE_LIMIT {
            decode_error = Some((
                address,
                "native x86 decoded instruction limit exceeded".into(),
            ));
            finished = true;
        } else {
            match decode_static_instruction(data, address) {
                Ok((instr, _len)) => {
                    *decoded_budget += 1;
                    address = instr.next_ip32();
                    finished = instr.flow_control() != FlowControl::Next;
                    instructions.push(instr);
                }
                Err(err) => {
                    if instructions.is_empty() {
                        return Err(err);
                    }
                    decode_error = Some((address, err));
                    finished = true;
                }
            }
        }
    }

    let compiled = lower::lower_block(&instructions);
    Ok(DecodedStaticBlock {
        ip: start_ip,
        instructions,
        compiled,
        decode_error,
    })
}

fn block_successors(term: &Terminator) -> [Option<u32>; 2] {
    match *term {
        Terminator::Fallthrough { next_ip, .. } => [Some(next_ip), None],
        Terminator::JumpDirect { target_ip, .. } => [Some(target_ip), None],
        Terminator::Branch {
            taken_ip,
            fallthrough_ip,
            ..
        }
        | Terminator::Loop {
            taken_ip,
            fallthrough_ip,
            ..
        } => [Some(taken_ip), Some(fallthrough_ip)],
        Terminator::CallDirect {
            target_ip,
            return_ip,
            ..
        } => [Some(target_ip), Some(return_ip)],
        Terminator::CallIndirect { return_ip, .. } => [Some(return_ip), None],
        Terminator::JumpIndirect { .. } | Terminator::Ret { .. } | Terminator::Trap { .. } => {
            [None, None]
        }
    }
}

/// Compute `in_loop[i] == true` iff block `i` can reach itself via 1+ CFG edges.
fn compute_loop_membership(adj: &[Vec<usize>]) -> Vec<bool> {
    let n = adj.len();
    let mut in_loop = vec![false; n];
    let mut visited = vec![false; n];
    let mut queue = VecDeque::new();

    for start in 0..n {
        visited.fill(false);
        queue.clear();
        for &succ in &adj[start] {
            if succ == start {
                in_loop[start] = true;
            } else if !visited[succ] {
                visited[succ] = true;
                queue.push_back(succ);
            }
        }
        while !in_loop[start]
            && let Some(node) = queue.pop_front()
        {
            for &succ in &adj[node] {
                if succ == start {
                    in_loop[start] = true;
                } else if !visited[succ] {
                    visited[succ] = true;
                    queue.push_back(succ);
                }
            }
        }
    }
    in_loop
}

fn operand_shape(instr: &Instruction, op: u32) -> &'static str {
    match instr.op_kind(op) {
        OpKind::Register => {
            let size = instr.op_register(op).size();
            match size {
                1 => "r8",
                2 => "r16",
                4 => "r32",
                8 => "mm",
                16 => "xmm",
                _ => "reg",
            }
        }
        OpKind::Memory => match instr.memory_size().size() {
            1 => "m8",
            2 => "m16",
            4 => "m32",
            8 => "m64",
            16 => "m128",
            _ => "mem",
        },
        OpKind::Immediate8
        | OpKind::Immediate8to16
        | OpKind::Immediate8to32
        | OpKind::Immediate16
        | OpKind::Immediate32 => "imm",
        _ => "op",
    }
}

fn format_cold_form(instr: &Instruction) -> String {
    let mut out = format!("{:?}", instr.mnemonic());
    let count = instr.op_count();
    if count > 0 {
        out.push('(');
        for idx in 0..count {
            if idx > 0 {
                out.push(',');
            }
            out.push_str(operand_shape(instr, idx));
        }
        out.push(')');
    }
    out
}

fn instruction_writes_memory(instr: &Instruction) -> bool {
    let writes_op0 = instr.op0_kind() == OpKind::Memory
        && !matches!(
            instr.mnemonic(),
            Mnemonic::Cmp
                | Mnemonic::Test
                | Mnemonic::Lea
                | Mnemonic::Push
                | Mnemonic::Call
                | Mnemonic::Jmp
        );
    let writes_string = matches!(
        instr.mnemonic(),
        Mnemonic::Movsb
            | Mnemonic::Movsw
            | Mnemonic::Movsd
            | Mnemonic::Stosb
            | Mnemonic::Stosw
            | Mnemonic::Stosd
    );
    writes_op0 || writes_string
}

fn detect_vector_usage(block: &CompiledBlock) -> (bool, bool) {
    let mut uses_mmx = false;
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
            _ => {}
        }
    }
    (uses_mmx, uses_xmm)
}

/// Audit a single native x86 entry point at `entry_offset` within `data`.
/// Returns `None` if the very first instruction at `entry_offset` fails to decode.
pub fn audit_native_entry(
    data: &[u8],
    entry_offset: u32,
    callsites: Vec<u32>,
) -> Option<RoutineAudit> {
    let entry_ip = SCRIPT_BASE.checked_add(entry_offset)?;
    let mut decoded_budget = 0usize;
    let first_block = decode_static_block(data, entry_ip, &mut decoded_budget).ok()?;

    let mut blocks: Vec<DecodedStaticBlock> = Vec::with_capacity(16);
    let mut ip_to_idx: BTreeMap<u32, usize> = BTreeMap::new();
    let mut queue: VecDeque<usize> = VecDeque::new();
    let mut traps: Vec<TrapSite> = Vec::new();
    let mut trap_ips_seen: BTreeSet<u32> = BTreeSet::new();
    let mut exceeded_region_limit = false;

    ip_to_idx.insert(entry_ip, 0);
    blocks.push(first_block);
    queue.push_back(0);

    while let Some(idx) = queue.pop_front() {
        let succ_ips = block_successors(&blocks[idx].compiled.terminator);
        for candidate in succ_ips.into_iter().flatten() {
            if let std::collections::btree_map::Entry::Vacant(slot) = ip_to_idx.entry(candidate) {
                if blocks.len() >= AUDIT_MAX_REGION_BLOCKS {
                    exceeded_region_limit = true;
                } else {
                    match decode_static_block(data, candidate, &mut decoded_budget) {
                        Ok(blk) => {
                            let new_idx = blocks.len();
                            slot.insert(new_idx);
                            blocks.push(blk);
                            queue.push_back(new_idx);
                        }
                        Err(err) => {
                            if trap_ips_seen.insert(candidate) {
                                traps.push(TrapSite {
                                    offset: candidate.wrapping_sub(SCRIPT_BASE),
                                    in_loop: false,
                                    message: err,
                                });
                            }
                        }
                    }
                }
            }
        }
    }

    let mut adj: Vec<Vec<usize>> = Vec::with_capacity(blocks.len());
    for blk in &blocks {
        let mut succs = Vec::new();
        for target in block_successors(&blk.compiled.terminator)
            .into_iter()
            .flatten()
        {
            if let Some(&target_idx) = ip_to_idx.get(&target) {
                succs.push(target_idx);
            }
        }
        adj.push(succs);
    }
    let in_loop = compute_loop_membership(&adj);

    let mut loop_blocks = 0usize;
    let mut has_ret = false;
    let mut uses_mmx = false;
    let mut uses_xmm = false;
    let mut pic_self_base = false;
    let mut has_indirect_jump = false;
    let mut has_indirect_call = false;

    // Deduplicate instruction-level metrics by guest IP so fallthrough blocks that
    // overlap a loop header never double-count instructions or downgrade `in_loop`.
    struct InsnFact {
        byte_len: usize,
        in_loop: bool,
        writes_mem: bool,
        cold_mnemonic: Option<String>,
        cold_form: Option<String>,
    }
    let mut insn_facts = BTreeMap::<u32, InsnFact>::new();
    let mut trap_map = BTreeMap::<u32, TrapSite>::new();
    for trap in traps {
        trap_map.insert(SCRIPT_BASE.wrapping_add(trap.offset), trap);
    }

    for (idx, blk) in blocks.iter().enumerate() {
        let blk_in_loop = in_loop[idx];
        if blk_in_loop {
            loop_blocks += 1;
        }

        let (b_mmx, b_xmm) = detect_vector_usage(&blk.compiled);
        uses_mmx |= b_mmx;
        uses_xmm |= b_xmm;

        for (op_idx, &op) in blk.compiled.ops.iter().enumerate() {
            let instr = &blk.instructions[op_idx];
            let ip = instr.ip32();
            let writes_mem = instruction_writes_memory(instr);
            let mut cold_mnemonic = None;
            let mut cold_form = None;
            if let MicroOp::Cold(cold_idx) = op {
                let cold = &blk.compiled.cold[cold_idx as usize];
                if let ColdOp::Trap(msg) = cold {
                    trap_map
                        .entry(ip)
                        .and_modify(|t| t.in_loop |= blk_in_loop)
                        .or_insert_with(|| TrapSite {
                            offset: ip.wrapping_sub(SCRIPT_BASE),
                            in_loop: blk_in_loop,
                            message: msg.to_string(),
                        });
                } else {
                    cold_mnemonic = Some(format!("{:?}", instr.mnemonic()));
                    cold_form = Some(format_cold_form(instr));
                }
            }
            insn_facts
                .entry(ip)
                .and_modify(|fact| {
                    fact.in_loop |= blk_in_loop;
                })
                .or_insert(InsnFact {
                    byte_len: instr.len(),
                    in_loop: blk_in_loop,
                    writes_mem,
                    cold_mnemonic,
                    cold_form,
                });
        }

        if blk.compiled.has_terminator_step
            && let Some(term_instr) = blk.instructions.last()
        {
            let ip = term_instr.ip32();
            insn_facts
                .entry(ip)
                .and_modify(|fact| {
                    fact.in_loop |= blk_in_loop;
                })
                .or_insert(InsnFact {
                    byte_len: term_instr.len(),
                    in_loop: blk_in_loop,
                    writes_mem: false,
                    cold_mnemonic: None,
                    cold_form: None,
                });
        }

        if let Some((err_ip, ref msg)) = blk.decode_error {
            trap_map
                .entry(err_ip)
                .and_modify(|t| t.in_loop |= blk_in_loop)
                .or_insert_with(|| TrapSite {
                    offset: err_ip.wrapping_sub(SCRIPT_BASE),
                    in_loop: blk_in_loop,
                    message: msg.clone(),
                });
        }

        match &blk.compiled.terminator {
            Terminator::Ret { .. } => {
                has_ret = true;
            }
            Terminator::JumpIndirect { .. } => {
                has_indirect_jump = true;
            }
            Terminator::CallIndirect { .. } => {
                has_indirect_call = true;
            }
            Terminator::CallDirect {
                target_ip,
                return_ip,
                ..
            } => {
                // Classic `call +0; pop reg` PIC self-base pattern.
                if target_ip == return_ip
                    && let Some(&next_idx) = ip_to_idx.get(return_ip)
                    && blocks[next_idx]
                        .instructions
                        .first()
                        .is_some_and(|i| i.mnemonic() == Mnemonic::Pop)
                {
                    pic_self_base = true;
                }
            }
            Terminator::Trap { ip, message } => {
                trap_map
                    .entry(*ip)
                    .and_modify(|t| t.in_loop |= blk_in_loop)
                    .or_insert_with(|| TrapSite {
                        offset: ip.wrapping_sub(SCRIPT_BASE),
                        in_loop: blk_in_loop,
                        message: message.to_string(),
                    });
            }
            Terminator::Fallthrough { .. }
            | Terminator::JumpDirect { .. }
            | Terminator::Branch { .. }
            | Terminator::Loop { .. } => {}
        }
    }

    let mut instructions = 0usize;
    let mut loop_instructions = 0usize;
    let mut code_bytes = 0usize;
    let mut mem_writes_total = 0usize;
    let mut mem_writes_in_loops = 0usize;
    let mut cold_ops_total = 0usize;
    let mut cold_ops_in_loops = 0usize;
    let mut cold_mnemonics = BTreeMap::<String, usize>::new();
    let mut loop_cold_mnemonics = BTreeMap::<String, usize>::new();
    let mut loop_cold_forms = BTreeMap::<String, usize>::new();

    for fact in insn_facts.values() {
        instructions += 1;
        code_bytes += fact.byte_len;
        if fact.in_loop {
            loop_instructions += 1;
        }
        if fact.writes_mem {
            mem_writes_total += 1;
            if fact.in_loop {
                mem_writes_in_loops += 1;
            }
        }
        if let Some(ref mnemonic) = fact.cold_mnemonic {
            cold_ops_total += 1;
            *cold_mnemonics.entry(mnemonic.clone()).or_default() += 1;
            if fact.in_loop {
                cold_ops_in_loops += 1;
                *loop_cold_mnemonics.entry(mnemonic.clone()).or_default() += 1;
                if let Some(ref form) = fact.cold_form {
                    *loop_cold_forms.entry(form.clone()).or_default() += 1;
                }
            }
        }
    }

    // Dry-run native JIT compilation on supported JIT hosts to catch silent interpreter fallbacks.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    let jit_compile_error = {
        let mut region_blocks: Vec<(u32, BlockId)> = blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.ip, BlockId(i as u32)))
            .collect();
        if region_blocks.len() > 2 {
            region_blocks[1..].sort_by_key(|&(ip, _)| ip);
        }
        let compiled_blocks: Vec<CompiledBlock> = blocks.into_iter().map(|b| b.compiled).collect();
        #[cfg(target_arch = "x86_64")]
        let res = super::jit_x64::compile_region(&region_blocks, &compiled_blocks);
        #[cfg(target_arch = "aarch64")]
        let res = super::jit_aarch64::compile_region(&region_blocks, &compiled_blocks);
        res.err().map(|e| format!("{e:#}"))
    };
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let jit_compile_error = None;

    let mut traps: Vec<TrapSite> = trap_map.into_values().collect();
    traps.sort_by_key(|t| t.offset);

    Some(RoutineAudit {
        entry_offset,
        callsites,
        blocks: adj.len(),
        loop_blocks,
        instructions,
        loop_instructions,
        code_bytes,
        has_ret,
        uses_mmx,
        uses_xmm,
        mixed_mmx_xmm: uses_mmx && uses_xmm,
        pic_self_base,
        mem_writes_total,
        mem_writes_in_loops,
        has_indirect_jump,
        has_indirect_call,
        exceeded_region_limit,
        cold_ops_total,
        cold_ops_in_loops,
        cold_mnemonics,
        loop_cold_mnemonics,
        loop_cold_forms,
        traps,
        jit_compile_error,
    })
}

/// Audit all static `0x0276` native x86 routines discovered inside one `.scn` binary.
pub fn audit_scn_x86(name: impl Into<String>, data: &[u8]) -> ScnX86Audit {
    let candidates = discover_static_entries(data);
    let mut routines = Vec::new();
    let mut rejected_candidates = 0usize;

    for (entry, callsites) in candidates {
        match audit_native_entry(data, entry.0, callsites) {
            Some(audit) => routines.push(audit),
            None => rejected_candidates += 1,
        }
    }

    ScnX86Audit {
        name: name.into(),
        size_bytes: data.len(),
        rejected_candidates,
        routines,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audit_discovers_0276_entries_and_flags_pic_loop_cold_and_traps() {
        // Reserve 3 x 7-byte `0x0276` callsite slots at offsets 0, 7, 14.
        let mut scn = vec![0u8; 21];

        // Routine 1: prologue Pushad (cold, outside loop), PIC `call +0; pop ebx`,
        // loop with Cwde (cold, inside loop) + memory write `mov [ebx], eax`, then ret.
        let r1_off = scn.len() as u32;
        #[rustfmt::skip]
        scn.extend_from_slice(&[
            0x60,                         // pushad (cold, NOT in loop)
            0xe8, 0x00, 0x00, 0x00, 0x00, // call +0
            0x5b,                         // pop ebx (PIC self-base!)
            0xb9, 0x10, 0x00, 0x00, 0x00, // mov ecx, 16
            // loop:
            0x98,                         // cwde (cold, IN loop)
            0x89, 0x03,                   // mov [ebx], eax (mem write, IN loop)
            0x49,                         // dec ecx
            0x75, 0xfa,                   // jne -6
            0x61,                         // popad (cold, NOT in loop)
            0xc3,                         // ret
        ]);

        // Routine 2: loop containing unsupported XMM op `paddq xmm0, xmm1` -> static Trap in loop.
        let r2_off = scn.len() as u32;
        #[rustfmt::skip]
        scn.extend_from_slice(&[
            0xb9, 0x04, 0x00, 0x00, 0x00, // mov ecx, 4
            // loop:
            0x66, 0x0f, 0xd4, 0xc1,       // paddq xmm0, xmm1 (unsupported -> ColdOp::Trap)
            0x49,                         // dec ecx
            0x75, 0xf9,                   // jne -7
            0xc3,                         // ret
        ]);

        // Invalid candidate target (LOCK NOP -> rejected at entry).
        let bad_off = scn.len() as u32;
        scn.extend_from_slice(&[0xf0, 0x90]);

        // Patch the three callsites at offsets 0, 7, 14.
        scn[0..3].copy_from_slice(&[0x76, 0x02, 0x84]);
        scn[3..7].copy_from_slice(&r1_off.to_le_bytes());
        scn[7..10].copy_from_slice(&[0x76, 0x02, 0x44]);
        scn[10..14].copy_from_slice(&r2_off.to_le_bytes());
        scn[14..17].copy_from_slice(&[0x76, 0x02, 0xc4]);
        scn[17..21].copy_from_slice(&bad_off.to_le_bytes());

        let file_audit = audit_scn_x86("synthetic.scn", &scn);
        assert_eq!(file_audit.rejected_candidates, 1);
        assert_eq!(file_audit.routines.len(), 2);

        let r1 = &file_audit.routines[0];
        assert_eq!(r1.entry_offset, r1_off);
        assert_eq!(r1.callsites, vec![0]);
        assert!(r1.pic_self_base);
        assert!(r1.has_ret);
        assert!(r1.loop_blocks >= 1);
        assert_eq!(r1.mem_writes_in_loops, 1);
        assert_eq!(r1.cold_ops_in_loops, 1);
        assert_eq!(r1.loop_cold_mnemonics.get("Cwde"), Some(&1));
        assert!(!r1.loop_cold_mnemonics.contains_key("Pushad"));
        assert_eq!(r1.cold_mnemonics.get("Pushad"), Some(&1));
        assert_eq!(r1.cold_mnemonics.get("Popad"), Some(&1));
        assert!(r1.traps.is_empty());
        assert_eq!(r1.jit_compile_error, None);

        let r2 = &file_audit.routines[1];
        assert_eq!(r2.entry_offset, r2_off);
        assert_eq!(r2.callsites, vec![7]);
        assert!(!r2.pic_self_base);
        assert_eq!(r2.traps.len(), 1);
        assert!(r2.traps[0].in_loop);
        assert!(r2.traps[0].message.contains("Paddq"));

        let agg = AggregateX86Audit::from_files(vec![file_audit], false);
        assert_eq!(agg.scn_files_scanned, 1);
        assert_eq!(agg.scn_files_with_x86, 1);
        assert_eq!(agg.routines_total, 2);
        assert_eq!(agg.routines_with_pic_self_base, 1);
        assert_eq!(agg.routines_with_loop_cold_ops, 1);
        assert_eq!(agg.routines_with_traps, 1);
        assert_eq!(agg.routines_with_jit_compile_error, 0);
        assert_eq!(agg.top_loop_cold_mnemonics, vec![("Cwde".to_string(), 1)]);
        assert_eq!(agg.top_traps.len(), 1);
    }
}
