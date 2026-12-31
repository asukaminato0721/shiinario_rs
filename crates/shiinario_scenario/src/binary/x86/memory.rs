use super::super::{BinaryVm, CELLS, MemoryRange, bank_base};
use super::Write;
use anyhow::{Context, Result, ensure};
use std::cell::Ref;

pub(super) const STACK_BASE: u32 = 0xf000_0000;
pub(super) const STACK_SIZE: usize = 64 * 1024;
pub(super) const FLAGS_BASE: u32 = STACK_BASE + STACK_SIZE as u32;
const MAPPED_LIMIT: usize = 256 * 1024 * 1024;

pub(super) const PAGE_SHIFT: u32 = 12;
// On x86-64 the JIT uses inline per-register SegCacheEntry, so the interpreter TLB stays compact (4 KiB).
#[cfg(target_arch = "x86_64")]
const TLB_BITS: u32 = 8;
#[cfg(not(target_arch = "x86_64"))]
const TLB_BITS: u32 = 11;
pub(super) const TLB_SIZE: usize = 1 << TLB_BITS;
const INVALID_PAGE_BASE: u32 = u32::MAX;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(super) enum Width {
    Byte = 1,
    Word = 2,
    Dword = 4,
    Qword = 8,
}
impl Width {
    #[inline(always)]
    pub const fn bytes(self) -> usize {
        self as usize
    }
    pub const fn from_bytes(size: usize) -> Option<Self> {
        match size {
            1 => Some(Self::Byte),
            2 => Some(Self::Word),
            4 => Some(Self::Dword),
            8 => Some(Self::Qword),
            _ => None,
        }
    }
}

/// Memory access width for JIT TLB probes (includes 128-bit XMM loads/stores).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub(super) enum AccessWidth {
    Byte = 1,
    Word = 2,
    Dword = 4,
    Qword = 8,
    Oword = 16,
}
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
impl AccessWidth {
    #[inline(always)]
    pub const fn bytes(self) -> usize {
        self as usize
    }
    #[inline(always)]
    pub const fn from_width(width: Width) -> Self {
        match width {
            Width::Byte => Self::Byte,
            Width::Word => Self::Word,
            Width::Dword => Self::Dword,
            Width::Qword => Self::Qword,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct SegmentId(usize);

#[derive(Clone, Copy)]
enum Backing {
    Vm,
    Stack,
    Flags,
}

enum SegmentStorage<'a> {
    Borrowed(&'a [u8]),
    Shared(Ref<'a, [u8]>),
    Owned(Vec<u8>),
}
impl SegmentStorage<'_> {
    #[inline(always)]
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Borrowed(bytes) => bytes,
            Self::Shared(bytes) => bytes,
            Self::Owned(bytes) => bytes,
        }
    }
    #[inline(always)]
    fn len(&self) -> usize {
        self.as_slice().len()
    }
    #[inline(always)]
    fn is_owned(&self) -> bool {
        matches!(self, Self::Owned(_))
    }
    #[inline(always)]
    fn as_raw_ptr(&mut self) -> *mut u8 {
        match self {
            Self::Borrowed(bytes) => bytes.as_ptr().cast_mut(),
            Self::Shared(bytes) => bytes.as_ptr().cast_mut(),
            Self::Owned(bytes) => bytes.as_mut_ptr(),
        }
    }
    fn make_owned(&mut self) -> &mut Vec<u8> {
        if !self.is_owned() {
            let owned = self.as_slice().to_vec();
            *self = Self::Owned(owned);
        }
        match self {
            Self::Owned(bytes) => bytes,
            Self::Borrowed(_) | Self::Shared(_) => unreachable!("promoted to owned storage"),
        }
    }
    fn into_owned(self) -> Option<Vec<u8>> {
        match self {
            Self::Owned(bytes) => Some(bytes),
            Self::Borrowed(_) | Self::Shared(_) => None,
        }
    }
}

/// Exact byte intervals within a `Segment` that have been decoded or verified
/// as executable x86 instructions. Writes outside these intervals cannot alter
/// cached code, even when data buffers share the same segment or 4 KiB page.
#[derive(Default)]
struct CodeCoverage {
    /// Sorted, disjoint, non-adjacent half-open `[start, end)` segment byte ranges.
    ranges: Vec<(usize, usize)>,
}
impl CodeCoverage {
    fn clear(&mut self) {
        self.ranges.clear();
    }

    fn mark(&mut self, start: usize, end: usize) -> bool {
        if start >= end {
            return false;
        }
        let first = self.ranges.partition_point(|&(_, r_end)| r_end < start);
        if let Some(&(r_start, r_end)) = self.ranges.get(first)
            && r_start <= start
            && end <= r_end
        {
            return false;
        }
        let last = self.ranges.partition_point(|&(r_start, _)| r_start <= end);
        let (merged_start, merged_end) = if first < last {
            (
                self.ranges[first].0.min(start),
                self.ranges[last - 1].1.max(end),
            )
        } else {
            (start, end)
        };
        self.ranges
            .splice(first..last, [(merged_start, merged_end)]);
        true
    }

    #[inline]
    fn overlaps(&self, start: usize, end: usize) -> bool {
        if self.ranges.is_empty() || start >= end {
            return false;
        }
        let idx = self.ranges.partition_point(|&(_, r_end)| r_end <= start);
        self.ranges
            .get(idx)
            .is_some_and(|&(r_start, _)| r_start < end)
    }

    #[inline]
    fn next_covered_at_or_after(&self, offset: usize) -> Option<usize> {
        let idx = self.ranges.partition_point(|&(_, r_end)| r_end <= offset);
        self.ranges
            .get(idx)
            .map(|&(r_start, _)| r_start.max(offset))
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[inline]
    fn non_code_window(&self, offset: usize, segment_len: usize) -> Option<(usize, usize)> {
        if offset >= segment_len {
            return None;
        }
        let idx = self.ranges.partition_point(|&(_, r_end)| r_end <= offset);
        let safe_end = match self.ranges.get(idx) {
            Some(&(r_start, _)) if r_start <= offset => return None,
            Some(&(r_start, _)) => r_start.min(segment_len),
            None => segment_len,
        };
        let safe_start = idx.checked_sub(1).map_or(0, |prev| self.ranges[prev].1);
        Some((safe_start, safe_end))
    }
}

struct Segment<'a> {
    base: u32,
    storage: SegmentStorage<'a>,
    backing: Backing,
    code: CodeCoverage,
    dirty_start: usize,
    dirty_end: usize,
}
impl Segment<'_> {
    #[inline(always)]
    fn contains(&self, address: u32, length: usize) -> Option<usize> {
        let offset = address.checked_sub(self.base)? as usize;
        let len = self.storage.len();
        (offset <= len && length <= len - offset).then_some(offset)
    }
    #[inline(always)]
    fn mark_dirty(&mut self, offset: usize, length: usize) {
        self.dirty_start = self.dirty_start.min(offset);
        self.dirty_end = self.dirty_end.max(offset + length);
    }
    #[inline(always)]
    fn jit_writable_storage(&self) -> bool {
        self.storage.is_owned()
            && match self.backing {
                Backing::Stack => true,
                Backing::Vm => self.dirty_start == 0 && self.dirty_end == self.storage.len(),
                Backing::Flags => false,
            }
    }
}

/// Compact 16-byte direct-mapped software TLB entry shared by interpreter and JIT.
///
/// Layout invariant (verified at compile time on 64-bit JIT targets):
/// - offset 0: `page_base` (`page << 12`, or `u32::MAX` when empty)
/// - offset 4: `read_limit` (`0..=65535`: max valid `(addr - page_base) + width` for reads)
/// - offset 6: `write_limit` (`read_limit` when `jit_writable`, else `0`)
/// - offset 8: `page_host_ptr` (live pointer to byte 0 of `page_base`, valid for `read_limit` bytes)
///
/// Safety invariant: whenever `read_limit > 0`, `page_base` is a 4096-aligned guest address with
/// `u64::from(page_base) + u64::from(read_limit) <= 2^32`, and `page_host_ptr` points to byte 0 of
/// `page_base` inside `segments[meta.seg_index]` with at least `read_limit` live bytes.
/// Any storage promotion invalidates all entries for that segment before replacing storage.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct TlbEntry {
    pub page_base: u32,
    pub read_limit: u16,
    pub write_limit: u16,
    pub page_host_ptr: *mut u8,
}
impl TlbEntry {
    const EMPTY: Self = Self {
        page_base: INVALID_PAGE_BASE,
        read_limit: 0,
        write_limit: 0,
        page_host_ptr: std::ptr::null_mut(),
    };
}
#[derive(Clone, Copy)]
struct TlbMeta {
    seg_index: u32,
    seg_page_offset: u32,
    fast_writable: bool,
}
impl TlbMeta {
    const EMPTY: Self = Self {
        seg_index: 0,
        seg_page_offset: 0,
        fast_writable: false,
    };
}
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub(super) type JitTlbEntry = TlbEntry;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const _: () = assert!(std::mem::size_of::<TlbEntry>() == 16);

/// Whole-segment direct cache entry indexed by guest base register in JIT.
///
/// Layout invariant (16 bytes):
/// - offset 0: `guest_base` (segment start address)
/// - offset 4: `fast_limit` (`len.saturating_sub(16)`: any `offset < fast_limit` guarantees at least
///   16 live contiguous bytes from `host_ptr + offset`, covering all widths `1..=16`; `0` when empty/unwritable)
/// - offset 8: `host_ptr` (live pointer to byte 0 of `guest_base`)
///
/// Safety invariant: whenever `fast_limit > 0`, `u64::from(guest_base) + u64::from(fast_limit) + 16 <= 2^32`,
/// `[guest_base, guest_base + fast_limit + 16)` is disjoint from the flag bank, and `host_ptr` remains
/// valid until `Memory::storage_epoch` increments.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct SegCacheEntry {
    pub guest_base: u32,
    pub fast_limit: u32,
    pub host_ptr: *mut u8,
}
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
impl SegCacheEntry {
    pub const EMPTY: Self = Self {
        guest_base: 0,
        fast_limit: 0,
        host_ptr: std::ptr::null_mut(),
    };
}
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const _: () = assert!(std::mem::size_of::<SegCacheEntry>() == 16);

#[derive(Clone, Copy)]
enum DirtyPolicy {
    ExactRange,
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    PromoteWholeVm,
}

#[inline(always)]
fn tlb_index(page: u32) -> usize {
    ((page ^ (page >> TLB_BITS)) & ((TLB_SIZE as u32) - 1)) as usize
}

/// Copy-on-write snapshots preserve aliasing and avoid copying read-only data.
/// VM writes commit only after RET succeeds.
pub(super) struct Memory<'a> {
    vm: &'a BinaryVm,
    segments: Vec<Segment<'a>>,
    tlb: Box<[TlbEntry; TLB_SIZE]>,
    tlb_meta: Box<[TlbMeta; TLB_SIZE]>,
    mapped: usize,
    pub code_revision: u64,
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    pub storage_epoch: u64,
}
impl<'a> Memory<'a> {
    pub fn new(vm: &'a BinaryVm) -> Self {
        let mut flags_bytes = Vec::with_capacity(CELLS * 4);
        for &value in &vm.banks[&6] {
            flags_bytes.extend_from_slice(&value.to_le_bytes());
        }
        Self {
            vm,
            segments: vec![
                Segment {
                    base: STACK_BASE,
                    storage: SegmentStorage::Owned(vec![0; STACK_SIZE]),
                    backing: Backing::Stack,
                    code: CodeCoverage::default(),
                    dirty_start: usize::MAX,
                    dirty_end: 0,
                },
                Segment {
                    base: FLAGS_BASE,
                    storage: SegmentStorage::Owned(flags_bytes),
                    backing: Backing::Flags,
                    code: CodeCoverage::default(),
                    dirty_start: usize::MAX,
                    dirty_end: 0,
                },
            ],
            tlb: Box::new([TlbEntry::EMPTY; TLB_SIZE]),
            tlb_meta: Box::new([TlbMeta::EMPTY; TLB_SIZE]),
            mapped: STACK_SIZE + CELLS * 4,
            code_revision: 0,
            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            storage_epoch: 0,
        }
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    pub fn lookup_seg_for_jit(&mut self, address: u32, for_write: bool) -> Option<SegCacheEntry> {
        if !matches!(self.flag_offset(address, 1), Ok(None)) {
            return None;
        }
        let idx = self
            .segments
            .iter()
            .position(|segment| segment.contains(address, 1).is_some())?;
        let segment = &mut self.segments[idx];
        if !matches!(segment.backing, Backing::Vm | Backing::Stack) {
            return None;
        }
        let len = segment.storage.len();
        let (window_start, window_end) = if for_write {
            if !segment.jit_writable_storage() {
                return None;
            }
            let offset = (address - segment.base) as usize;
            segment.code.non_code_window(offset, len)?
        } else {
            (0, len)
        };
        let guest_base = segment
            .base
            .checked_add(u32::try_from(window_start).ok()?)?;
        let limit = u32::try_from(window_end - window_start).ok()?;
        let fast_limit = limit.saturating_sub(16);
        let seg_start = u64::from(guest_base);
        let seg_end = seg_start + u64::from(limit);
        let flag_start = u64::from(bank_base(6));
        let flag_end = flag_start + (CELLS as u64);
        if fast_limit == 0
            || seg_end > (1u64 << 32)
            || (seg_start < flag_end && flag_start < seg_end)
        {
            return None;
        }
        // SAFETY: `window_start < window_end <= segment.storage.len()`, so adding
        // `window_start` stays in-bounds and has `limit` live bytes.
        let host_ptr = unsafe { segment.storage.as_raw_ptr().add(window_start) };
        Some(SegCacheEntry {
            guest_base,
            fast_limit,
            host_ptr,
        })
    }

    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[inline(always)]
    pub fn jit_tlb_ptr(&mut self) -> *mut JitTlbEntry {
        self.tlb.as_mut_ptr()
    }

    /// Raw pointer to the private 64 KiB stack buffer (`segments[0]`).
    /// Invariant: `segments[0]` is always `Owned(STACK_SIZE)`, non-executable, and never reallocates.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    #[inline(always)]
    pub fn stack_ptr(&mut self) -> *mut u8 {
        self.segments[0].storage.as_raw_ptr()
    }

    #[inline(always)]
    fn insert_tlb(&mut self, address: u32, segment_id: SegmentId) {
        let segment = &mut self.segments[segment_id.0];
        let page = address >> PAGE_SHIFT;
        let page_start = page << PAGE_SHIFT;
        if page_start < segment.base {
            return;
        }
        let seg_page_offset = (page_start - segment.base) as usize;
        let len = segment.storage.len();
        if seg_page_offset >= len {
            return;
        }
        let avail = len - seg_page_offset;
        let read_limit = avail.min(usize::from(u16::MAX)) as u16;
        let non_code_prefix = segment
            .code
            .next_covered_at_or_after(seg_page_offset)
            .map_or(avail, |code_start| code_start - seg_page_offset);
        let write_limit = if segment.jit_writable_storage() {
            non_code_prefix.min(usize::from(read_limit)) as u16
        } else {
            0
        };
        let fast_writable =
            segment.storage.is_owned() && non_code_prefix >= usize::from(read_limit);
        // SAFETY: `seg_page_offset < len`, so `as_raw_ptr().add(seg_page_offset)` stays in-bounds
        // and has at least `read_limit` live bytes.
        let page_host_ptr = unsafe { segment.storage.as_raw_ptr().add(seg_page_offset) };
        let idx = tlb_index(page);
        self.tlb[idx] = TlbEntry {
            page_base: page_start,
            read_limit,
            write_limit,
            page_host_ptr,
        };
        self.tlb_meta[idx] = TlbMeta {
            seg_index: segment_id.0 as u32,
            seg_page_offset: seg_page_offset as u32,
            fast_writable,
        };
    }

    fn invalidate_tlb_for(&mut self, segment_id: SegmentId) {
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        {
            self.storage_epoch = self.storage_epoch.wrapping_add(1);
        }
        let target = segment_id.0 as u32;
        for (entry, meta) in self.tlb.iter_mut().zip(self.tlb_meta.iter_mut()) {
            if entry.page_base != INVALID_PAGE_BASE && meta.seg_index == target {
                *entry = TlbEntry::EMPTY;
                *meta = TlbMeta::EMPTY;
            }
        }
    }

    fn locate_slow(&mut self, address: u32, length: usize) -> Result<(SegmentId, usize)> {
        if let Some((index, offset)) = self
            .segments
            .iter()
            .enumerate()
            .find_map(|(index, segment)| segment.contains(address, length).map(|off| (index, off)))
        {
            let id = SegmentId(index);
            self.insert_tlb(address, id);
            return Ok((id, offset));
        }

        let (base, storage) = match self.vm.memory_range(address, length)? {
            MemoryRange::Script(range) => (
                address - range.start as u32,
                SegmentStorage::Borrowed(&self.vm.data),
            ),
            MemoryRange::Scenario(base, _) => (
                base,
                SegmentStorage::Borrowed(&self.vm.scenarios[&base].data),
            ),
            MemoryRange::Heap(base, _) => {
                (base, SegmentStorage::Borrowed(&self.vm.allocations[&base]))
            }
            MemoryRange::Shared(base, _) => (
                base,
                SegmentStorage::Shared(self.vm.shared_regions[&base].borrow()),
            ),
            MemoryRange::Bank(bank, range) => {
                let base = address - range.start as u32;
                let size = CELLS * if bank == 6 { 1 } else { 4 };
                (
                    base,
                    SegmentStorage::Owned(self.vm.memory_read(base, size)?),
                )
            }
            MemoryRange::TaskBank(_, _, range) => {
                let base = address - range.start as u32;
                let size = CELLS * 4;
                (
                    base,
                    SegmentStorage::Owned(self.vm.memory_read(base, size)?),
                )
            }
        };
        let size = storage.len();
        ensure!(
            self.mapped
                .checked_add(size)
                .is_some_and(|total| total <= MAPPED_LIMIT),
            "native x86 mapped memory exceeds 256 MiB"
        );
        ensure!(
            u64::from(base) + size as u64 <= u64::from(STACK_BASE),
            "native x86 region overlaps private stack"
        );
        self.mapped += size;
        let id = SegmentId(self.segments.len());
        self.segments.push(Segment {
            base,
            storage,
            backing: Backing::Vm,
            code: CodeCoverage::default(),
            dirty_start: usize::MAX,
            dirty_end: 0,
        });
        self.insert_tlb(address, id);
        Ok((id, (address - base) as usize))
    }

    #[inline(always)]
    fn read_fixed<const N: usize>(&mut self, address: u32, width: Width) -> Result<[u8; N]> {
        let page = address >> PAGE_SHIFT;
        let entry = self.tlb[tlb_index(page)];
        let page_off = u64::from(address.wrapping_sub(entry.page_base));
        if page_off + (N as u64) <= u64::from(entry.read_limit) {
            let mut bytes = [0u8; N];
            // SAFETY: `TlbEntry` invariant guarantees `page_host_ptr` has `read_limit` live bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    entry.page_host_ptr.add(page_off as usize),
                    bytes.as_mut_ptr(),
                    N,
                );
            }
            return Ok(bytes);
        }
        let value = self.read_slow(address, width)?;
        let raw = value.to_le_bytes();
        let mut bytes = [0u8; N];
        bytes.copy_from_slice(&raw[..N]);
        Ok(bytes)
    }

    #[inline(always)]
    pub fn read_u8(&mut self, address: u32) -> Result<u8> {
        self.read_fixed::<1>(address, Width::Byte).map(|b| b[0])
    }

    #[inline(always)]
    pub fn read_u16(&mut self, address: u32) -> Result<u16> {
        self.read_fixed::<2>(address, Width::Word)
            .map(u16::from_le_bytes)
    }

    #[inline(always)]
    pub fn read_u32(&mut self, address: u32) -> Result<u32> {
        self.read_fixed::<4>(address, Width::Dword)
            .map(u32::from_le_bytes)
    }

    #[inline(always)]
    pub fn read_u64(&mut self, address: u32) -> Result<u64> {
        self.read_fixed::<8>(address, Width::Qword)
            .map(u64::from_le_bytes)
    }

    #[inline(always)]
    pub fn read_u128(&mut self, address: u32) -> Result<u128> {
        let page = address >> PAGE_SHIFT;
        let entry = self.tlb[tlb_index(page)];
        let page_off = u64::from(address.wrapping_sub(entry.page_base));
        if page_off + 16 <= u64::from(entry.read_limit) {
            let mut bytes = [0u8; 16];
            // SAFETY: `TlbEntry` invariant guarantees `page_host_ptr` has `read_limit` live bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    entry.page_host_ptr.add(page_off as usize),
                    bytes.as_mut_ptr(),
                    16,
                );
            }
            return Ok(u128::from_le_bytes(bytes));
        }
        let hi_addr = address
            .checked_add(8)
            .context("native x86 128-bit memory address overflow")?;
        let lo = self.read_u64(address)?;
        let hi = self.read_u64(hi_addr)?;
        Ok(u128::from(lo) | (u128::from(hi) << 64))
    }

    #[inline(always)]
    pub fn read(&mut self, address: u32, width: Width) -> Result<u64> {
        match width {
            Width::Byte => self.read_u8(address).map(u64::from),
            Width::Word => self.read_u16(address).map(u64::from),
            Width::Dword => self.read_u32(address).map(u64::from),
            Width::Qword => self.read_u64(address),
        }
    }

    #[cold]
    fn read_slow(&mut self, address: u32, width: Width) -> Result<u64> {
        let len = width.bytes();
        if let Some(offset) = self.flag_offset(address, len)? {
            let mut value = 0u64;
            for byte in 0..len {
                let dword = self.read_u32(FLAGS_BASE + ((offset + byte) * 4) as u32)?;
                value |= u64::from(dword & 255) << (byte * 8);
            }
            return Ok(value);
        }
        let (id, offset) = self.locate_slow(address, len)?;
        let bytes = &self.segments[id.0].storage.as_slice()[offset..offset + len];
        Ok(match width {
            Width::Byte => u64::from(bytes[0]),
            Width::Word => u64::from(u16::from_le_bytes([bytes[0], bytes[1]])),
            Width::Dword => u64::from(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])),
            Width::Qword => u64::from_le_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]),
        })
    }

    #[inline(always)]
    fn write_fixed<const N: usize>(
        &mut self,
        address: u32,
        width: Width,
        bytes: [u8; N],
        raw_value: u64,
    ) -> Result<()> {
        let page = address >> PAGE_SHIFT;
        let idx = tlb_index(page);
        let entry = self.tlb[idx];
        let meta = self.tlb_meta[idx];
        let page_off = u64::from(address.wrapping_sub(entry.page_base));
        if meta.fast_writable && page_off + (N as u64) <= u64::from(entry.read_limit) {
            let off = page_off as usize;
            // SAFETY: `meta.fast_writable` guarantees `Owned` non-executable storage
            // with mutable `page_host_ptr` valid for `read_limit` bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), entry.page_host_ptr.add(off), N);
            }
            if entry.write_limit == 0 {
                self.segments[meta.seg_index as usize]
                    .mark_dirty(meta.seg_page_offset as usize + off, N);
            }
            return Ok(());
        }
        self.write_slow_inner(address, width, raw_value, DirtyPolicy::ExactRange)
    }

    #[inline(always)]
    pub fn write_u8(&mut self, address: u32, value: u8) -> Result<()> {
        self.write_fixed(address, Width::Byte, [value], u64::from(value))
    }

    #[inline(always)]
    pub fn write_u16(&mut self, address: u32, value: u16) -> Result<()> {
        self.write_fixed(address, Width::Word, value.to_le_bytes(), u64::from(value))
    }

    #[inline(always)]
    pub fn write_u32(&mut self, address: u32, value: u32) -> Result<()> {
        self.write_fixed(address, Width::Dword, value.to_le_bytes(), u64::from(value))
    }

    #[inline(always)]
    pub fn write_u64(&mut self, address: u32, value: u64) -> Result<()> {
        self.write_fixed(address, Width::Qword, value.to_le_bytes(), value)
    }

    #[inline(always)]
    pub fn write_u128(&mut self, address: u32, value: u128) -> Result<()> {
        let page = address >> PAGE_SHIFT;
        let idx = tlb_index(page);
        let entry = self.tlb[idx];
        let meta = self.tlb_meta[idx];
        let page_off = u64::from(address.wrapping_sub(entry.page_base));
        if meta.fast_writable && page_off + 16 <= u64::from(entry.read_limit) {
            let off = page_off as usize;
            let bytes = value.to_le_bytes();
            // SAFETY: `meta.fast_writable` guarantees `Owned` non-executable storage
            // with mutable `page_host_ptr` valid for `read_limit` bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), entry.page_host_ptr.add(off), 16);
            }
            if entry.write_limit == 0 {
                self.segments[meta.seg_index as usize]
                    .mark_dirty(meta.seg_page_offset as usize + off, 16);
            }
            return Ok(());
        }
        let hi_addr = address
            .checked_add(8)
            .context("native x86 128-bit memory address overflow")?;
        self.write_u64(address, value as u64)?;
        self.write_u64(hi_addr, (value >> 64) as u64)
    }

    #[inline(always)]
    pub fn write(&mut self, address: u32, width: Width, value: u64) -> Result<()> {
        match width {
            Width::Byte => self.write_u8(address, value as u8),
            Width::Word => self.write_u16(address, value as u16),
            Width::Dword => self.write_u32(address, value as u32),
            Width::Qword => self.write_u64(address, value),
        }
    }

    #[cold]
    fn write_slow_inner(
        &mut self,
        address: u32,
        width: Width,
        value: u64,
        policy: DirtyPolicy,
    ) -> Result<()> {
        let len = width.bytes();
        if let Some(offset) = self.flag_offset(address, len)? {
            for byte in 0..len {
                self.write_u32(
                    FLAGS_BASE + ((offset + byte) * 4) as u32,
                    ((value >> (byte * 8)) & 255) as u32,
                )?;
            }
            return Ok(());
        }
        let (id, offset) = self.locate_slow(address, len)?;
        let was_owned = self.segments[id.0].storage.is_owned();
        let segment = &mut self.segments[id.0];
        let bytes = segment.storage.make_owned();
        bytes[offset..offset + len].copy_from_slice(&value.to_le_bytes()[..len]);
        let touches_code = segment.code.overlaps(offset, offset + len);
        if touches_code {
            self.code_revision = self.code_revision.wrapping_add(1);
            segment.mark_dirty(offset, len);
        } else {
            match policy {
                DirtyPolicy::ExactRange => segment.mark_dirty(offset, len),
                #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
                DirtyPolicy::PromoteWholeVm => {
                    if matches!(segment.backing, Backing::Vm) {
                        let seg_len = segment.storage.len();
                        segment.mark_dirty(0, seg_len);
                    } else {
                        segment.mark_dirty(offset, len);
                    }
                }
            }
        }
        if !was_owned {
            self.invalidate_tlb_for(id);
        }
        self.insert_tlb(address, id);
        Ok(())
    }

    /// Slow-path write invoked from JIT code: promotes non-executable `Vm` segments
    /// to full-dirty owned buffers so all subsequent writes hit the fast JIT TLB.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    pub fn write_for_jit(&mut self, address: u32, width: Width, value: u64) -> Result<()> {
        self.write_slow_inner(address, width, value, DirtyPolicy::PromoteWholeVm)
    }

    /// Slow-path 128-bit write invoked from JIT code.
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    pub fn write_u128_for_jit(&mut self, address: u32, value: u128) -> Result<()> {
        let hi_addr = address
            .checked_add(8)
            .context("native x86 128-bit memory address overflow")?;
        self.write_for_jit(address, Width::Qword, value as u64)?;
        self.write_for_jit(hi_addr, Width::Qword, (value >> 64) as u64)
    }

    /// Bulk forward copy for REP MOVS when both ranges lie in non-overlapping,
    /// non-flag, non-executable single segments. Returns `Ok(true)` if handled.
    pub fn try_bulk_copy(&mut self, src: u32, dst: u32, byte_len: usize) -> Result<bool> {
        if byte_len == 0 {
            return Ok(true);
        }
        if self.flag_offset(src, 1)?.is_some() || self.flag_offset(dst, 1)?.is_some() {
            return Ok(false);
        }
        let Ok((src_id, src_off)) = self.locate_slow(src, byte_len) else {
            return Ok(false);
        };
        let Ok((dst_id, dst_off)) = self.locate_slow(dst, byte_len) else {
            return Ok(false);
        };
        if self.segments[dst_id.0]
            .code
            .overlaps(dst_off, dst_off + byte_len)
        {
            return Ok(false);
        }
        if src_id == dst_id {
            let disjoint = dst_off + byte_len <= src_off || src_off + byte_len <= dst_off;
            if !disjoint {
                return Ok(false);
            }
            let was_owned = self.segments[dst_id.0].storage.is_owned();
            let segment = &mut self.segments[dst_id.0];
            let bytes = segment.storage.make_owned();
            bytes.copy_within(src_off..src_off + byte_len, dst_off);
            segment.mark_dirty(dst_off, byte_len);
            if !was_owned {
                self.invalidate_tlb_for(dst_id);
            }
            self.insert_tlb(dst, dst_id);
            return Ok(true);
        }
        let was_owned = self.segments[dst_id.0].storage.is_owned();
        let _ = self.segments[dst_id.0].storage.make_owned();
        let (src_seg, dst_seg) = if src_id.0 < dst_id.0 {
            let (left, right) = self.segments.split_at_mut(dst_id.0);
            (&left[src_id.0], &mut right[0])
        } else {
            let (left, right) = self.segments.split_at_mut(src_id.0);
            (&right[0], &mut left[dst_id.0])
        };
        let src_slice = &src_seg.storage.as_slice()[src_off..src_off + byte_len];
        let dst_bytes = dst_seg.storage.make_owned();
        dst_bytes[dst_off..dst_off + byte_len].copy_from_slice(src_slice);
        dst_seg.mark_dirty(dst_off, byte_len);
        if !was_owned {
            self.invalidate_tlb_for(dst_id);
        }
        self.insert_tlb(dst, dst_id);
        Ok(true)
    }

    /// Bulk forward fill for REP STOS when destination lies in a single
    /// non-flag, non-executable segment. Returns `Ok(true)` if handled.
    pub fn try_bulk_fill(
        &mut self,
        dst: u32,
        value: u32,
        width: Width,
        count: usize,
    ) -> Result<bool> {
        let Some(byte_len) = count.checked_mul(width.bytes()) else {
            return Ok(false);
        };
        if byte_len == 0 {
            return Ok(true);
        }
        if self.flag_offset(dst, 1)?.is_some() {
            return Ok(false);
        }
        let Ok((dst_id, dst_off)) = self.locate_slow(dst, byte_len) else {
            return Ok(false);
        };
        if self.segments[dst_id.0]
            .code
            .overlaps(dst_off, dst_off + byte_len)
        {
            return Ok(false);
        }
        let was_owned = self.segments[dst_id.0].storage.is_owned();
        let segment = &mut self.segments[dst_id.0];
        let bytes = segment.storage.make_owned();
        let target = &mut bytes[dst_off..dst_off + byte_len];
        match width {
            Width::Byte => target.fill(value as u8),
            Width::Word => {
                let pattern = (value as u16).to_le_bytes();
                for chunk in target.chunks_exact_mut(2) {
                    chunk.copy_from_slice(&pattern);
                }
            }
            Width::Dword => {
                let pattern = value.to_le_bytes();
                for chunk in target.chunks_exact_mut(4) {
                    chunk.copy_from_slice(&pattern);
                }
            }
            Width::Qword => return Ok(false),
        }
        segment.mark_dirty(dst_off, byte_len);
        if !was_owned {
            self.invalidate_tlb_for(dst_id);
        }
        self.insert_tlb(dst, dst_id);
        Ok(true)
    }

    pub fn instruction_bytes(&mut self, address: u32) -> Result<&[u8]> {
        ensure!(
            self.flag_offset(address, 1)?.is_none(),
            "native x86 cannot execute flag storage"
        );
        let (id, offset) = self.locate_slow(address, 1)?;
        ensure!(
            matches!(self.segments[id.0].backing, Backing::Vm),
            "native x86 cannot execute stack or flag storage"
        );
        let slice = self.segments[id.0].storage.as_slice();
        Ok(&slice[offset..slice.len().min(offset + 15)])
    }

    /// Record `[address, address + length)` as decoded executable code so any
    /// subsequent write overlapping these bytes triggers SMC invalidation.
    pub fn mark_executable(&mut self, address: u32, length: usize) -> Result<()> {
        if length == 0 {
            return Ok(());
        }
        ensure!(
            self.flag_offset(address, length)?.is_none(),
            "native x86 cannot execute flag storage"
        );
        let (id, offset) = self.locate_slow(address, length)?;
        ensure!(
            matches!(self.segments[id.0].backing, Backing::Vm),
            "native x86 cannot execute stack or flag storage"
        );
        if self.segments[id.0].code.mark(offset, offset + length) {
            self.invalidate_tlb_for(id);
        }
        Ok(())
    }

    /// Drop tracked executable code ranges after `CodeCache::clear()`.
    pub fn clear_executable(&mut self) {
        for segment in &mut self.segments {
            segment.code.clear();
        }
    }

    /// Verify that `expected` matches the current executable VM memory at `address`,
    /// marking the exact verified byte range as executable so SMC is tracked.
    pub fn verify_executable_bytes(&mut self, address: u32, expected: &[u8]) -> bool {
        if expected.is_empty() {
            return true;
        }
        let Ok(None) = self.flag_offset(address, expected.len()) else {
            return false;
        };
        let Ok((id, offset)) = self.locate_slow(address, expected.len()) else {
            return false;
        };
        if !matches!(self.segments[id.0].backing, Backing::Vm) {
            return false;
        }
        if &self.segments[id.0].storage.as_slice()[offset..offset + expected.len()] != expected {
            return false;
        }
        if self.segments[id.0]
            .code
            .mark(offset, offset + expected.len())
        {
            self.invalidate_tlb_for(id);
        }
        true
    }

    fn flag_offset(&self, address: u32, width: usize) -> Result<Option<usize>> {
        let offset = address.wrapping_sub(bank_base(6)) as usize;
        if offset < CELLS {
            ensure!(
                width <= CELLS - offset,
                "native x86 flag access exceeds bank bounds"
            );
            Ok(Some(offset))
        } else {
            Ok(None)
        }
    }

    pub fn finish(self) -> Result<Vec<Write>> {
        self.segments
            .into_iter()
            .filter(|s| !matches!(s.backing, Backing::Stack) && s.dirty_start < s.dirty_end)
            .map(|segment| {
                let Segment {
                    base,
                    storage,
                    backing,
                    dirty_start,
                    dirty_end,
                    ..
                } = segment;
                let range = dirty_start..dirty_end;
                let bytes = storage
                    .into_owned()
                    .context("dirty segment must have owned storage")?;
                if matches!(backing, Backing::Flags) {
                    let cells = range.start / 4..range.end.div_ceil(4);
                    let bytes = bytes[cells.start * 4..cells.end * 4].to_vec();
                    return Ok(Write::Flags(cells, bytes));
                }
                let address = base
                    .checked_add(range.start as u32)
                    .context("native x86 write address overflow")?;
                let memory_range = self.vm.memory_range(address, range.len())?;
                let payload = if range.start == 0 && range.end == bytes.len() {
                    bytes
                } else {
                    bytes[range].to_vec()
                };
                Ok(Write::Memory(memory_range, payload))
            })
            .collect()
    }
}
